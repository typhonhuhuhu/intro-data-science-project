"""Severity models, preprocessing and reproducible research experiments.

Each experiment keeps its own lexical namespace. Historical module aliases
preserve the class identities stored in existing joblib model packages.
"""
import sys
from pathlib import Path
from types import ModuleType


def _register(name, namespace):
    module = ModuleType(name)
    for value in namespace.values():
        if isinstance(value,type) or callable(value):
            if getattr(value,'__module__',None)==__name__:
                value.__module__ = name
                value.__qualname__ = value.__name__
    module.__dict__.update(namespace)
    sys.modules[name] = module


def _load_probability():
    __file__ = SOURCE_FILE
    __doc__ = 'Probability interface for PREPARED project inputs, not a raw weather service.\n\nCLI: python severity_probability.py --input prepared.csv --output result.jsonl\n     [--version tuned_four|baseline_four|filtered_four|random_four|direct_three|merged_three]'
    """Probability interface for PREPARED project inputs, not a raw weather service.

    CLI: python severity_probability.py --input prepared.csv --output result.jsonl
         [--version tuned_four|baseline_four|filtered_four|random_four|direct_three|merged_three]
    """
    from severity import ROOT, source_path
    import argparse
    import json
    from pathlib import Path
    import joblib
    import numpy as np
    import pandas as pd
    EXPERIMENT=ROOT/'Analysis/severity_conflict_probability'
    PATHS={
     'tuned_four':ROOT/'Analysis/severity_priority123/step1_tuned_full.joblib',
     'baseline_four':ROOT/'Analysis/severity_facilities/lightgbm_full_none_facilities.joblib',
     'filtered_four':EXPERIMENT/'B_remove_conflicts.joblib',
     'random_four':EXPERIMENT/'C_matched_random.joblib',
     'direct_three':EXPERIMENT/'D_direct_three.joblib',
     'merged_three':ROOT/'Analysis/severity_facilities/lightgbm_full_none_facilities.joblib',
    }
    class SeverityProbabilityPredictor:
        def __init__(self,version='tuned_four'):
            if version not in PATHS: raise ValueError('Unknown version: '+version)
            self.version=version
            self.bundle=joblib.load(PATHS[version])

        def predict(self,prepared):
            """Accept a DataFrame after existing weather preparation; return JSON-safe dicts."""
            if not isinstance(prepared,pd.DataFrame): raise TypeError('prepared must be a pandas DataFrame')
            if prepared.empty: return []
            try:
                values=self.bundle['inputs'].encode(prepared)
            except (KeyError,AssertionError,ValueError) as error:
                raise ValueError('Prepared input fields are missing or invalid; supply existing weather/missing flags and observed0/1 facilities. '+str(error)) from error
            if not np.isfinite(values).all(): raise ValueError('Encoded inputs must be finite')
            model=self.bundle['model']
            p=model.predict_proba(pd.DataFrame(values,columns=self.bundle['inputs'].columns))
            classes=model.classes_.astype(int).tolist()
            if self.version=='merged_three':
                assert classes==[1,2,3,4]
                p=np.column_stack([p[:,0]+p[:,1],p[:,2],p[:,3]])
                names=['1-2','3','4']
            else: names=['1-2' if k==2 and len(classes)==3 else str(k) for k in classes]
            if not np.isfinite(p).all() or (p<0).any() or (p>1).any() or not np.allclose(p.sum(axis=1),1):
                raise ValueError('Invalid model probabilities')
            result=[]
            for row in p:
                best=int(np.argmax(row))
                result.append({'model_version':self.version,'probabilities':{k:float(v) for k,v in zip(names,row)},
                    'most_likely_grade':names[best],'probability_calibrated':False,
                    'prediction_scope':'reported_traffic_impact;prepared_inputs;research'})
            return result
    def main():
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--input',required=True); parser.add_argument('--output',required=True)
        parser.add_argument('--version',choices=list(PATHS),default='tuned_four')
        args=parser.parse_args()
        source=Path(args.input).resolve(); target=Path(args.output).resolve()
        if source==target or target in [p.resolve() for p in PATHS.values()]: raise ValueError('Output must not overwrite input or model')
        if target.exists(): raise FileExistsError('Choose a new output path: '+str(target))
        predictor=SeverityProbabilityPredictor(args.version)
        with target.open('x',encoding='utf-8') as out:
            for frame in pd.read_csv(source,chunksize=5000,dtype={'zipcode':'string'}):
                for row in predictor.predict(frame): out.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')


    def command():
        main()

    _register('severity_probability',locals())

def _load_stage234():
    __file__ = SOURCE_FILE
    __doc__ = 'Reproducible data audit and fixed-budget first-round severity experiment.\n\nRun: python -c "import severity_stage234 as s; s.main()"\nExisting CSVs are read-only. Test labels are audited, never used to score models.'
    """Reproducible data audit and fixed-budget first-round severity experiment.

    Run: python -c "import severity_stage234 as s; s.main()"
    Existing CSVs are read-only. Test labels are audited, never used to score models.
    """
    from severity import ROOT, source_path
    import gc
    import hashlib
    import json
    import platform
    import time
    import warnings
    from pathlib import Path
    import joblib
    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    import psutil
    import sklearn
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss
    from prepare_model import WEATHER_COLUMNS, filter_weather_missing, weather_lag
    from weather_processing import ModelInputs, cross_boundary_to_train
    OUT = ROOT / "Analysis" / "severity_stage234"
    SEED = 20261205
    SIZES = [50_000, 200_000]
    FACILITIES = ["amenity", "bump", "crossing", "give_way", "junction", "no_exit", "railway",
                  "roundabout", "station", "stop", "traffic_calming", "traffic_signal"]
    KEYS = ["start_time", "start_lat", "start_lng", "severity"]
    def save_json(name, data):
        (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2,
            default=lambda x: x.item() if isinstance(x, np.generic) else str(x)), encoding="utf-8")
    def sha256(path):
        digest = hashlib.sha256()
        with source_path(path).open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    def hashes(frame, columns):
        # Explicit dtypes remove differences introduced by chunk-dependent inference.
        data = frame[columns].copy()
        for column in columns:
            if column in ["start_lat", "start_lng"]:
                data[column] = data[column].astype("float64")
            elif column == "severity":
                data[column] = data[column].astype("int64")
            else:
                data[column] = data[column].astype(str)
        return pd.util.hash_pandas_object(data, index=False).to_numpy()
    def audit():
        columns = ["accident_id", "source", "severity", "split", "start_time", "end_time",
                   "start_lat", "start_lng", "state", "city", "zipcode", "weather_timestamp",
                   *WEATHER_COLUMNS, *FACILITIES]
        aggregates, traces, fingerprints = [], [], []
        retained_digest = hashlib.sha256()
        crossed = 0
        for index, chunk in enumerate(pd.read_csv(ROOT / "Data_Preparation/03_Cleaned_Data.csv",
                               usecols=columns, chunksize=250_000, dtype={"zipcode": "string"})):
            chunk, moved = cross_boundary_to_train(chunk)
            crossed += moved
            chunk["year"] = chunk.start_time.str[:4].astype("int16")
            lag = weather_lag(chunk)
            keep = lag.between(0, 30) & chunk[list(WEATHER_COLUMNS)].isna().sum(axis=1).le(1)
            keep &= chunk.severity.isin([1, 2, 3, 4])
            chunk["retained"] = keep.astype("int8")
            aggregates.append(chunk.groupby(["year", "source", "state", "severity"], observed=True)
                .agg(before=("retained", "size"), after=("retained", "sum")).reset_index())
            fingerprints.append(pd.DataFrame({"id_hash": hashes(chunk, ["accident_id"]),
                "event_hash": hashes(chunk, ["start_time", "start_lat", "start_lng"]),
                "split": chunk.split.astype("category"), "severity": chunk.severity.astype("int8")}))
            kept = chunk.loc[keep].copy()
            retained_digest.update(hashes(kept, KEYS).tobytes())
            trace = kept[["accident_id", "source", "split", "year", "severity"]].copy()
            trace["base_row"] = kept.index
            trace["key_hash"] = hashes(kept, KEYS)
            trace["cross_cutoff"] = False
            start = pd.to_datetime(kept.start_time, format="mixed")
            end = pd.to_datetime(kept.end_time, format="mixed")
            for cutoff in [pd.Timestamp("2021-01-01"), pd.Timestamp("2022-01-01")]:
                trace["cross_cutoff"] |= start.lt(cutoff) & end.ge(cutoff)
            for col in ["source", "split"]:
                trace[col] = trace[col].astype("category")
            traces.append(trace)
            print(f"Audit chunk {index + 1}", flush=True)
        groups = pd.concat(aggregates).groupby(["year", "source", "state", "severity"], observed=True)[
            ["before", "after"]].sum().reset_index()
        groups.to_csv(OUT / "retention_detail.csv", index=False)
        for dimension in ["year", "source", "state", "severity"]:
            table = groups.groupby(dimension)[["before", "after"]].sum()
            table["retained_pct"] = table.after / table.before * 100
            table.to_csv(OUT / f"retention_by_{dimension}.csv")
        full = pd.concat(fingerprints, ignore_index=True)
        duplicate_audit = {}
        for key in ["id_hash", "event_hash"]:
            duplicated = full.loc[full[key].duplicated(False)]
            grouped = duplicated.groupby(key).agg(rows=("split", "size"),
                splits=("split", "nunique"), labels=("severity", "nunique"))
            duplicate_audit[key] = {"duplicate_rows": len(duplicated), "groups": len(grouped),
                "cross_split_groups": int(grouped.splits.gt(1).sum()),
                "conflicting_label_groups": int(grouped.labels.gt(1).sum())}
        del full, fingerprints
        trace = pd.concat(traces, ignore_index=True)
        trace.index.name = "task_row"
        trace.to_csv(OUT / "trace.csv.gz", compression="gzip")
        trace.groupby(["split", "severity"], observed=True).size().rename("n").to_csv(OUT / "split_labels.csv")
        trace.groupby(["year", "source", "severity"], observed=True).size().rename("n").to_csv(
            OUT / "labels_by_year_source.csv")
        digest = hashlib.sha256()
        missing, nulls, consts = {}, None, {}
        task_rows = 0
        for chunk in pd.read_csv(ROOT / "Data_Preparation/08_Severity_Data.csv", chunksize=100_000,
                                  dtype={"zipcode": "string"}):
            expected = trace.iloc[task_rows: task_rows + len(chunk)]
            assert np.array_equal(hashes(chunk, KEYS), expected.key_hash.to_numpy()), "Task alignment mismatch"
            assert np.array_equal(chunk.split.to_numpy(), expected.split.to_numpy()), "Split mismatch"
            assert not {"duration_min", "end_time", "description", "source"}.intersection(chunk.columns)
            digest.update(hashes(chunk, KEYS).tobytes())
            task_rows += len(chunk)
            counts = chunk.isna().sum()
            nulls = counts if nulls is None else nulls.add(counts, fill_value=0)
            for col in FACILITIES:
                consts.setdefault(col, set()).update(chunk[col].dropna().unique())
            for col in ["city", "zipcode", "weather_condition"]:
                missing[col] = missing.get(col, 0) + int(chunk[col].isna().sum())
        assert task_rows == len(trace) and digest.hexdigest() == retained_digest.hexdigest()
        nulls.rename("null_count").to_csv(OUT / "task_nulls.csv")
        summary = {"clean_rows": int(groups.before.sum()), "severity_rows": task_rows,
            "retention_pct": float(groups.after.sum() / groups.before.sum() * 100),
            "cross_boundary_base_rows": crossed,
            "cross_boundary_retained_rows": int(trace.cross_cutoff.sum()),
            "row_alignment_with_task_export": True, "duplicate_proxies": duplicate_audit,
            "duplicate_limit": "64-bit hashes; event proxy is exact start time and coordinates, not confirmed same accident; no fuzzy linkage",
            "constant_facilities": {k: list(v) for k, v in consts.items() if len(v) <= 1},
            "raw_cleaning_stats": json.loads((ROOT / "Data_Preparation/_stats.json").read_text(encoding="utf-8"))
                .get("duplicates"),
            "data_fingerprints": {name: sha256(ROOT / "Data_Preparation" / name)
                for name in ["03_Cleaned_Data.csv", "08_Severity_Data.csv", "09_Final_Log.csv"]}}
        save_json("audit.json", summary)
        return trace
    def frame_base(raw):
        # Historical F-B: time + geography + weather; no facilities, no street.
        return ModelInputs().frame(raw).drop(columns=FACILITIES)
    class NativeCategories:
        def fit(self, frame):
            self.columns = frame.columns.tolist()
            self.levels = {}
            for col in frame.select_dtypes(include=["string", "object"]):
                counts = frame[col].value_counts()
                self.levels[col] = sorted(counts.index[counts.ge(20)].tolist()) + ["__other__"]
            return self

        def transform(self, frame):
            result = frame[self.columns].copy()
            for col, levels in self.levels.items():
                result[col] = pd.Categorical(result[col].where(result[col].isin(levels), "__other__"), categories=levels)
            return result
    def choose_samples(trace):
        training = trace.loc[trace.split.eq("train")].copy()
        # Restrict sampling to original training rows. No validation/test sampling for model selection.
        training["priority"] = np.random.default_rng(SEED).random(len(training))
        sampled = {}
        for size in SIZES:
            parts = []
            for _, group in training.groupby(["year", "severity"], observed=True):
                count = max(1, round(size * len(group) / len(training)))
                parts.extend(group.nsmallest(count, "priority").index.tolist())
            sampled[size] = np.sort(parts)
        manifest = training.loc[sampled[max(SIZES)]].copy()
        manifest["in_small_sample"] = manifest.index.isin(sampled[min(SIZES)])
        manifest.to_csv(OUT / "sample_manifest.csv.gz", compression="gzip")
        assert set(sampled[min(SIZES)]).issubset(sampled[max(SIZES)])
        return sampled
    def train(trace, samples):
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
        rows = samples[max(SIZES)]
        train_parts, val_parts = [], []
        for chunk in pd.read_csv(ROOT / "Data_Preparation/08_Severity_Data.csv", chunksize=100_000,
                                  dtype={"zipcode": "string"}):
            selected = chunk.index.isin(rows)
            if selected.any():
                train_parts.append(chunk.loc[selected].copy())
            if chunk.split.eq("val").any():
                val_parts.append(chunk.loc[chunk.split.eq("val")].copy())
        training = pd.concat(train_parts).sort_index()
        validation = pd.concat(val_parts).sort_index()
        validation.index.name = "task_row"
        yval = validation.severity.to_numpy()
        val_frame = frame_base(validation)
        labels = [1, 2, 3, 4]
        results = []

        def evaluate(name, size, model, encoder, elapsed, caught=None):
            begin = time.perf_counter()
            if name == "majority":
                prediction = np.full(len(yval), 2)
                probabilities = np.tile(prior, (len(yval), 1))
            else:
                probabilities = np.concatenate([model.predict_proba(encoder.transform(val_frame.iloc[i:i+50_000]))
                    for i in range(0, len(val_frame), 50_000)])
                assert model.classes_.tolist() == labels
                prediction = np.asarray(labels)[probabilities.argmax(axis=1)]
            prediction_seconds = time.perf_counter() - begin
            assert np.isfinite(probabilities).all() and np.allclose(probabilities.sum(axis=1), 1)
            report = classification_report(yval, prediction, labels=labels, output_dict=True, zero_division=0)
            artifact = OUT / f"{name}_{size}.joblib"
            if model is not None:
                joblib.dump({"model": model, "encoder": encoder, "features": val_frame.columns.tolist(),
                             "feature_builder": "severity_stage234.frame_base", "labels": labels,
                             "status": "research preliminary, not production", "seed": SEED}, artifact, compress=3)
                loaded = joblib.load(artifact)
                np.testing.assert_allclose(loaded["model"].predict_proba(loaded["encoder"].transform(val_frame.iloc[:20])),
                                           probabilities[:20], atol=1e-12)
            per = pd.DataFrame(report).T
            per.to_csv(OUT / f"{name}_{size}_classification.csv")
            pd.DataFrame(confusion_matrix(yval, prediction, labels=labels), index=labels, columns=labels).to_csv(
                OUT / f"{name}_{size}_confusion.csv")
            pred = pd.DataFrame(probabilities, columns=[f"p{x}" for x in labels], index=validation.index)
            pred["true"] = yval
            pred["predicted"] = prediction
            pred.to_csv(OUT / f"{name}_{size}_validation.csv.gz", compression="gzip")
            monthly = []
            for month, indexes in validation.groupby(validation.start_time.str[:7]).groups.items():
                data = pred.loc[indexes]
                monthly.append({"month": month, "n": len(data),
                    "macro_f1_fixed4": f1_score(data.true, data.predicted, labels=labels, average="macro", zero_division=0)})
            pd.DataFrame(monthly).to_csv(OUT / f"{name}_{size}_monthly.csv", index=False)
            record = {"model": name, "n_train": size, "n_validation": len(yval),
                "macro_f1": report["macro avg"]["f1-score"], "accuracy": accuracy_score(yval, prediction),
                "balanced_accuracy_fixed4": np.mean([report[str(x)]["recall"] for x in labels]),
                "log_loss": log_loss(yval, probabilities, labels=labels),
                "fit_seconds": elapsed, "validation_prediction_seconds": prediction_seconds,
                "model_MB": artifact.stat().st_size / 1e6 if artifact.exists() else 0,
                "process_rss_MB_at_evaluation": psutil.Process().memory_info().rss / 1e6,
                "convergence_warning": caught or "", "iterations": getattr(model, "n_iter_", None)}
            results.append(record)
            pd.DataFrame(results).to_csv(OUT / "results.csv", index=False)
            print(json.dumps(record, default=str), flush=True)

        counts = trace.loc[trace.split.eq("train"), "severity"].value_counts().reindex(labels).to_numpy()
        prior = counts / counts.sum()
        save_json("baseline_prior.json", {str(k): float(v) for k, v in zip(labels, prior)})
        evaluate("majority", int(counts.sum()), None, None, 0)
        for requested in SIZES:
            raw = training.loc[samples[requested]]
            x = frame_base(raw)
            y = raw.severity.to_numpy()
            cats = x.select_dtypes(include=["object", "string"]).columns.tolist()
            numeric = [c for c in x if c not in cats]
            linear = ColumnTransformer([
                ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")),
                                       ("scale", StandardScaler())]), numeric),
                ("category", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20,
                                            sparse_output=True, dtype=np.float64), cats)])
            begin = time.perf_counter()
            encoded = linear.fit_transform(x)
            model = LogisticRegression(solver="lbfgs", C=1, max_iter=500, tol=1e-4, random_state=SEED)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(encoded, y)
            elapsed = time.perf_counter() - begin
            evaluate("logistic", len(raw), model, linear, elapsed, "; ".join(str(w.message) for w in caught))
            del encoded, model, linear
            gc.collect()
            encoder = NativeCategories()
            begin = time.perf_counter()
            encoder.fit(x)
            encoded = encoder.transform(x)
            model = lgb.LGBMClassifier(objective="multiclass", n_estimators=200, learning_rate=.05,
                num_leaves=31, max_depth=-1, min_child_samples=100, reg_lambda=1,
                colsample_bytree=.9, random_state=SEED, n_jobs=6, verbosity=-1,
                deterministic=True, force_col_wise=True)
            model.fit(encoded, y, categorical_feature=list(encoder.levels))
            elapsed = time.perf_counter() - begin
            evaluate("lightgbm", len(raw), model, encoder, elapsed)
            pd.DataFrame({"feature": x.columns, "split_importance": model.feature_importances_}).sort_values(
                "split_importance", ascending=False).to_csv(OUT / f"lightgbm_{len(raw)}_importance.csv", index=False)
            del encoded, model, encoder
            gc.collect()
    def main():
        OUT.mkdir(parents=True, exist_ok=True)
        trace = audit()
        samples = choose_samples(trace)
        # Freeze before any fitting or validation predictions. Existing global training-fitted
        # weather values are intentionally reused; this is not an inner time-validation claim.
        protocol = {
            "status": "frozen before first training run", "seed": SEED,
            "task": "four-class traffic impact severity", "labels": [1, 2, 3, 4],
            "primary_metric": "macro F1 fixed labels 1,2,3,4; zero_division=0",
            "features": "F-B time, coordinates, state/county/city/zipcode, day/night, weather and missing flags; no facilities or street",
            "split": "existing split with user-requested cross-boundary reassignment; retrospective, not strict deployment backtest",
            "validation": "all existing val rows, no subsampling; no early stopping or search in stage4",
            "test": "descriptive audit only; no model predictions or metric-based decisions",
            "sampling": "nested year x severity proportional samples, fixed random priorities; no class balancing",
            "requested_sizes": SIZES, "actual_sizes": {str(k): len(v) for k, v in samples.items()},
            "models": {"logistic": "lbfgs C=1 max_iter=500 tol=1e-4",
                "lightgbm": "200 trees lr=.05 leaves=31 min_child_samples=100 reg_lambda=1 colsample=.9 CPU 6 threads; no early stopping",
                "baseline": "majority decision, empirical full-train class prior for probability score"},
            "preprocessing": "existing train-fitted weather values; vocabulary/scaling/low-frequency pooling fitted on each sampled training set only",
            "scope_limit": "No internal temporal CV or strictly causal weather refit in this stage; learning curve has one seed",
            "later_budget": "stage5 shortlist at most two; stage6 none vs sqrt inverse weights first; up to 15 configurations per finalist; no test tuning",
            "selection": "input availability and resources first, then validation Macro-F1 with per-class precision/recall and temporal stability; near ties remain unresolved",
            "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__, "lightgbm": lgb.__version__,
                "numpy": np.__version__, "pandas": pd.__version__},
            "code_sha256": {name: sha256(ROOT / name) for name in ["severity_stage234.py", "prepare_model.py", "weather_processing.py"]},
            "stage7": "rebuild raw-clean time folds and refit weather processing within each fold; separately test platform missingness and unknown categories"
        }
        save_json("protocol.json", protocol)
        print("Protocol frozen. Starting fixed-budget training.", flush=True)
        train(trace, samples)
        print("Stages 2-4 complete; no test predictions computed.", flush=True)


    def command():
        raise SystemExit('Run: python -c "import severity_stage234 as s; s.main()"')

    _register('severity_stage234',locals())

def _load_calibration():
    __file__ = SOURCE_FILE
    __doc__ = 'Temporal probability diagnostics and low-capacity calibration controls.\n\n2021 H1(end<July)->H2; earlier fixed200-round model Oct-Nov(end<Dec)->Dec2020.\nAll are development experiments, not an untouched final test.'
    """Temporal probability diagnostics and low-capacity calibration controls.

    2021 H1(end<July)->H2; earlier fixed200-round model Oct-Nov(end<Dec)->Dec2020.
    All are development experiments, not an untouched final test.
    """
    from severity import ROOT, source_path
    import json
    import time
    from pathlib import Path
    import joblib
    import numpy as np
    import pandas as pd
    from scipy.optimize import minimize
    from scipy.special import softmax, logsumexp
    from sklearn.metrics import log_loss, classification_report, average_precision_score
    from severity_stage234 import sha256
    OUT=ROOT/'Analysis/severity_calibration'
    PRIOR=ROOT/'Analysis/severity_priority123'
    BASE=ROOT/'Analysis/severity_class1'
    FAC=ROOT/'Analysis/severity_facilities'
    AUDIT=ROOT/'Analysis/severity_source_audit'
    class ProbabilityCalibrator:
        """Single temperature or three free zero-sum log-probability offsets."""
        def __init__(self,method='temperature',penalty=.01): self.method=method; self.penalty=penalty
        def fit(self,p,y):
            lp=np.log(np.clip(p,1e-15,1)); yi=np.asarray(y,dtype=int)-1
            initial=np.zeros(1 if self.method=='temperature' else 3)
            def loss(theta):
                if self.method=='temperature':
                    logits=lp/np.exp(theta[0]); reg=0
                else:
                    offset=np.r_[theta,-theta.sum()]; logits=lp+offset; reg=self.penalty*np.mean(offset**2)/2
                return float(np.mean(logsumexp(logits,axis=1)-logits[np.arange(len(yi)),yi])+reg)
            bounds=[(np.log(.1),np.log(10))] if self.method=='temperature' else [(-8,8)]*3
            fit=minimize(loss,initial,method='L-BFGS-B',bounds=bounds,options={'maxiter':200,'ftol':1e-11})
            if not fit.success: raise RuntimeError(str(fit.message))
            self.theta_=fit.x; self.optimization_success_=bool(fit.success)
            self.training_count_=len(y); self.class_counts_=np.bincount(yi,minlength=4).tolist()
            return self
        def transform(self,p):
            lp=np.log(np.clip(p,1e-15,1))
            logits=lp/np.exp(self.theta_[0]) if self.method=='temperature' else lp+np.r_[self.theta_,-self.theta_.sum()]
            return softmax(logits,axis=1)
    def dump(name,obj):
        (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')
    def score(y,p):
        pred=p.argmax(axis=1)+1; one=y[:,None]==np.arange(1,5)
        cr=classification_report(y,pred,labels=[1,2,3,4],output_dict=True,zero_division=0)
        out={'n':len(y),'log_loss':log_loss(y,p,labels=[1,2,3,4]),'brier':float(np.mean(np.sum((p-one)**2,axis=1))),
             'macro_f1':cr['macro avg']['f1-score'],'accuracy':float(np.mean(y==pred))}
        for j in range(4):
            k=j+1
            out.update({f'class{k}_n':int((y==k).sum()),f'class{k}_mean_probability':float(p[:,j].mean()),
              f'class{k}_prevalence':float((y==k).mean()),f'class{k}_brier':float(np.mean((p[:,j]-(y==k))**2)),
              f'class{k}_ap':average_precision_score(y==k,p[:,j]) if (y==k).any() else None,
              f'class{k}_recall':cr[str(k)]['recall'],f'class{k}_tp':int(((y==k)&(pred==k)).sum()),
              f'class{k}_fp':int(((y!=k)&(pred==k)).sum())})
        return out
    def main():
        OUT.mkdir(parents=True,exist_ok=True)
        refs={'baseline':FAC/'lightgbm_full_none_facilities.joblib','tuned':PRIOR/'step1_tuned_full.joblib'}
        hashes={k:sha256(v) for k,v in refs.items()}
        dump('protocol.json',{'date':'2026-12-07','code_sha256':sha256(Path(__file__)),'model_hashes':hashes,
           'methods':['raw','temperature','class_bias_l2_0.01','training_prior','calibration_prior'],
           'temperature_bounds':[.1,10],'bias_parameterization':'3 free offsets plus negative sum;L2=0.01 fixed; no lambda search',
           'schedule':'2021calibrationJan-Jun,end<July1; evaluationJul-Dec; earlier baseline2020calibrationOct-Nov,end<Dec1; evaluationDec',
           'models_frozen':True,'test_used':False,'selection':'no automatic model promotion or probability API change',
           'limits':'2021 repeatedly inspected development data; original2021 weather/cohort convention retained; earlier window frozen training-only weather; all diagnostics are descriptive; minority support may be inadequate'})
        trace=pd.read_csv(ROOT/'Analysis/severity_stage234/trace.csv.gz').set_index('task_row')
        idx=json.loads((ROOT/'Analysis/severity_rolling/cache_index.json').read_text())
        parts=[]
        for year in ['2020','2021']:
            for name in idx[year]:
                frame=pd.read_pickle(ROOT/'Analysis/severity_rolling/raw_cache'/name)
                parts.append(frame[['base_row','start_time','end_time','source']].copy())
        meta=pd.concat(parts).set_index('base_row'); assert meta.index.is_unique
        cohorts=[]; allscores=[]; diag=[]; reliability=[]; parameters=[]; checks=[]
        for fold,modelname in [('2021','baseline'),('2021','tuned'),('2020Q4','baseline')]:
            if fold=='2021':
                path=FAC/'validation.npz' if modelname=='baseline' else PRIOR/'step1_tuned_full_validation.npz'
                saved=np.load(path); taskids=saved['task_row']; rows=trace.loc[taskids].base_row.to_numpy()
                assert trace.loc[taskids].split.eq('val').all()
                hist_y=np.load(BASE/'train_labels.npy')
                train_rows=set(trace.loc[np.load(BASE/'train_rowids.npy')].base_row)
                cut=pd.Timestamp('2021-07-01'); first=pd.Timestamp('2021-01-01'); end=pd.Timestamp('2022-01-01')
            else:
                saved=np.load(AUDIT/'2020Q4_mixed_validation.npz'); rows=saved['base_row']
                hist_y=np.load(PRIOR/'inner_train_labels.npy'); train_rows=set(np.load(PRIOR/'inner_train_base_rows.npy'))
                cut=pd.Timestamp('2020-12-01'); first=pd.Timestamp('2020-10-01'); end=pd.Timestamp('2021-01-01')
            truth_key='true'; y=saved[truth_key].astype(int); p=saved['probabilities']; raw=meta.loc[rows].reset_index()
            assert len(set(rows)&train_rows)==0 and len(set(rows))==len(rows)
            cal=(raw.start_time.ge(first)&raw.start_time.lt(cut)&raw.end_time.lt(cut)).to_numpy()
            ev=(raw.start_time.ge(cut)&raw.start_time.lt(end)).to_numpy()
            assert not (cal&ev).any() and cal.any() and ev.any()
            assert raw.loc[cal].end_time.max()<raw.loc[ev].start_time.min()
            name=fold+'_'+modelname
            print(name,'calibration',int(cal.sum()),'later evaluation',int(ev.sum()),flush=True)
            cohort={'fold':fold,'model':modelname,'calibration_n':int(cal.sum()),'evaluation_n':int(ev.sum()),'excluded_boundary_n':int((~cal&~ev).sum()),
              'calibration_class_counts':np.bincount(y[cal]-1,minlength=4).tolist(),'evaluation_class_counts':np.bincount(y[ev]-1,minlength=4).tolist(),
              'model_train_rows':len(train_rows),'train_cal_eval_disjoint':True,'cal_max_end':str(raw.loc[cal].end_time.max()),'eval_min_start':str(raw.loc[ev].start_time.min())}
            cohorts.append(cohort)
            pd.DataFrame({'base_row':rows,'calibration':cal,'evaluation':ev}).to_csv(OUT/f'{name}_cohort.csv.gz',index=False)
            # Diagnose original scores by calendar month and source, before calibration.
            raw['month']=raw.start_time.dt.strftime('%Y-%m')
            for dimension in ['month','source']:
                for value,pos in raw.groupby(dimension,observed=True).indices.items():
                    diag.append({'fold':fold,'model':modelname,'dimension':dimension,'value':value,**score(y[pos],p[pos])})
            pe=p[ev]; ye=y[ev]; transforms={'raw':pe}
            for method in ['temperature','class_bias']:
                begin=time.perf_counter(); estimator=ProbabilityCalibrator(method).fit(p[cal],y[cal])
                q=estimator.transform(pe); transforms[method]=q
                joblib.dump({'calibrator':estimator,'frozen_model':str(refs[modelname] if fold=='2021' else AUDIT/'2020Q4_mixed.joblib'),
                  'scope':'development temporal experiment;calibration-trained not independently certified','cohort':cohort},OUT/f'{name}_{method}.joblib',compress=3)
                loaded=joblib.load(OUT/f'{name}_{method}.joblib')['calibrator']; np.testing.assert_allclose(q[:30],loaded.transform(pe[:30]))
                if method=='temperature': assert np.array_equal(pe.argmax(axis=1),q.argmax(axis=1))
                parameters.append({'fold':fold,'model':modelname,'method':method,'theta':estimator.theta_.tolist(),'fit_seconds':time.perf_counter()-begin,'penalty':estimator.penalty,'converged':True})
            for method,yy in [('training_prior',hist_y),('calibration_prior',y[cal])]:
                prior=(np.bincount(yy-1,minlength=4)+.5)/(len(yy)+2)
                transforms[method]=np.tile(prior,(len(ye),1))
            for method,q in transforms.items():
                assert np.isfinite(q).all() and (q>=0).all() and np.allclose(q.sum(axis=1),1)
                allscores.append({'fold':fold,'model':modelname,'method':method,'group':'all',**score(ye,q)})
                eraw=raw.loc[ev].reset_index(drop=True)
                for dimension in ['month','source']:
                    for value,pos in eraw.groupby(dimension,observed=True).indices.items():
                        allscores.append({'fold':fold,'model':modelname,'method':method,'group':dimension+':'+str(value),**score(ye[pos],q[pos])})
                if method in ['raw','temperature','class_bias']:
                    np.savez_compressed(OUT/f'{name}_{method}_evaluation.npz',base_row=rows[ev],true=ye,probabilities=q)
                    for j in range(4):
                        # Rare-class detailed low-probability bins; shared fixed bins for all methods.
                        edges=np.array([0,1e-5,1e-4,1e-3,.01,.05,.1,.2,.4,.6,.8,1.0000001])
                        bins=np.digitize(q[:,j],edges)-1
                        for k in range(len(edges)-1):
                            select=bins==k
                            if select.any(): reliability.append({'fold':fold,'model':modelname,'method':method,'grade':j+1,'lo':edges[k],'hi':min(1,edges[k+1]),'n':int(select.sum()),'positive_n':int((ye[select]==j+1).sum()),'mean_probability':float(q[select,j].mean()),'observed_rate':float((ye[select]==j+1).mean())})
            checks.append({'name':name,'disjoint':True,'reload_parity':True,'finite_normalized':True,'temperature_argmax_invariant':True})
        pd.DataFrame(diag).to_csv(OUT/'raw_diagnostics_month_source.csv',index=False)
        scores=pd.DataFrame(allscores); scores.to_csv(OUT/'temporal_scores.csv',index=False)
        pd.DataFrame(reliability).to_csv(OUT/'reliability_bins.csv',index=False)
        dump('cohorts.json',cohorts); dump('calibrator_parameters.json',parameters)
        changes=[]
        for _,row in scores.loc[scores.method.isin(['temperature','class_bias'])].iterrows():
            ref=scores.loc[scores.fold.eq(row.fold)&scores.model.eq(row.model)&scores.group.eq(row.group)&scores.method.eq('raw')].iloc[0]
            changes.append({'fold':row.fold,'model':row.model,'method':row.method,'group':row.group,**{'delta_'+k:row[k]-ref[k] for k in ['log_loss','brier','macro_f1','class1_tp','class1_fp','class3_recall','class4_recall']}})
        pd.DataFrame(changes).to_csv(OUT/'calibration_gains_losses.csv',index=False)
        assert hashes=={k:sha256(v) for k,v in refs.items()}
        assert sha256(Path(__file__))==json.loads((OUT/'protocol.json').read_text())['code_sha256']
        dump('verification.json',{'checks':checks,'model_hashes_unchanged':True,'frozen_code_matches':True,'test_used':False,'calibration_penalty_selected_without_evaluation_search':True})
        text=['概率诊断和时序校准（2026-12-07）','',
          '模型冻结，不重训；2021原设施200轮与主力274轮，2020Q4仅既有200轮固定对照。',
          '先更新累计经验再执行。训练/校准/评估base_row集合无交集；校准标签end_time必须早于评估起点。旧跨边界回流训练记录因仅用val集合而排除。缺少实际标签发布时间和模糊重复事件真值，不能声称完全消除所有报告级泄漏。',
          '校准原概率log取1e-15下限；温度T∈[0.1,10]；类别偏置3自由度零和、固定L2=0.01。无正则系数搜索；历史比例加0.5平滑，近期比例仅由校准段计算。',
          '2021H1校准、H2后续评估；2020Oct-Nov校准、Dec后续评估。前者沿用原准备天气，后者采用训练冻结天气，两窗不可当作纯时间因果比较。2021已反复查看，均是开发证据，不是独立最终测试。',
          '完整校准/评估样本：',json.dumps(cohorts,ensure_ascii=False,indent=2),'',
          '后续全体评估：',scores.loc[scores.group.eq('all'),['fold','model','method','n','log_loss','brier','macro_f1','class1_n','class1_mean_probability','class1_prevalence','class1_tp','class1_fp','class3_recall','class4_recall']].to_string(index=False),
          '', '原概率按月/来源诊断见raw_diagnostics_month_source.csv，校准后分组见temporal_scores.csv；低概率细分可靠性见reliability_bins.csv。Brier/Log loss不单独衡量校准，也受区分能力影响。无1级分组的AP为空，不能解释为可靠识别。',
          '温度缩放保持每条最大概率等级，原1级TP/召回不能因此提高；多类重归一化可能改变跨记录的某一类概率排序。偏置可改变等级与误报，需同时比较各级。',
          '所有校准器仅为实验包；不改变severity_probability.py默认版本，也不将probability_calibrated=false直接改为true。标签与来源规则差异、缺少现场输入，均无法凭校准修复。',
          '实际部署前仍需统一预处理，并在未用于方法选择的后续数据上确认。测试集保留。']
        (OUT/'report.txt').write_text('\n'.join(text),encoding='utf-8')
        print(scores.loc[scores.group.eq('all'),['fold','model','method','log_loss','brier','macro_f1','class1_n','class1_mean_probability','class1_prevalence','class1_tp','class1_fp']].to_string(index=False),flush=True)


    def command():
        main()

    _register('severity_calibration',locals())

def _load_class1():
    __file__ = SOURCE_FILE
    __doc__ = 'Full-training, mild class weighting and class-1 error analysis.\n\nRun: python -u -c "import severity_class1 as s; s.main()"\nTraining uses the existing retrospective split and weather preprocessing.\nNo test predictions, threshold tuning, feature changes or oversampling.'
    """Full-training, mild class weighting and class-1 error analysis.

    Run: python -u -c "import severity_class1 as s; s.main()"
    Training uses the existing retrospective split and weather preprocessing.
    No test predictions, threshold tuning, feature changes or oversampling.
    """
    from severity import ROOT, source_path
    import gc
    import hashlib
    import json
    import time
    import warnings
    from collections import Counter
    from pathlib import Path
    import joblib
    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    import scipy.sparse as sparse
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report, confusion_matrix, f1_score, log_loss, average_precision_score
    from sklearn.preprocessing import OneHotEncoder
    from severity_stage234 import frame_base, sha256, SEED
    OUT = ROOT / "Analysis/severity_class1"
    DATA = ROOT / "Data_Preparation/08_Severity_Data.csv"
    LABELS = np.array([1, 2, 3, 4])
    def dump(name, value):
        (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
            default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item() if isinstance(x, np.generic) else str(x)), encoding="utf-8")
    def chunks():
        for chunk in pd.read_csv(DATA, chunksize=60_000, dtype={"zipcode": "string"}):
            chunk = chunk.loc[chunk.split.isin(["train", "val"])].copy()
            if len(chunk):
                yield chunk
    class CompactInputs:
        """Versioned F-B feature builder, vocabulary, low-frequency pooling and scaling."""
        def encode(self, raw):
            frame = frame_base(raw)
            result = np.empty((len(frame), len(self.columns)), dtype=np.float64)
            for i, name in enumerate(self.columns):
                if name in self.levels:
                    levels = self.levels[name]
                    result[:, i] = pd.Categorical(frame[name].where(frame[name].isin(levels), "__other__"),
                                                   categories=levels).codes
                else:
                    result[:, i] = frame[name].to_numpy(dtype=float)
            assert np.isfinite(result).all()
            return result

        def linear(self, values):
            numeric = (values[:, self.numeric] - self.mean) / self.scale
            return sparse.hstack([sparse.csr_matrix(numeric), self.onehot.transform(values[:, self.categorical])], format="csr")

        def predict_proba(self, model, raw, family):
            values = self.encode(raw)
            return model.predict_proba(self.linear(values) if family == "logistic" else values)
    def prepare():
        encoder = CompactInputs()
        counts, sizes, labels, first = {}, Counter(), Counter(), True
        for chunk in chunks():
            training = chunk.loc[chunk.split.eq("train")]
            if first and len(training):
                frame = frame_base(training)
                encoder.columns = frame.columns.tolist()
                cat_names = frame.select_dtypes(include=["string", "object"]).columns.tolist()
                counts = {name: Counter() for name in cat_names}
                first = False
            if len(training):
                frame = frame_base(training)
                for name in counts:
                    counts[name].update(frame[name].value_counts().to_dict())
                labels.update(training.severity.tolist())
            sizes.update(chunk.split.value_counts().to_dict())
        encoder.levels = {name: sorted(k for k, n in frequencies.items() if n >= 20) + ["__other__"]
                          for name, frequencies in counts.items()}
        encoder.categorical = [encoder.columns.index(name) for name in encoder.levels]
        encoder.numeric = [i for i, name in enumerate(encoder.columns) if name not in encoder.levels]
        arrays, targets, rowids, offsets = {}, {}, {}, Counter()
        for split, size in sizes.items():
            arrays[split] = np.lib.format.open_memmap(OUT / f"{split}_features.npy", mode="w+", dtype="float64", shape=(size, len(encoder.columns)))
            targets[split] = np.lib.format.open_memmap(OUT / f"{split}_labels.npy", mode="w+", dtype="int8", shape=(size,))
            rowids[split] = np.lib.format.open_memmap(OUT / f"{split}_rowids.npy", mode="w+", dtype="int64", shape=(size,))
        for chunk in chunks():
            for split, raw in chunk.groupby("split"):
                begin = offsets[split]
                end = begin + len(raw)
                arrays[split][begin:end] = encoder.encode(raw)
                targets[split][begin:end] = raw.severity.to_numpy()
                rowids[split][begin:end] = raw.index.to_numpy()
                offsets[split] = end
        for split in sizes:
            arrays[split].flush(); targets[split].flush(); rowids[split].flush()
            assert offsets[split] == sizes[split]
        x = arrays["train"]
        encoder.mean = np.array([x[:, col].mean() for col in encoder.numeric])
        encoder.scale = np.array([x[:, col].std() for col in encoder.numeric])
        encoder.scale[encoder.scale == 0] = 1
        encoder.onehot = OneHotEncoder(categories=[np.arange(len(encoder.levels[encoder.columns[i]])) for i in encoder.categorical],
                                       sparse_output=True, handle_unknown="error")
        encoder.onehot.fit(np.zeros((1, len(encoder.categorical))))
        joblib.dump(encoder, OUT / "shared_inputs.joblib", compress=3)
        counts_array = np.array([labels[int(k)] for k in LABELS])
        relative = np.sqrt(counts_array[1] / counts_array)
        weights = relative / np.average(relative, weights=counts_array)
        protocol = {"date": "2026-12-07", "seed": SEED, "feature_set": "F-B identical raw information to stage234",
            "sizes": dict(sizes), "train_class_counts": dict(labels),
            "weights_relative_to_class2": dict(zip(LABELS.tolist(), relative.tolist())),
            "weights_mean1": dict(zip(LABELS.tolist(), weights.tolist())),
            "order": ["logistic_full_none", "lightgbm_full_none", "logistic_full_sqrt", "lightgbm_full_sqrt", "error_analysis"],
            "controls": "Same rows, features, encoding/scaling, C, tree settings, seed, argmax rule; only sample weight changes",
            "logistic": "lbfgs C=1 tol=1e-4 max_iter=500; if convergence warning, warm-start with additional 1500 iterations; record it",
            "lightgbm": "200 trees lr=.05 leaves=31 min_child_samples=100 reg_lambda=1 colsample=.9 six threads deterministic",
            "preprocessing": "Weather unchanged; full-train vocabulary min_frequency20, numeric mean/std; no facility/street input",
            "comparison_limit": "Full-vs-subsample includes refit vocabulary/scaling; warm solver extension if needed is recorded; one seed",
            "test": "Never predicted; labels not used for training or selection",
            "split_limit": "Existing cross-boundary-to-train convention; not strict historical backtest",
            "weights_limit": "Weighting all rare classes, not only class1; no probability correction/calibration or threshold search",
            "data_sha256": sha256(DATA), "code_sha256": sha256(Path(__file__)),
            "error_analysis": "All 66 true class1 rows, all predicted-class1 rows, plus class1 score ranking/AP; descriptive not independent confirmation"}
        dump("protocol.json", protocol)
        print("Data ready; protocol frozen before fitting", flush=True)
        return encoder, arrays, targets, rowids, weights
    def evaluate(name, family, model, encoder, arrays, targets, rowids, fit_seconds, convergence):
        begin = time.perf_counter()
        x = arrays["val"]
        probability = np.concatenate([model.predict_proba(encoder.linear(x[i:i+30_000]) if family == "logistic" else x[i:i+30_000])
                                        for i in range(0, len(x), 30_000)])
        pred_seconds = time.perf_counter() - begin
        assert model.classes_.tolist() == LABELS.tolist()
        assert np.isfinite(probability).all() and np.allclose(probability.sum(axis=1), 1)
        predicted = LABELS[probability.argmax(axis=1)]
        y = targets["val"]
        report = classification_report(y, predicted, labels=LABELS, zero_division=0, output_dict=True)
        pd.DataFrame(report).T.to_csv(OUT / f"{name}_classification.csv")
        pd.DataFrame(confusion_matrix(y, predicted, labels=LABELS), index=LABELS, columns=LABELS).to_csv(OUT / f"{name}_confusion.csv")
        np.savez_compressed(OUT / f"{name}_validation.npz", task_row=rowids["val"], true=y, predicted=predicted, probabilities=probability)
        artifact = OUT / f"{name}.joblib"
        joblib.dump({"model": model, "inputs": encoder, "family": family, "labels": LABELS,
            "feature_set": "F-B", "status": "research, raw weather preprocessing upstream; not platform release"}, artifact, compress=3)
        loaded = joblib.load(artifact)
        test_x = encoder.linear(x[:20]) if family == "logistic" else x[:20]
        np.testing.assert_allclose(loaded["model"].predict_proba(test_x), probability[:20], atol=1e-12)
        item = {"version": name, "macro_f1": report["macro avg"]["f1-score"],
            "accuracy": float(np.mean(y == predicted)), "log_loss": log_loss(y, probability, labels=LABELS),
            "class1_precision": report["1"]["precision"], "class1_recall": report["1"]["recall"],
            "class1_f1": report["1"]["f1-score"], "class1_true_positive": int(((y == 1) & (predicted == 1)).sum()),
            "class1_false_positive": int(((y != 1) & (predicted == 1)).sum()),
            "class1_false_negative": int(((y == 1) & (predicted != 1)).sum()),
            "class1_average_precision": average_precision_score(y == 1, probability[:, 0]),
            "class1_brier": float(np.mean((probability[:, 0] - (y == 1)) ** 2)),
            "fit_seconds": fit_seconds, "validation_prediction_seconds": pred_seconds,
            "model_MB": artifact.stat().st_size / 1e6, "iterations": model.n_iter_, "solver_extensions": convergence}
        print(json.dumps(item, default=str), flush=True)
        return item
    def fit_models(encoder, arrays, targets, rowids, weights):
        # Build sparse design matrix once, then release all chunk copies before fitting.
        matrix = sparse.vstack([encoder.linear(arrays["train"][i:i+40_000])
            for i in range(0, len(arrays["train"]), 40_000)], format="csr")
        gc.collect()
        results = []
        for treatment in ["none", "sqrt"]:
            sample_weights = None if treatment == "none" else weights[targets["train"] - 1]
            for family in ["logistic", "lightgbm"]:
                begin = time.perf_counter()
                extensions = 0
                if family == "logistic":
                    model = LogisticRegression(solver="lbfgs", C=1, max_iter=500, tol=1e-4, random_state=SEED)
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always", ConvergenceWarning)
                        model.fit(matrix, targets["train"], sample_weight=sample_weights)
                    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
                        extensions = 1
                        model.set_params(warm_start=True, max_iter=1500)
                        with warnings.catch_warnings(record=True) as again:
                            warnings.simplefilter("always", ConvergenceWarning)
                            model.fit(matrix, targets["train"], sample_weight=sample_weights)
                        if any(issubclass(w.category, ConvergenceWarning) for w in again):
                            raise RuntimeError("Full logistic regression did not converge after extension")
                else:
                    model = lgb.LGBMClassifier(objective="multiclass", n_estimators=200, learning_rate=.05,
                        num_leaves=31, max_depth=-1, min_child_samples=100, reg_lambda=1,
                        colsample_bytree=.9, random_state=SEED, n_jobs=6, verbosity=-1,
                        deterministic=True, force_col_wise=True)
                    model.fit(arrays["train"], targets["train"], sample_weight=sample_weights,
                              categorical_feature=encoder.categorical, feature_name=encoder.columns)
                elapsed = time.perf_counter() - begin
                name = f"{family}_full_{treatment}"
                results.append(evaluate(name, family, model, encoder, arrays, targets, rowids, elapsed, extensions))
                pd.DataFrame(results).to_csv(OUT / "results.csv", index=False)
                del model
                gc.collect()
    def errors():
        results = pd.read_csv(OUT / "results.csv")
        tables, union = {}, set()
        for name in results.version:
            with np.load(OUT / f"{name}_validation.npz") as data:
                table = pd.DataFrame(data["probabilities"], columns=["p1", "p2", "p3", "p4"], index=data["task_row"])
                table["true"] = data["true"]
                table["predicted"] = data["predicted"]
            mask = table.true.eq(1) | table.predicted.eq(1)
            union.update(table.index[mask])
            tables[name] = table
        metadata = []
        for chunk in pd.read_csv(DATA, chunksize=60_000, dtype={"zipcode": "string"}):
            selected = chunk.index.isin(union)
            if selected.any():
                metadata.append(chunk.loc[selected])
        metadata = pd.concat(metadata).sort_index()
        trace_parts = []
        for chunk in pd.read_csv(ROOT / "Analysis/severity_stage234/trace.csv.gz", chunksize=100_000):
            selected = chunk.task_row.isin(union)
            if selected.any():
                trace_parts.append(chunk.loc[selected, ["task_row", "accident_id", "source"]])
        trace = pd.concat(trace_parts).set_index("task_row")
        metadata = metadata.join(trace)
        metadata.index.name = "task_row"
        summaries = {}
        for name, table in tables.items():
            cases = table.loc[table.true.eq(1) | table.predicted.eq(1)].join(metadata.drop(columns=["severity"]))
            cases["case_type"] = np.select([cases.true.eq(1) & cases.predicted.eq(1), cases.true.eq(1)],
                                               ["true_positive", "false_negative"], default="false_positive")
            cases["p1_rank_among_classes"] = cases[["p1", "p2", "p3", "p4"]].rank(axis=1, ascending=False, method="min").p1
            cases.to_csv(OUT / f"{name}_class1_cases.csv.gz", compression="gzip")
            true1 = cases.loc[cases.true.eq(1)]
            score = table.p1
            ranked = table.sort_values("p1", ascending=False)
            summaries[name] = {"true_class1_predicted_as": true1.predicted.value_counts().to_dict(),
                "true_class1_p1_quantiles": true1.p1.quantile([0, .25, .5, .75, 1]).to_dict(),
                "true_class1_score_percentile_median": float(score.rank(pct=True).loc[true1.index].median()),
                "true_class1_p1_rank_counts": true1.p1_rank_among_classes.value_counts().to_dict(),
                "descriptive_top1000_true1": int(ranked.head(1000).true.eq(1).sum()),
                "top1000_note": "Ranking diagnostic only, not a tuned classification threshold"}
            groups = []
            for field in ["state", "source", "weather_condition"]:
                grouped = cases.groupby([field, "case_type"], dropna=False).size().rename("n").reset_index()
                grouped["dimension"] = field
                grouped = grouped.rename(columns={field: "value"})
                groups.append(grouped)
            pd.concat(groups).to_csv(OUT / f"{name}_class1_groups.csv", index=False)
            true1.groupby(true1.start_time.str[:7]).agg(n=("true", "size"), correct=("predicted", lambda s: s.eq(1).sum()),
                p1_mean=("p1", "mean")).to_csv(OUT / f"{name}_class1_monthly.csv")
        dump("class1_error_summary.json", summaries)
        # Exact paired benefit/cost of weighting on the same validation accidents.
        paired = []
        for family in ["logistic", "lightgbm"]:
            before, after = tables[f"{family}_full_none"], tables[f"{family}_full_sqrt"]
            y = before.true
            assert before.index.equals(after.index) and before.true.equals(after.true)
            paired.append({"family": family,
                "true1_recovered": int((y.eq(1) & before.predicted.ne(1) & after.predicted.eq(1)).sum()),
                "true1_lost": int((y.eq(1) & before.predicted.eq(1) & after.predicted.ne(1)).sum()),
                "new_false_class1": int((y.ne(1) & before.predicted.ne(1) & after.predicted.eq(1)).sum()),
                "removed_false_class1": int((y.ne(1) & before.predicted.eq(1) & after.predicted.ne(1)).sum())})
        pd.DataFrame(paired).to_csv(OUT / "weighting_paired_effect.csv", index=False)
    def main():
        OUT.mkdir(parents=True, exist_ok=True)
        encoder, arrays, targets, rowids, weights = prepare()
        fit_models(encoder, arrays, targets, rowids, weights)
        errors()
        print("Full training, mild weighting and class1 error analysis complete", flush=True)


    def command():
        raise SystemExit('Run: python -u -c "import severity_class1 as s; s.main()"')

    _register('severity_class1',locals())

def _load_facilities():
    __file__ = SOURCE_FILE
    __doc__ = 'One fixed-parameter full-training facility increment over retained F-B baseline.\n\nRun: python -u -c "import severity_facilities as s; s.main()"'
    """One fixed-parameter full-training facility increment over retained F-B baseline.

    Run: python -u -c "import severity_facilities as s; s.main()"
    """
    from severity import ROOT, source_path
    import hashlib
    import json
    from pathlib import Path
    import time
    import joblib
    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    from sklearn.metrics import classification_report, confusion_matrix, log_loss, average_precision_score
    from severity_stage234 import FACILITIES, sha256
    BASE = ROOT / "Analysis/severity_class1"
    OUT = ROOT / "Analysis/severity_facilities"
    DATA = ROOT / "Data_Preparation/08_Severity_Data.csv"
    class FacilityInputs:
        """Reuse every baseline feature/encoding unchanged, append 12 observed flags."""
        def __init__(self, baseline_inputs):
            self.baseline = baseline_inputs
            self.columns = baseline_inputs.columns + FACILITIES
            self.categorical = baseline_inputs.categorical

        def encode(self, raw):
            flags = raw[FACILITIES].to_numpy(dtype=float)
            if not np.isfinite(flags).all() or not np.isin(flags, [0, 1]).all():
                raise ValueError("Facility values must be observed 0/1; unknown is not automatically zero")
            return np.column_stack([self.baseline.encode(raw), flags])

        def predict_proba(self, model, raw):
            return model.predict_proba(pd.DataFrame(self.encode(raw), columns=self.columns))
    def dump(name, data):
        (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2,
            default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item() if isinstance(x, np.generic) else str(x)), encoding="utf-8")
    def main():
        OUT.mkdir(parents=True, exist_ok=True)
        registry = json.loads((BASE / "baseline_registry.json").read_text())
        entry = next(m for m in registry["models"] if m["version"] == "lightgbm_full_none")
        assert sha256(ROOT / entry["artifact"]) == entry["sha256"]
        original_protocol = json.loads((BASE / "protocol.json").read_text())
        assert sha256(DATA) == original_protocol["data_sha256"]
        baseline = joblib.load(ROOT / entry["artifact"])
        encoder = FacilityInputs(baseline["inputs"])
        old, x, y, rowids, offsets = {}, {}, {}, {}, {"train":0, "val":0}
        counts = []
        for split in ["train", "val"]:
            old[split] = np.load(BASE / f"{split}_features.npy", mmap_mode="r")
            y[split] = np.load(BASE / f"{split}_labels.npy", mmap_mode="r")
            rowids[split] = np.load(BASE / f"{split}_rowids.npy", mmap_mode="r")
            x[split] = np.lib.format.open_memmap(OUT / f"{split}_features.npy", mode="w+", dtype="float64",
                                                 shape=(len(y[split]), len(encoder.columns)))
        # Validate same rows, labels, all 28 old features, and observed binary facilities.
        for chunk in pd.read_csv(DATA, chunksize=50_000, dtype={"zipcode": "string"}):
            for split in ["train", "val"]:
                raw = chunk.loc[chunk.split.eq(split)]
                if raw.empty:
                    continue
                begin, end = offsets[split], offsets[split] + len(raw)
                assert np.array_equal(raw.index, rowids[split][begin:end])
                assert np.array_equal(raw.severity, y[split][begin:end])
                encoded = encoder.encode(raw)
                np.testing.assert_array_equal(encoded[:, :28], old[split][begin:end])
                x[split][begin:end] = encoded
                for col in FACILITIES:
                    counts.append({"split": split, "feature": col, "n":len(raw), "ones": int(raw[col].sum())})
                offsets[split] = end
        for split in x:
            assert offsets[split] == len(y[split])
            x[split].flush()
        pd.DataFrame(counts).groupby(["split", "feature"])[["n", "ones"]].sum().to_csv(OUT / "facility_coverage.csv")
        params = baseline["model"].get_params()
        protocol = {"date":"2026-12-07", "experiment":"F-B -> F-D, one facility increment",
            "baseline":entry, "data_sha256":original_protocol["data_sha256"],
            "code_sha256":sha256(Path(__file__)), "training_rows":len(y["train"]), "validation_rows":len(y["val"]),
            "previous_features":encoder.baseline.columns, "added_features":FACILITIES,
            "total_feature_count":len(encoder.columns), "params":params,
            "controls":"same rows, labels, weather values, geographical fields and baseline encoding; same parameters and seed; no weighting/search/early stopping/calibration",
            "test":"not predicted", "scope":"single-seed retrospective validation; no geographical ablation, no street feature, baseline retained",
            "platform_limit":"unknown facilities must not be silently mapped to zero; research bundle depends on upstream weather preparation"}
        dump("protocol.json", protocol)
        print("Protocol frozen; training one full unweighted 40-feature model", flush=True)
        model = lgb.LGBMClassifier(**params)
        begin = time.perf_counter()
        model.fit(pd.DataFrame(x["train"], columns=encoder.columns, copy=False), y["train"], categorical_feature=encoder.categorical)
        fit_seconds = time.perf_counter() - begin
        probability = np.concatenate([model.predict_proba(pd.DataFrame(x["val"][i:i+30_000], columns=encoder.columns, copy=False))
            for i in range(0,len(y["val"]),30_000)])
        assert model.classes_.tolist() == [1,2,3,4]
        assert np.isfinite(probability).all() and np.allclose(probability.sum(axis=1), 1)
        predicted = model.classes_[probability.argmax(axis=1)]
        truth = y["val"]
        report = classification_report(truth,predicted,labels=[1,2,3,4],output_dict=True,zero_division=0)
        pd.DataFrame(report).T.to_csv(OUT / "classification.csv")
        pd.DataFrame(confusion_matrix(truth,predicted,labels=[1,2,3,4]),index=[1,2,3,4],columns=[1,2,3,4]).to_csv(OUT / "confusion.csv")
        np.savez_compressed(OUT / "validation.npz",task_row=rowids["val"],true=truth,predicted=predicted,probabilities=probability)
        artifact = OUT / "lightgbm_full_none_facilities.joblib"
        joblib.dump({"model":model,"inputs":encoder,"labels":[1,2,3,4],"status":"research candidate; upstream weather required"},artifact,compress=3)
        loaded = joblib.load(artifact)
        np.testing.assert_allclose(loaded["model"].predict_proba(pd.DataFrame(x["val"][:20],columns=encoder.columns)),probability[:20])
        record = {"version":"lightgbm_full_none_facilities", "macro_f1":report["macro avg"]["f1-score"],
            "accuracy":float((truth==predicted).mean()),"log_loss":log_loss(truth,probability,labels=[1,2,3,4]),
            "class1_precision":report["1"]["precision"],"class1_recall":report["1"]["recall"],
            "class1_tp":int(((truth==1)&(predicted==1)).sum()),"class1_fp":int(((truth!=1)&(predicted==1)).sum()),
            "class1_ap":average_precision_score(truth==1,probability[:,0]),"fit_seconds":fit_seconds,"model_MB":artifact.stat().st_size/1e6}
        dump("metrics.json",record)
        pd.DataFrame({"feature":encoder.columns,"split_count":model.feature_importances_,
            "gain":model.booster_.feature_importance(importance_type="gain")}).sort_values("gain",ascending=False).to_csv(OUT / "importance.csv",index=False)
        with np.load(BASE / "lightgbm_full_none_validation.npz") as b:
            assert np.array_equal(b["task_row"],rowids["val"]) and np.array_equal(b["true"],truth)
            # Recompute baseline sample predictions to verify cached prefix remains faithful.
            with __import__('warnings').catch_warnings():
                __import__('warnings').simplefilter('ignore', UserWarning)
                np.testing.assert_allclose(baseline["model"].predict_proba(old["val"][:20]),b["probabilities"][:20])
            prior_pred = b["predicted"].copy()
        paired = {"class1_recovered":int(((truth==1)&(prior_pred!=1)&(predicted==1)).sum()),
            "class1_lost":int(((truth==1)&(prior_pred==1)&(predicted!=1)).sum()),
            "new_false_class1":int(((truth!=1)&(prior_pred!=1)&(predicted==1)).sum()),
            "removed_false_class1":int(((truth!=1)&(prior_pred==1)&(predicted!=1)).sum())}
        dump("paired_class1_effect.json",paired)
        prior = pd.read_csv(BASE / "lightgbm_full_none_classification.csv",index_col=0)
        comparison = []
        for label in ["1","2","3","4"]:
            for metric in ["precision","recall","f1-score"]:
                comparison.append({"label":label,"metric":metric,"baseline":prior.loc[label,metric],
                    "facilities":report[label][metric],"delta":report[label][metric]-prior.loc[label,metric]})
        pd.DataFrame(comparison).to_csv(OUT / "per_class_comparison.csv",index=False)
        original = pd.read_csv(BASE / "results.csv").set_index("version").loc["lightgbm_full_none"]
        lines = ["道路设施增量单轮训练报告", "",
            "同样1907547条训练、669802条验证，天气和地理输入逐条保持一致；原28列编码与保存基线数组完全一致。",
            "增加12项设施及周边POI布尔字段："+", ".join(FACILITIES),
            "共40个编码前特征，未删除或改变地理字段，未加入街道；使用保留基线的同一套LightGBM参数和种子，不加权、不调参、不早停。",
            "基线Macro-F1："+str(original.macro_f1), "增量结果："+json.dumps(record,ensure_ascii=False,indent=2),
            "Macro-F1变化："+str(record["macro_f1"]-original.macro_f1),
            "Log loss变化（负为改善）："+str(record["log_loss"]-original.log_loss),
            "逐类比较：",pd.DataFrame(comparison).round(6).to_string(index=False),
            "同一记录上的1级收益/代价："+json.dumps(paired,ensure_ascii=False),
            "限制：单轮单种子，只能判断固定配置下的增量；feature_fraction保持0.9，新增字段也会改变每棵树的抽样特征组合。",
            "设施特征重要性只表示模型使用情况，不等于因果作用；可能存在设施/位置/来源代理关系。",
            "平台需要实际获取设施标记，未知不等于0；现模型包仍依赖上游天气处理。",
            "原全量基线文件校验值保持一致，未计算测试集预测，尚未将新版本替换为正式基线。",
            "协议protocol.json、研究模型joblib、validation.npz、逐类指标/混淆矩阵及设施覆盖率均已保存。",
            '复现：python -u -c "import severity_facilities as s; s.main()"；会覆盖本目录同名输出。']
        (OUT / "report.txt").write_text("\n".join(lines),encoding="utf-8")
        assert sha256(ROOT / entry["artifact"]) == entry["sha256"]
        dump("verification.json", {"all_previous_28_features_identical_rowwise":True,
            "same_train_val_rows_and_targets":True,"facility_values_observed_binary":True,
            "baseline_artifact_hash_unchanged":True,"reloaded_predictions_match":True,"test_not_predicted":True})
        print(json.dumps(record),flush=True)


    def command():
        raise SystemExit('Run: python -u -c "import severity_facilities as s; s.main()"')

    _register('severity_facilities',locals())

def _load_geo_ablation():
    __file__ = SOURCE_FILE
    __doc__ = 'One full unweighted ablation: remove county/city/ZIP, retain state/coordinates.\n\nRun: python -u -c "import severity_geo_ablation as s; s.main()"\nReference is the 40-feature facility model, not the older 28-feature baseline.'
    """One full unweighted ablation: remove county/city/ZIP, retain state/coordinates.

    Run: python -u -c "import severity_geo_ablation as s; s.main()"
    Reference is the 40-feature facility model, not the older 28-feature baseline.
    """
    from severity import ROOT, source_path
    import json
    from pathlib import Path
    import time
    import joblib
    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    from sklearn.metrics import classification_report, confusion_matrix, log_loss, average_precision_score
    from severity_stage234 import sha256
    REF = ROOT / "Analysis/severity_facilities"
    BASE = ROOT / "Analysis/severity_class1"
    OUT = ROOT / "Analysis/severity_geo_ablation"
    REMOVED = ["county", "city", "zipcode"]
    class ReducedGeographyInputs:
        def __init__(self, original):
            self.original = original
            self.columns = [c for c in original.columns if c not in REMOVED]
            self.keep = [original.columns.index(c) for c in self.columns]
            self.categorical = [self.columns.index(c) for c in original.baseline.levels if c not in REMOVED]

        def encode(self, raw):
            # Removed inputs need not be supplied and cannot influence retained features.
            data = raw.copy()
            for name in REMOVED:
                data[name] = "unknown"
            return self.original.encode(data)[:, self.keep]

        def predict_proba(self, model, raw):
            return model.predict_proba(pd.DataFrame(self.encode(raw), columns=self.columns))
    def dump(name, value):
        (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
            default=lambda x: x.item() if isinstance(x, np.generic) else str(x)), encoding="utf-8")
    def main():
        OUT.mkdir(parents=True, exist_ok=True)
        source_model = REF / "lightgbm_full_none_facilities.joblib"
        original_hash = sha256(source_model)
        source_protocol = json.loads((REF / "protocol.json").read_text(encoding="utf-8"))
        assert sha256(ROOT / "Data_Preparation/08_Severity_Data.csv") == source_protocol["data_sha256"]
        reference = joblib.load(source_model)
        encoder = ReducedGeographyInputs(reference["inputs"])
        assert len(encoder.columns) == 37 and set(REMOVED).isdisjoint(encoder.columns)
        assert {"state", "start_lat", "start_lng"}.issubset(encoder.columns)
        x, truth, rowids = {}, {}, {}
        for split in ["train", "val"]:
            old = np.load(REF / f"{split}_features.npy", mmap_mode="r")
            x[split] = np.lib.format.open_memmap(OUT / f"{split}_features.npy", mode="w+", dtype="float64", shape=(len(old),37))
            for i in range(0,len(old),50_000):
                x[split][i:i+50_000] = old[i:i+50_000][:,encoder.keep]
            x[split].flush()
            truth[split] = np.load(BASE / f"{split}_labels.npy", mmap_mode="r")
            rowids[split] = np.load(BASE / f"{split}_rowids.npy", mmap_mode="r")
            assert len(x[split]) == len(truth[split]) == len(rowids[split])
        protocol = {"date":"2026-12-07", "experiment":"explicit geography ablation from 40-feature facility reference",
            "reference_artifact":source_model.relative_to(ROOT).as_posix(),"reference_sha256":original_hash,
            "data_sha256":source_protocol["data_sha256"],"code_sha256":sha256(Path(__file__)),
            "removed_features":REMOVED,"retained_features":encoder.columns,
            "training_rows":len(truth["train"]),"validation_rows":len(truth["val"]),
            "params":reference["model"].get_params(),
            "controls":"same rows, labels, every retained encoded feature, weather preparation, facilities, parameters, seed and argmax; no weighting/tuning/early stopping",
            "scope_limit":"single seed; retained weather may carry indirect geography, including prior county-month imputation. Only explicit county/city/ZIP columns removed; no weather refit.",
            "test":"not predicted","platform":"upstream weather preparation still required"}
        dump("protocol.json",protocol)
        print("Protocol frozen; training 37 features with state and coordinates retained",flush=True)
        model = lgb.LGBMClassifier(**reference["model"].get_params())
        begin = time.perf_counter()
        model.fit(pd.DataFrame(x["train"],columns=encoder.columns,copy=False),truth["train"],categorical_feature=encoder.categorical)
        fit_seconds = time.perf_counter()-begin
        probability = np.concatenate([model.predict_proba(pd.DataFrame(x["val"][i:i+30_000],columns=encoder.columns,copy=False))
            for i in range(0,len(truth["val"]),30_000)])
        assert model.classes_.tolist() == [1,2,3,4]
        assert np.isfinite(probability).all() and np.allclose(probability.sum(axis=1),1)
        predicted = model.classes_[probability.argmax(axis=1)]
        y = truth["val"]
        report = classification_report(y,predicted,labels=[1,2,3,4],output_dict=True,zero_division=0)
        pd.DataFrame(report).T.to_csv(OUT / "classification.csv")
        pd.DataFrame(confusion_matrix(y,predicted,labels=[1,2,3,4]),index=[1,2,3,4],columns=[1,2,3,4]).to_csv(OUT / "confusion.csv")
        np.savez_compressed(OUT / "validation.npz",task_row=rowids["val"],true=y,predicted=predicted,probabilities=probability)
        artifact = OUT / "lightgbm_full_none_facilities_state_coords.joblib"
        joblib.dump({"model":model,"inputs":encoder,"labels":[1,2,3,4],"status":"research candidate; upstream weather required"},artifact,compress=3)
        loaded = joblib.load(artifact)
        np.testing.assert_allclose(loaded["model"].predict_proba(pd.DataFrame(x["val"][:20],columns=encoder.columns)),probability[:20])
        raw = pd.read_csv(ROOT / "Data_Preparation/08_Severity_Data.csv",nrows=20,dtype={"zipcode":"string"})
        assert raw.split.eq("train").all()
        np.testing.assert_array_equal(loaded["inputs"].encode(raw),x["train"][:20])
        dropped = raw.drop(columns=REMOVED)
        changed = raw.assign(county="arbitrary_county",city="arbitrary_city",zipcode="99999")
        np.testing.assert_array_equal(loaded["inputs"].encode(dropped),loaded["inputs"].encode(changed))
        np.testing.assert_allclose(loaded["inputs"].predict_proba(loaded["model"],dropped),loaded["inputs"].predict_proba(loaded["model"],changed))
        metrics = {"version":"lightgbm_full_none_facilities_state_coords","macro_f1":report["macro avg"]["f1-score"],
            "accuracy":float((predicted==y).mean()),"log_loss":log_loss(y,probability,labels=[1,2,3,4]),
            "class1_tp":int(((y==1)&(predicted==1)).sum()),"class1_fp":int(((y!=1)&(predicted==1)).sum()),
            "class1_precision":report["1"]["precision"],"class1_recall":report["1"]["recall"],
            "class1_ap":average_precision_score(y==1,probability[:,0]),"fit_seconds":fit_seconds,"model_MB":artifact.stat().st_size/1e6}
        dump("metrics.json",metrics)
        prior = pd.read_csv(REF / "classification.csv",index_col=0)
        comparisons=[]
        for label in ["1","2","3","4"]:
            for metric in ["precision","recall","f1-score"]:
                comparisons.append({"label":label,"metric":metric,"facilities_full_geo":prior.loc[label,metric],
                    "state_coords_only":report[label][metric],"delta":report[label][metric]-prior.loc[label,metric]})
        pd.DataFrame(comparisons).to_csv(OUT / "per_class_comparison.csv",index=False)
        with np.load(REF / "validation.npz") as before:
            assert np.array_equal(before["task_row"],rowids["val"]) and np.array_equal(before["true"],y)
            a=before["predicted"]
            paired={"class1_recovered":int(((y==1)&(a!=1)&(predicted==1)).sum()),
                "class1_lost":int(((y==1)&(a==1)&(predicted!=1)).sum()),
                "new_false_class1":int(((y!=1)&(a!=1)&(predicted==1)).sum()),
                "removed_false_class1":int(((y!=1)&(a==1)&(predicted!=1)).sum())}
        dump("paired_class1_effect.json",paired)
        old_metrics=json.loads((REF / "metrics.json").read_text())
        pd.DataFrame([{ "metric":m,"full_geography":old_metrics[m],"state_coords_only":metrics[m],"delta":metrics[m]-old_metrics[m]}
            for m in ["macro_f1","accuracy","log_loss","class1_tp","class1_fp","class1_ap","model_MB"]]).to_csv(OUT / "comparison.csv",index=False)
        pd.DataFrame({"feature":encoder.columns,"gain":model.booster_.feature_importance(importance_type="gain")}).sort_values("gain",ascending=False).to_csv(OUT / "importance.csv",index=False)
        assert sha256(source_model)==original_hash
        dump("verification.json",{"removed_county_city_zip":True,"retained_state_and_coordinates":True,
            "same_cohort_and_retained_features":True,"same_validation_rows_and_labels":True,
            "raw_inputs_and_reloaded_encoder_match_cached_features":True,
            "removing_or_mutating_removed_fields_does_not_change_prediction":True,
            "reference_model_hash_unchanged":True,"test_not_predicted":True})
        lines=["地理字段消融：仅保留州与经纬度", "",
            "直接对照为上一轮40特征道路设施模型；本轮同时移除county/city/zipcode，保留state/start_lat/start_lng，其他37列与上一轮逐列一致。",
            "训练1907547条，验证669802条，固定原LightGBM参数与随机种子，不加权，不调参，不改变设施、天气或原划分。",
            "本轮指标："+json.dumps(metrics,ensure_ascii=False,indent=2),
            "相对道路设施完整版：",pd.read_csv(OUT / "comparison.csv").round(6).to_string(index=False),
            "逐类比较：",pd.DataFrame(comparisons).round(6).to_string(index=False),
            "1级成对收益/代价："+json.dumps(paired,ensure_ascii=False),
            "限制：一次同时移除三个字段，只能判断整体增量，不能确定其中哪个字段有益或有害；单种子固定参数未充分调优。",
            "既有天气县/月填补保持一致，仍可能保留间接地理信息；本轮仅消融显式模型输入。colsample_bytree=0.9保持不变，但列数变化也会改变每棵树抽样的特征组合。",
            "现模型不要求提供被移除的三个原始字段；但原始天气填补仍是独立上游依赖，不能据此称为完整平台部署包。",
            "一致性核验：相同记录/标签，保留特征相同，移除或任意改变县/城市/邮编不影响新模型预测，模型重载一致，原对照文件未变。",
            "未预测测试集，未替换既有基线；成果作为独立研究版本保存。",
            '复现：python -u -c "import severity_geo_ablation as s; s.main()"；覆盖本实验目录同名输出。']
        (OUT / "report.txt").write_text("\n".join(lines),encoding="utf-8")
        print(json.dumps(metrics),flush=True)


    def command():
        raise SystemExit('Run: python -u -c "import severity_geo_ablation as s; s.main()"')

    _register('severity_geo_ablation',locals())

def _load_queue_replay():
    __file__ = SOURCE_FILE
    __doc__ = 'Development-only, arrival-aware simulation of county incident verification queues.'
    """Development-only, arrival-aware simulation of county incident verification queues."""
    from severity import ROOT, source_path
    import heapq
    import json
    from pathlib import Path
    import numpy as np
    import pandas as pd
    from severity_stage234 import ROOT, sha256
    OUT = ROOT / "Analysis/severity_queue_replay"
    DEV = ROOT / "Analysis/severity_separated_evaluation"
    CACHE = ROOT / "Analysis/severity_rolling"
    POLICIES = ["fifo", "historical_time_place", "model_p4"]
    SERVICE_MINUTES = [5, 15, 30]
    def write(name, obj):
        (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False),
                                encoding="utf-8")
    def simulate(arrival, scores, row_ids, service_minutes, stop):
        """Return completion minutes. Each heap contains released rows only."""
        order = np.lexsort((row_ids, arrival))
        completion = np.full(len(arrival), np.nan)
        pending = []
        cursor = 0
        now = float(arrival[order[0]])
        max_pending = 0
        contested = 0
        while cursor < len(order) or pending:
            if not pending:
                now = max(now, float(arrival[order[cursor]]))
            while cursor < len(order) and arrival[order[cursor]] <= now:
                i = order[cursor]
                heapq.heappush(pending, (-float(scores[i]), float(arrival[i]), int(row_ids[i]), int(i)))
                cursor += 1
            max_pending = max(max_pending, len(pending))
            if now + service_minutes > stop:
                break
            contested += int(len(pending) > 1)
            _, released, _, i = heapq.heappop(pending)
            assert released <= now
            now += service_minutes
            completion[i] = now
        return completion, max_pending, contested
    def timestamps(raw):
        """Compare instants in UTC, rejecting ambiguous/nonexistent local clock times."""
        utc = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns, UTC]")
        for zone, rows in raw.groupby("timezone", observed=True):
            try:
                times = pd.to_datetime(rows.start_time).dt.tz_localize(
                    str(zone), ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
            except (ValueError, KeyError):
                continue
            utc.loc[rows.index] = times
        return utc
    def historical_scores(past, current):
        """Freeze smoothed county/six-hour-slot rates from prior eligible labels."""
        prior = (past.severity.eq(4).sum() + .5) / (len(past) + 1)
        past = past.assign(positive=past.severity.eq(4).astype(int),
                           slot=past.start_time.dt.hour // 6)
        group = past.groupby(["state", "county", "slot"], observed=True).positive.agg(["sum", "count"])
        keys = pd.MultiIndex.from_arrays([current.state, current.county, current.start_time.dt.hour // 6])
        rates = (group["sum"] + 100 * prior) / (group["count"] + 100)
        return rates.reindex(keys).fillna(prior).to_numpy(float), float(prior)
    def metric(frame):
        done = frame.completion.notna()
        eligible30 = frame.arrival <= frame.stop - 30
        grade4 = frame.grade.eq(4)
        on_time = done & ((frame.completion - frame.arrival) <= 30)
        support = int((grade4 & eligible30).sum())
        eligible120 = grade4 & (frame.arrival <= frame.stop - 120)
        waits = (frame.completion - frame.arrival).fillna(120).clip(upper=120)
        return dict(n=len(frame), grade4_n=int(grade4.sum()), completed=int(done.sum()),
                    verified_grade4=int((done & grade4).sum()), unverified=int((~done).sum()),
                    grade4_per10=10 * float((done & grade4).sum()) / done.sum() if done.any() else None,
                    grade4_deadline_support=support, grade4_within30=int((grade4 & eligible30 & on_time).sum()),
                    grade4_recall30=float((grade4 & eligible30 & on_time).sum()) / support if support else None,
                    grade4_wait120_n=int(eligible120.sum()),
                    grade4_restricted_mean_minutes=float(waits[eligible120].mean()) if eligible120.any() else None,
                    mean_capped_wait_all=float(waits[frame.arrival <= frame.stop-120].mean())
                        if (frame.arrival <= frame.stop-120).any() else None)
    def main():
        OUT.mkdir(parents=True, exist_ok=True)
        if (OUT / "protocol.json").exists():
            raise FileExistsError("Preserve this completed or interrupted experiment")
        index = json.loads((CACHE / "cache_index.json").read_text())
        protected = [DEV / "protocol.json", DEV / "outcomes.json"]
        for fold in ["2020Q4", "2021"]:
            protected.extend(DEV / f"{fold}_{suffix}" for suffix in
                             ["evaluation.npz", "roles.csv.gz", "selection_lock.json"])
        protected.extend(CACHE / "raw_cache" / name for year in ["2020", "2021"] for name in index[year])
        hashes = {str(path.relative_to(ROOT)): sha256(path) for path in protected}
        write("protocol.json", dict(
            code_sha256=sha256(Path(__file__)), input_sha256=hashes,
            windows=["2020-12-01 to 2021-01-01", "2021-10-01 to 2022-01-01"],
            model="Previously selected B_raw P4 cached development predictions",
            policies=POLICIES, service_minutes=SERVICE_MINUTES,
            assumptions="One virtual reviewer per state/county/timezone, nonpreemptive constant service; empty initial queue; start_time proxies report arrival; exact grade revealed at completion; no expiration or travel; source omitted from priority",
            jurisdiction="state/county/timezone approximates service area; timezone normalization to UTC; invalid or DST-ambiguous clock rows excluded",
            historical="previous calibration+selection rows only, end before evaluation; last90 calendar days; county x local6hour rate shrunk by100 pseudo-observations toward global prior; fixed before evaluation",
            capacity="5/15/30 minutes per review are hypothetical sensitivity scenarios, not staffing estimates; same county arrivals and capacity for all policies",
            metrics="verified grade4 per10 completed reviews; grade4 verified within30min and denominator; capped120min wait with120min follow-up including unfinished rows; county paired deltas; contention and backlog",
            limits="weather-eligible subset and historical grade4 proxy; incomplete incident arrivals and first snapshots; no actual dispatch actions, staffing or response outcomes; previously inspected development periods; no final-test data used",
        ))
        all_scores, cohort, queue_stats, changes = [], [], [], []
        for fold, start, end in [("2020Q4", "2020-12-01", "2021-01-01"),
                                 ("2021", "2021-10-01", "2022-01-01")]:
            history = pd.concat(pd.read_pickle(CACHE / "raw_cache" / name)[
                ["base_row", "start_time", "end_time", "state", "county", "timezone", "severity"]]
                for name in index[fold[:4]]).set_index("base_row")
            assert history.index.is_unique
            roles = pd.read_csv(DEV / f"{fold}_roles.csv.gz")
            training_ids = roles.loc[roles.role.isin(["calibration", "selection"]), "base_row"]
            past = history.loc[training_ids].copy()
            past = past.loc[past.start_time.ge(pd.Timestamp(start)-pd.Timedelta(days=90))]
            assert past.end_time.lt(pd.Timestamp(start)).all()
            with np.load(DEV / f"{fold}_evaluation.npz") as saved:
                frame = history.loc[saved["base_row"]].reset_index()
                np.testing.assert_array_equal(frame.severity, saved["true"])
                frame["model_score"] = saved["B_raw"][:, 3]
            for column in ["state", "county", "timezone"]:
                past[column] = past[column].astype("string").str.strip().fillna("")
                frame[column] = frame[column].astype("string").str.strip().fillna("")
            frame["historical_score"], prior = historical_scores(past, frame)
            frame["utc"] = timestamps(frame)
            valid = frame.utc.notna() & frame.state.ne("") & frame.county.ne("") & frame.timezone.ne("")
            cohort.append(dict(fold=fold, cached_n=len(frame), scored_n=int(valid.sum()),
                               excluded=int((~valid).sum()), historical_fit_n=len(past), historical_grade4_rate=prior))
            frame = frame.loc[valid].reset_index(drop=True)
            results = []
            for (state, county, zone), group in frame.groupby(["state", "county", "timezone"], observed=True):
                origin = pd.Timestamp(start).tz_localize(zone).tz_convert("UTC")
                stop = (pd.Timestamp(end).tz_localize(zone).tz_convert("UTC")-origin).total_seconds()/60
                arrival = (group.utc-origin).dt.total_seconds().to_numpy()/60
                assert (arrival >= 0).all() and (arrival < stop).all()
                base = pd.DataFrame(dict(base_row=group.base_row.to_numpy(), grade=group.severity.to_numpy(),
                                         arrival=arrival, stop=stop))
                counts = {}
                for minutes in SERVICE_MINUTES:
                    for policy in POLICIES:
                        score = np.zeros(len(group)) if policy=="fifo" else group[
                            "model_score" if policy=="model_p4" else "historical_score"].to_numpy()
                        completion, pending, contested = simulate(arrival, score, base.base_row.to_numpy(), minutes, stop)
                        result = base.assign(completion=completion, service_minutes=minutes, policy=policy,
                                             state=state, county=county, timezone=zone)
                        results.append(result)
                        counts[minutes,policy] = int(np.isfinite(completion).sum())
                        queue_stats.append(dict(fold=fold, state=state, county=county, timezone=zone,
                            service_minutes=minutes, policy=policy, peak_pending=pending, contested_decisions=contested,
                            **metric(result)))
                    assert len({counts[minutes,p] for p in POLICIES})==1
            replay = pd.concat(results, ignore_index=True)
            replay.to_csv(OUT / f"{fold}_completion_records.csv.gz", index=False)
            for (minutes, policy), sub in replay.groupby(["service_minutes", "policy"]):
                all_scores.append(dict(fold=fold, service_minutes=int(minutes), policy=policy, **metric(sub)))
            for minutes in SERVICE_MINUTES:
                pivot = replay.loc[replay.service_minutes.eq(minutes)].pivot(index="base_row", columns="policy", values="completion")
                metadata = frame.set_index("base_row").loc[pivot.index]
                for policy in POLICIES[1:]:
                    eligible = metadata.severity.eq(4).to_numpy()
                    early = (pivot[policy] < pivot.fifo).fillna(False).to_numpy()
                    late = (pivot[policy] > pivot.fifo).fillna(False).to_numpy()
                    changes.append(dict(fold=fold, service_minutes=minutes, policy=policy,
                                        earlier_grade4=int((eligible&early).sum()), later_grade4=int((eligible&late).sum()),
                                        rescued_before_end=int((eligible&pivot.fifo.isna().to_numpy()&pivot[policy].notna().to_numpy()).sum()),
                                        displaced_past_end=int((eligible&pivot.fifo.notna().to_numpy()&pivot[policy].isna().to_numpy()).sum())))
            print(fold, all_scores[-9:], flush=True)
        pd.DataFrame(all_scores).to_csv(OUT / "scores.csv", index=False)
        pd.DataFrame(queue_stats).to_csv(OUT / "county_scores.csv", index=False)
        pd.DataFrame(changes).to_csv(OUT / "paired_completion_changes.csv", index=False)
        write("cohort.json", cohort)
        assert all(sha256(ROOT / path)==digest for path,digest in hashes.items())
        assert json.loads((OUT / "protocol.json").read_text())["code_sha256"]==sha256(Path(__file__))
        write("verification.json", dict(inputs_unchanged=True, code_hash_matches=True,
              arrival_aware=True, identical_completed_capacity_per_county=True, final_test_loaded=False))


    def command():
        main()

    _register('severity_queue_replay',locals())

def _load_rolling():
    __file__ = SOURCE_FILE
    __doc__ = 'Source/time diagnostics and strict training-period rolling backtests.\n\nRun: python -u -c "import severity_rolling as s; s.main()"\nNo existing baselines are overwritten; no 2022/2023 test prediction is made.'
    """Source/time diagnostics and strict training-period rolling backtests.

    Run: python -u -c "import severity_rolling as s; s.main()"
    No existing baselines are overwritten; no 2022/2023 test prediction is made.
    """
    from severity import ROOT, source_path
    import gc
    import json
    from pathlib import Path
    import time
    import joblib
    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    from sklearn.metrics import classification_report, confusion_matrix, average_precision_score
    from prepare_model import WEATHER_COLUMNS, weather_lag, normalize_zipcode
    from severity_stage234 import SEED, FACILITIES, NativeCategories, frame_base, sha256
    from weather_processing import WeatherImputer, NUMERIC_WEATHER, CATEGORY_WEATHER, context
    OUT = ROOT / "Analysis/severity_rolling"
    CACHE = OUT / "raw_cache"
    REF = ["state", "county", "airport_code", "timezone", "start_time", "weather_timestamp", *WEATHER_COLUMNS]
    FEATURES = ["start_time", "start_lat", "start_lng", "city", "county", "state", "zipcode", "timezone", "sunrise_sunset", *WEATHER_COLUMNS]
    def dump(name, data):
        (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2,
            default=lambda x: x.item() if isinstance(x, np.generic) else str(x)), encoding="utf-8")
    def compact(frame):
        for col in frame.select_dtypes(include=["object", "string"]):
            frame[col] = frame[col].astype("category")
        return frame
    def prepare():
        CACHE.mkdir(parents=True, exist_ok=True)
        columns = list(dict.fromkeys(["accident_id", "source", "severity", "end_time", "airport_code", "weather_timestamp",
            "street", "description", *FEATURES]))
        groups, year_files, review = [], {}, []
        cache_number = 0
        # Deterministic diagnostic cards, not a representative sample or adjudicated labels.
        card_counts = {}
        for ch in pd.read_csv(ROOT / "Data_Preparation/03_Cleaned_Data.csv", usecols=columns,
                              chunksize=200_000, dtype={"zipcode": "string"}):
            ch = ch.loc[ch.start_time.str[:4].astype(int).le(2021)].copy()
            if ch.empty:
                continue
            ch = ch.loc[weather_lag(ch).between(0, 30) & ch[list(WEATHER_COLUMNS)].isna().sum(axis=1).le(1)
                        & ch.severity.isin([1, 2, 3, 4])].copy()
            ch["month"] = ch.start_time.str[:7]
            ch["year"] = ch.start_time.str[:4].astype(int)
            for keys in [["month", "source", "state", "severity"], ["month", "source", "state", "county", "severity"]]:
                table = ch.groupby(keys, dropna=False).size().rename("n").reset_index()
                table["granularity"] = "state" if len(keys) == 4 else "county"
                groups.append(table)
            for key, sub in ch.loc[ch.severity.eq(1)].groupby(["year", "source"]):
                if key[0] not in [2020, 2021]:
                    continue
                needed = max(0, 8 - card_counts.get(key, 0))
                if needed:
                    chosen = sub.head(needed).copy()
                    review.append(chosen[["accident_id", "source", "severity", "start_time", "end_time", "state", "city", "street", "description"]])
                    card_counts[key] = card_counts.get(key, 0) + len(chosen)
            ch["zipcode"] = normalize_zipcode(ch.zipcode)
            ch["start_time"] = pd.to_datetime(ch.start_time, format="mixed")
            ch["end_time"] = pd.to_datetime(ch.end_time, format="mixed")
            ch["weather_timestamp"] = pd.to_datetime(ch.weather_timestamp, format="mixed")
            ch["base_row"] = ch.index
            ch = ch.drop(columns=["description", "street", "month"])
            for year, sub in ch.groupby("year"):
                path = CACHE / f"{year}_{cache_number}.pkl"
                compact(sub.copy()).to_pickle(path)
                year_files.setdefault(str(year), []).append(path.name)
                cache_number += 1
            print(f"Cached retained history through base row {int(ch.index.max()) if len(ch) else '-'}", flush=True)
        dump("cache_index.json", year_files)
        combined = pd.concat(groups, ignore_index=True)
        state = combined.loc[combined.granularity.eq("state")].groupby(["month", "source", "state", "severity"], dropna=False).n.sum().reset_index()
        county = combined.loc[combined.granularity.eq("county")].groupby(["month", "source", "state", "county", "severity"], dropna=False).n.sum().reset_index()
        state.to_csv(OUT / "month_source_state_labels.csv", index=False)
        for key in ["month", "source", "state"]:
            pivot = state.pivot_table(index=key, columns="severity", values="n", aggfunc="sum", fill_value=0).reindex(columns=[1,2,3,4], fill_value=0)
            pivot["total"] = pivot.sum(axis=1)
            pivot["class1_pct"] = pivot[1] / pivot.total * 100
            pivot.to_csv(OUT / f"labels_by_{key}.csv")
        # Matched observed strata compare source rates in the same county and calendar month.
        rates = county.groupby(["month", "state", "county", "source"]).n.sum().rename("n").to_frame()
        rates["class1"] = county.loc[county.severity.eq(1)].set_index(["month", "state", "county", "source"]).n
        rates["class1"] = rates.class1.fillna(0).astype(int)
        rates["class1_rate"] = rates.class1 / rates.n
        shared = rates.reset_index().groupby(["month", "state", "county"]).source.nunique()
        keys = shared.index[shared.ge(2)]
        matched = rates.reset_index().set_index(["month", "state", "county"]).loc[keys].reset_index()
        matched.to_csv(OUT / "matched_county_month_source_rates.csv", index=False)
        pd.concat(review, ignore_index=True).assign(human_label="", review_note="").to_csv(OUT / "manual_review_cards.csv", index=False, encoding="utf-8-sig")
        return year_files
    def load_period(index, start, end, training=False):
        parts = []
        for year in range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1):
            for name in index.get(str(year), []):
                frame = pd.read_pickle(CACHE / name)
                mask = frame.start_time.ge(start) & frame.start_time.lt(end)
                if training:
                    mask &= frame.end_time.lt(end)
                if mask.any():
                    parts.append(frame.loc[mask])
        result = pd.concat(parts, ignore_index=True).sort_values("base_row").reset_index(drop=True)
        return compact(result)
    def refit_weather(train, val):
        # Refit every training window; no validation observation is added to the station bank.
        imputer = WeatherImputer("temporal_region").fit(train[REF].assign(split="train"))
        output = [train.copy(), val.copy()]
        contexts = [context(raw[REF]) for raw in [train, val]]
        fill_counts = []
        for col in WEATHER_COLUMNS:
            observed = imputer.observed_[["_station", "_time", col]].dropna()
            bank = observed.groupby(["_station", "_time"])[col].agg(["first", "nunique"])
            bank = bank.loc[bank["nunique"].eq(1), ["first"]].reset_index().rename(columns={"first": "_value"}).sort_values("_time")
            for split, raw, ctx in zip(["train", "validation"], output, contexts):
                original = raw[col].isna()
                raw[col + "_was_missing"] = original.astype("int8")
                if col in NUMERIC_WEATHER:
                    raw[col] = pd.to_numeric(raw[col]).astype(float)
                else:
                    raw[col] = raw[col].astype("string")
                sources = pd.Series("observed", index=raw.index)
                query = ctx.loc[original, ["_station", "_query"]].dropna().reset_index(names="_row")
                if len(query) and len(bank):
                    matched = pd.merge_asof(query.sort_values("_query"), bank, left_on="_query", right_on="_time",
                        by="_station", direction="backward", tolerance=pd.Timedelta(minutes=30))
                    good = matched._value.notna()
                    raw.loc[matched.loc[good, "_row"], col] = matched.loc[good, "_value"].to_numpy()
                    sources.loc[matched.loc[good, "_row"]] = "prior_training_station"
                if col in NUMERIC_WEATHER:
                    for keys, stats in imputer.groups_.items():
                        missing = raw[col].isna()
                        if not missing.any():
                            break
                        lookup = pd.MultiIndex.from_frame(ctx.loc[missing, list(keys)])
                        med = stats[(col, "median")].reindex(lookup).to_numpy()
                        count = stats[(col, "count")].reindex(lookup).to_numpy()
                        use = (count >= 30) & pd.notna(med)
                        positions = raw.index[missing][use]
                        raw.loc[positions, col] = med[use]
                        sources.loc[positions] = "_".join(keys)
                    missing = raw[col].isna()
                    raw.loc[missing, col] = imputer.medians_[col]
                    sources.loc[missing] = "global"
                else:
                    missing = raw[col].isna()
                    raw.loc[missing, col] = "Unknown"
                    sources.loc[missing] = "unknown"
                for source, n in sources.value_counts().items():
                    fill_counts.append({"split": split, "field": col, "fill_source": source, "n": int(n)})
            del bank, observed
            gc.collect()
        for raw in output:
            raw["weather_missing_n"] = raw[[col + "_was_missing" for col in WEATHER_COLUMNS]].sum(axis=1)
            for name in FACILITIES:
                raw[name] = 0  # Only to satisfy shared feature builder; facilities are dropped from F-B.
        del contexts, imputer
        return output[0], output[1], fill_counts
    def grouped_metrics(truth, pred, frame):
        records = []
        for dimension in ["source", "state"]:
            for value, positions in frame.groupby(dimension, observed=True).groups.items():
                pos = np.array(list(positions))
                actual = truth[pos]
                guessed = pred[pos]
                n1 = int((actual == 1).sum())
                tp = int(((actual == 1) & (guessed == 1)).sum())
                fp = int(((actual != 1) & (guessed == 1)).sum())
                records.append({"dimension": dimension, "value": value, "n": len(pos), "class1_n": n1,
                    "class1_tp": tp, "class1_fp": fp, "class1_recall": tp / n1 if n1 else np.nan})
        return pd.DataFrame(records)
    def rolling(index):
        schedule = [("2020Q2", "2020-04-01", "2020-07-01"), ("2020Q3", "2020-07-01", "2020-10-01"), ("2020Q4", "2020-10-01", "2021-01-01")]
        protocol = {"date": "2026-12-07", "seed": SEED, "model": "Unweighted LightGBM, baseline 200 trees/settings",
            "feature_set": "F-B identical raw feature information", "schedule": schedule,
            "windows": ["expanding_since_2016", "recent12months"],
            "training_rule": "start in training window; end strictly before cutoff; no original cross-boundary reassignment in this sensitivity experiment",
            "weather": "Refit region/month/global statistics and station reference on each training window only. Validation missing values cannot use any validation observations; conservative frozen-station mode, different from batch-context preparation of main baseline.",
            "comparison": "Same quarter validation rows for both windows; no weighting, search, early stopping, resampling or test predictions",
            "claim_limit": "Backtest of end-time availability; actual severity publication time unknown. Source effects observational, county-month strata do not control exact road/incident.",
            "manual_cards": "Deterministic first up to8 class1 examples per source/year in2020/2021; not a representative sample or relabeling authority",
            "code_sha256": sha256(Path(__file__)), "clean_data_sha256": sha256(ROOT / "Data_Preparation/03_Cleaned_Data.csv")}
        dump("protocol.json", protocol)
        results = []
        for quarter, cutoff, val_end in schedule:
            validation = load_period(index, cutoff, val_end)
            for window in ["expanding", "recent12"]:
                start = "2016-01-01" if window == "expanding" else str((pd.Timestamp(cutoff) - pd.DateOffset(years=1)).date())
                training = load_period(index, start, cutoff, training=True)
                name = quarter + "_" + window
                print(f"{name}: train {len(training):,}, validation {len(validation):,}; refitting weather", flush=True)
                begin = time.perf_counter()
                train, val, filling = refit_weather(training, validation)
                del training
                gc.collect()
                x = frame_base(train)
                encoder = NativeCategories().fit(x)
                encoded = encoder.transform(x)
                y = train.severity.to_numpy()
                model = lgb.LGBMClassifier(objective="multiclass", n_estimators=200, learning_rate=.05,
                    num_leaves=31, min_child_samples=100, reg_lambda=1, colsample_bytree=.9,
                    random_state=SEED, n_jobs=6, verbosity=-1, deterministic=True, force_col_wise=True)
                model.fit(encoded, y, categorical_feature=list(encoder.levels))
                del encoded, x
                probability = np.concatenate([model.predict_proba(encoder.transform(frame_base(val.iloc[i:i+30_000])))
                    for i in range(0, len(val), 30_000)])
                assert model.classes_.tolist() == [1,2,3,4]
                assert np.allclose(probability.sum(axis=1), 1) and np.isfinite(probability).all()
                predicted = model.classes_[probability.argmax(axis=1)]
                truth = val.severity.to_numpy()
                report = classification_report(truth, predicted, labels=[1,2,3,4], output_dict=True, zero_division=0)
                pd.DataFrame(report).T.to_csv(OUT / f"{name}_classification.csv")
                pd.DataFrame(confusion_matrix(truth, predicted, labels=[1,2,3,4]), index=[1,2,3,4], columns=[1,2,3,4]).to_csv(OUT / f"{name}_confusion.csv")
                grouped_metrics(truth, predicted, val).to_csv(OUT / f"{name}_groups.csv", index=False)
                pd.DataFrame(filling).to_csv(OUT / f"{name}_weather_fills.csv", index=False)
                train.groupby(["source", "severity"], observed=True).size().rename("n").to_csv(OUT / f"{name}_train_source_labels.csv")
                np.savez_compressed(OUT / f"{name}_validation.npz", base_row=val.base_row.to_numpy(), true=truth, predicted=predicted, probabilities=probability)
                joblib.dump({"model": model, "encoder": encoder, "feature_set": "F-B", "status": "backtest_only; refitted weather upstream"}, OUT / f"{name}.joblib", compress=3)
                n1 = int((truth == 1).sum())
                tp = int(((truth == 1) & (predicted == 1)).sum())
                fp = int(((truth != 1) & (predicted == 1)).sum())
                record = {"quarter": quarter, "window": window, "train_start": start, "train_cutoff": cutoff,
                    "n_train": len(train), "n_val": len(val), "train_class1": int((y == 1).sum()),
                    "val_class1": n1, "macro_f1": report["macro avg"]["f1-score"],
                    "class1_tp": tp, "class1_fp": fp, "class1_recall": tp/n1 if n1 else None,
                    "class1_precision": tp/(tp+fp) if tp+fp else 0,
                    "class1_ap": average_precision_score(truth == 1, probability[:, 0]) if n1 else None,
                    "preprocess_train_eval_seconds": time.perf_counter()-begin}
                results.append(record)
                pd.DataFrame(results).to_csv(OUT / "rolling_results.csv", index=False)
                print(json.dumps(record), flush=True)
                del train, val, model, encoder, probability
                gc.collect()
            del validation
            gc.collect()
        print("Diagnostics and six rolling fits complete", flush=True)
    def main():
        OUT.mkdir(parents=True, exist_ok=True)
        index = prepare()
        rolling(index)


    def command():
        raise SystemExit('Run: python -u -c "import severity_rolling as s; s.main()"')

    _register('severity_rolling',locals())

def _load_runtime():
    __file__ = SOURCE_FILE
    __doc__ = 'Deterministic weather preparation and research JSON prediction entry point.'
    """Deterministic weather preparation and research JSON prediction entry point."""
    from severity import ROOT, source_path
    import argparse
    import json
    from pathlib import Path
    from datetime import datetime
    from zoneinfo import ZoneInfo
    import joblib
    import numpy as np
    import pandas as pd
    from weather_processing import NUMERIC_WEATHER, CATEGORY_WEATHER, GROUP_KEYS, context
    from severity_stage234 import FACILITIES
    from prepare_model import normalize_zipcode
    BUNDLE=ROOT/'Analysis/severity_runtime/runtime.joblib'
    WEATHER=NUMERIC_WEATHER+CATEGORY_WEATHER
    LIMITS={'temperature_c':(-60,60),'humidity_pct':(0,100),'pressure_hpa':(800,1100),'visibility_km':(0,160),'wind_speed_kmh':(0,400)}
    class FrozenWeather:
        """Row-independent region/month medians; no current-batch/station borrowing."""
        def fit(self,raw):
            ctx=context(raw)
            self.global_medians=raw[NUMERIC_WEATHER].median()
            if self.global_medians.isna().any(): raise ValueError('Missing training weather field')
            self.groups={tuple(keys):ctx.groupby(keys)[NUMERIC_WEATHER].agg(['median','count']) for keys in [GROUP_KEYS,['state','month']]}
            return self
        def transform(self,raw):
            result=raw.copy().reset_index(drop=True); ctx=context(result)
            for col in WEATHER:
                result[col+'_was_missing']=result[col].isna().astype('int8')
                if col in NUMERIC_WEATHER:
                    result[col]=pd.to_numeric(result[col]).astype(float)
                    for keys,stats in self.groups.items():
                        index=pd.MultiIndex.from_frame(ctx[list(keys)])
                        med=stats[(col,'median')].reindex(index).to_numpy()
                        count=stats[(col,'count')].reindex(index).to_numpy()
                        take=result[col].isna() & (count>=30) & pd.notna(med)
                        result.loc[take,col]=med[take]
                    result[col]=result[col].fillna(self.global_medians[col])
                else: result[col]=result[col].astype('string').fillna('Unknown')
            result['weather_missing_n']=result[[c+'_was_missing' for c in WEATHER]].sum(axis=1).astype('int8')
            result['zipcode']=normalize_zipcode(result.zipcode)
            return result
    def validate_record(record, *, facilities=FACILITIES):
        """Canonical SI inputs; explicit IANA zone and local ISO timestamps."""
        if not isinstance(record,dict): raise ValueError('Each record must be an object')
        required=['start_time','weather_timestamp','timezone','state','county','city','zipcode','sunrise_sunset','start_lat','start_lng',*facilities,*WEATHER]
        missing=[c for c in required if c not in record]
        if missing: raise ValueError('Missing fields: '+','.join(missing))
        r={k:record[k] for k in required}
        try: zone=ZoneInfo(r['timezone'])
        except (KeyError,ValueError,TypeError): raise ValueError('timezone must be an IANA zone')
        dates=[]
        for name in ['start_time','weather_timestamp']:
            try: value=datetime.fromisoformat(r[name].replace('Z','+00:00'))
            except (TypeError,ValueError,AttributeError): raise ValueError(name+' must be an ISO timestamp')
            if value.tzinfo is None:
                d0=value.replace(tzinfo=zone,fold=0); d1=value.replace(tzinfo=zone,fold=1)
                if d0.utcoffset()!=d1.utcoffset(): raise ValueError(name+' is ambiguous/nonexistent; use an explicit offset')
                value=d0
            local=value.astimezone(zone)
            # Normalize UTC/offset timestamps to the specified location's clock.
            r[name]=local.replace(tzinfo=None).isoformat(sep=' ')
            dates.append(value.timestamp())
        lag=(dates[0]-dates[1])/60
        if not 0<=lag<=30: raise ValueError('Weather observation must precede event by0..30 minutes')
        for name,lo,hi in [('start_lat',17,72),('start_lng',-180,-60)]:
            value=r[name]
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value) or not lo<=value<=hi: raise ValueError(name+' invalid')
        for name in facilities:
            if not isinstance(r[name],(int,bool)) or r[name] not in [0,1]: raise ValueError(name+' requires observed0/1; unknown is unsupported')
        for name,(lo,hi) in LIMITS.items():
            value=r[name]
            if value is not None and (isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value) or not lo<=value<=hi): raise ValueError(name+' out of range')
        for name in CATEGORY_WEATHER:
            if r[name] is not None and (not isinstance(r[name],str) or not r[name].strip()): raise ValueError(name+' must be nonempty text or null')
        if sum(r[c] is None for c in WEATHER)>1: raise ValueError('At most one missing weather value is supported')
        for name in ['state','county','city','zipcode','sunrise_sunset']:
            if not isinstance(r[name],str) or not r[name].strip(): raise ValueError(name+' must be nonempty text')
        r['state']=r['state'].strip().upper()
        if len(r['state'])!=2 or not r['state'].isalpha(): raise ValueError('state requires two-letter code')
        if r['sunrise_sunset'].strip().casefold() not in ['day','night']: raise ValueError('sunrise_sunset must be Day or Night')
        if pd.isna(normalize_zipcode(pd.Series([r['zipcode']])).iloc[0]): raise ValueError('zipcode invalid')
        r['airport_code']='external_observation'  # Context identifier only; no station lookup.
        return r
    class SeverityRuntime:
        def __init__(self,bundle_path=BUNDLE):
            self.bundle=joblib.load(bundle_path)
        def prepare(self,records):
            if not isinstance(records,list) or not 1<=len(records)<=100: raise ValueError('records must contain1..100 items')
            return self.bundle['weather'].transform(pd.DataFrame([validate_record(r) for r in records]))
        def predict(self,records):
            prepared=self.prepare(records); encoder=self.bundle['inputs']; x=encoder.encode(prepared)
            if not np.isfinite(x).all(): raise ValueError('Prepared features invalid')
            p=self.bundle['model'].predict_proba(pd.DataFrame(x,columns=encoder.columns))
            if not np.isfinite(p).all() or not np.allclose(p.sum(axis=1),1): raise ValueError('Invalid probabilities')
            vocabulary_encoder=encoder
            while hasattr(vocabulary_encoder,'original'): vocabulary_encoder=vocabulary_encoder.original
            levels_by_column=vocabulary_encoder.baseline.levels
            result=[]
            for _,row in prepared.iterrows():
                result.append({'filled_weather_fields':[c for c in WEATHER if row[c+'_was_missing']],
                 'unseen_categories':[c for c,levels in levels_by_column.items() if str(row[c]).strip().casefold() not in levels]})
            for d,prob in zip(result,p):
                d.update(probabilities={str(i+1):float(v) for i,v in enumerate(prob)},most_likely_grade=str(int(prob.argmax()+1)))
            return {'model_version':'runtime_frozen_region_v1','status':'research_only','probability_calibrated':False,
              'scope':'historical_mixed_report_sources;conditional_on_accident','source_generalization_accepted':False,
              'grade1_validation':'insufficient_discrimination','predictions':result}
    def main():
        parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--input',required=True); parser.add_argument('--output',required=True)
        args=parser.parse_args(); payload=json.loads(Path(args.input).read_text(encoding='utf-8-sig'))
        result=SeverityRuntime().predict(payload['records'])
        with Path(args.output).open('x',encoding='utf-8') as out: json.dump(result,out,ensure_ascii=False,indent=2,allow_nan=False)


    def command():
        main()

    _register('severity_runtime',locals())

def _load_local_service():
    __file__ = SOURCE_FILE
    __doc__ = 'Local research HTTP wrapper. Run: python severity_local_service.py --port8765'
    """Local research HTTP wrapper. Run: python severity_local_service.py --port8765"""
    from severity import ROOT, source_path
    import argparse
    import json
    from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
    from threading import Lock
    from severity_runtime import SeverityRuntime
    def create_server(port=8765, runtime=None):
        runtime=SeverityRuntime() if runtime is None else runtime
        model_version=getattr(runtime,'model_version','runtime_frozen_region_v1')
        lock=Lock()
        class Handler(BaseHTTPRequestHandler):
            def reply(self,status,payload):
                data=json.dumps(payload,ensure_ascii=False,allow_nan=False).encode('utf-8')
                self.send_response(status); self.send_header('Content-Type','application/json; charset=utf-8'); self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
            def do_GET(self):
                if self.path!='/health': return self.reply(404,{'error':'not_found'})
                self.reply(200,{'status':'research_only','model_version':model_version,'source_generalization_accepted':False})
            def do_POST(self):
                if self.path!='/predict': return self.reply(404,{'error':'not_found'})
                try:
                    size=int(self.headers.get('Content-Length','0'))
                    if not 0<size<=1000000: raise ValueError('Body must contain1..1000000 bytes')
                    obj=json.loads(self.rfile.read(size))
                    if not isinstance(obj,dict): raise ValueError('Body must be an object')
                    with lock: result=runtime.predict(obj.get('records'))
                    self.reply(200,result)
                except (ValueError,TypeError,KeyError) as error: self.reply(400,{'error':'invalid_input','message':str(error)})
            def log_message(self,*args): pass
        return ThreadingHTTPServer(('127.0.0.1',port),Handler)


    def command():
        p = argparse.ArgumentParser()
        p.add_argument('--port', type=int, default=8765)
        p.add_argument('--model', choices=['existing', 'b-research'], default='existing')
        args = p.parse_args()
        runtime = None
        if args.model == 'b-research':
            from severity_research_b import SeverityResearchB
            runtime = SeverityResearchB()
        print(f'Research endpoint http://127.0.0.1:{args.port}', flush=True)
        server = create_server(args.port, runtime)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()

    _register('severity_local_service',locals())

def _load_priority123():
    __file__ = SOURCE_FILE
    __doc__ = 'Sequential tuning -> single-geography ablations -> CatBoost challenge.\n\nRun: python -u -c "import severity_priority123 as s; s.main()"\nModels are selected on a training-period 2020Q4 fold. Test is never predicted.'
    """Sequential tuning -> single-geography ablations -> CatBoost challenge.

    Run: python -u -c "import severity_priority123 as s; s.main()"
    Models are selected on a training-period 2020Q4 fold. Test is never predicted.
    """
    from severity import ROOT, source_path
    import gc
    import itertools
    import json
    import sys
    import time
    from pathlib import Path
    import joblib
    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    from sklearn.metrics import classification_report, confusion_matrix, log_loss, average_precision_score
    from severity_stage234 import FACILITIES, NativeCategories, frame_base, sha256, SEED
    from severity_class1 import CompactInputs
    from severity_facilities import FacilityInputs
    from severity_rolling import load_period, refit_weather
    OUT = ROOT / "Analysis/severity_priority123"
    REF = ROOT / "Analysis/severity_facilities"
    BASE = ROOT / "Analysis/severity_class1"
    ROLL = ROOT / "Analysis/severity_rolling"
    sys.path.insert(0, str(ROOT / "Analysis/model123_vendor"))
    def dump(name, obj):
        (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2,
            default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x)),encoding="utf-8")
    def full_frame(raw):
        return pd.concat([frame_base(raw),raw[FACILITIES]],axis=1)
    class SubsetInputs:
        def __init__(self, original, removed=()):
            self.original=original
            self.removed=list(removed)
            self.columns=[c for c in original.columns if c not in removed]
            self.keep=[original.columns.index(c) for c in self.columns]
            self.categorical=[self.columns.index(c) for c in original.baseline.levels if c not in removed]

        def encode(self,raw):
            raw=raw.copy()
            for name in self.removed:
                raw[name]="unknown"
            return self.original.encode(raw)[:,self.keep]

        def predict_proba(self,model,raw):
            return model.predict_proba(pd.DataFrame(self.encode(raw),columns=self.columns))
    class CatInputs:
        def __init__(self, original):
            self.original=original
            self.columns=original.columns
            self.categories=list(original.baseline.levels)

        def decode(self,array):
            frame=pd.DataFrame(array,columns=self.columns,copy=True)
            for col in self.categories:
                values=np.array(self.original.baseline.levels[col],dtype=object)
                frame[col]=values[array[:,self.columns.index(col)].astype(int)]
            return frame

        def predict_proba(self,model,raw):
            return model.predict_proba(self.decode(self.original.encode(raw)))
    def metric_values(truth, probability):
        prediction=np.array([1,2,3,4])[probability.argmax(axis=1)]
        report=classification_report(truth,prediction,labels=[1,2,3,4],zero_division=0,output_dict=True)
        item={"macro_f1":report["macro avg"]["f1-score"],"accuracy":float(np.mean(truth==prediction)),
            "log_loss":log_loss(truth,probability,labels=[1,2,3,4]),
            "class1_tp":int(((truth==1)&(prediction==1)).sum()),"class1_fp":int(((truth!=1)&(prediction==1)).sum()),
            "class1_ap":average_precision_score(truth==1,probability[:,0]) if (truth==1).any() else None}
        for label in [1,2,3,4]:
            for m in ["precision","recall","f1-score"]:
                item[f"class{label}_{m}"]=report[str(label)][m]
        return item,report,prediction
    def prepare_inner():
        print("Preparing inner fold: train before2020-10, validate2020Q4; refit weather",flush=True)
        index=json.loads((ROLL/"cache_index.json").read_text())
        train=load_period(index,"2016-01-01","2020-10-01",training=True)
        val=load_period(index,"2020-10-01","2021-01-01")
        # Facility flags were not needed by F-B rolling cache; recover them through
        # audited base-row -> task-row -> retained full-training row mappings.
        trace=[]
        for chunk in pd.read_csv(BASE.parent/"severity_stage234/trace.csv.gz",usecols=["base_row","task_row","split"],chunksize=200_000):
            trace.append(chunk.loc[chunk.split.eq("train"),["base_row","task_row"]])
        mapping=pd.concat(trace).set_index("base_row").task_row
        train_rows=np.load(BASE/"train_rowids.npy",mmap_mode="r")
        feature_data=np.load(REF/"train_features.npy",mmap_mode="r")
        labels=np.load(BASE/"train_labels.npy",mmap_mode="r")
        positions=pd.Index(train_rows)
        flags=[]
        for raw in [train,val]:
            pos=positions.get_indexer(mapping.reindex(raw.base_row).to_numpy())
            assert (pos>=0).all() and np.array_equal(raw.severity,labels[pos])
            flags.append(feature_data[pos,28:].copy())
        assert train.end_time.lt("2020-10-01").all()
        assert train.start_time.lt("2020-10-01").all()
        assert val.start_time.ge("2020-10-01").all() and val.start_time.lt("2021-01-01").all()
        a,b,fills=refit_weather(train,val)
        del train,val,trace,mapping,feature_data,positions
        gc.collect()
        for raw,values in zip([a,b],flags):
            for i,col in enumerate(FACILITIES):
                raw[col]=values[:,i].astype("int8")
        assert np.isin(flags[0],[0,1]).all() and np.isin(flags[1],[0,1]).all()
        small=CompactInputs()
        frame=frame_base(a)
        native=NativeCategories().fit(frame)
        small.columns=frame.columns.tolist()
        small.levels=native.levels
        small.categorical=[small.columns.index(c) for c in small.levels]
        encoder=FacilityInputs(small)
        del frame,native,flags
        for split,raw in [("inner_train",a),("inner_val",b)]:
            data=np.lib.format.open_memmap(OUT/f"{split}_features.npy",mode="w+",dtype="float64",shape=(len(raw),40))
            for i in range(0,len(raw),40_000):
                data[i:i+40_000]=encoder.encode(raw.iloc[i:i+40_000])
            data.flush()
            np.save(OUT/f"{split}_labels.npy",raw.severity.to_numpy())
            np.save(OUT/f"{split}_base_rows.npy",raw.base_row.to_numpy())
        b.head(20).to_csv(OUT/"inner_validation_examples.csv",index=False)
        joblib.dump(encoder,OUT/"inner_inputs.joblib",compress=3)
        pd.DataFrame(fills).to_csv(OUT/"inner_weather_fills.csv",index=False)
        dump("inner_cohort.json",{"n_train":len(a),"n_val":len(b),"train_class1":int(a.severity.eq(1).sum()),
            "val_class1":int(b.severity.eq(1).sum()),"train_max_end":str(a.end_time.max()),
            "facilities_restored_from_verified_original_values":True,
            "weather":"refit per training fold; frozen training-only station reference; no validation observations used"})
        del a,b,encoder
        gc.collect()
    def inner_arrays():
        return (np.load(OUT/"inner_train_features.npy",mmap_mode="r"),np.load(OUT/"inner_val_features.npy",mmap_mode="r"),
                np.load(OUT/"inner_train_labels.npy",mmap_mode="r"),np.load(OUT/"inner_val_labels.npy",mmap_mode="r"),
                joblib.load(OUT/"inner_inputs.joblib"))
    def predict_lgb(model,array,columns):
        return np.concatenate([model.predict_proba(pd.DataFrame(array[i:i+30_000],columns=columns,copy=False))
            for i in range(0,len(array),30_000)])
    def tune_lgb(params):
        x,v,y,z,encoder=inner_arrays()
        results=[]
        configs=[("control_200",31,100,200,False)]+[
            (f"leaves{leaf}_min{minimum}",leaf,minimum,600,True)
            for leaf,minimum in itertools.product([31,63,127],[100,300,1000])]
        for name,leaf,minimum,rounds,stopping in configs:
            print("STEP1 inner candidate "+name,flush=True)
            config={**params,"num_leaves":leaf,"min_child_samples":minimum,"n_estimators":rounds}
            model=lgb.LGBMClassifier(**config)
            begin=time.perf_counter()
            kwargs={}
            if stopping:
                kwargs={"eval_set":[(pd.DataFrame(v,columns=encoder.columns,copy=False),z)],"eval_metric":"multi_logloss",
                    "callbacks":[lgb.early_stopping(40,first_metric_only=True,verbose=False)]}
            model.fit(pd.DataFrame(x,columns=encoder.columns,copy=False),y,categorical_feature=encoder.categorical,**kwargs)
            probability=predict_lgb(model,v,encoder.columns)
            metrics,_,_=metric_values(z,probability)
            result={"candidate":name,"num_leaves":leaf,"min_child_samples":minimum,
                "selected_rounds":int(model.best_iteration_ or rounds),"fit_eval_seconds":time.perf_counter()-begin,**metrics}
            results.append(result)
            pd.DataFrame(results).to_csv(OUT/"step1_inner_search.csv",index=False)
            print(json.dumps(result),flush=True)
            del model,probability
            gc.collect()
        # Include the untouched control: optimization is not forced to choose a worse configuration.
        table=pd.DataFrame(results).sort_values(["macro_f1","log_loss","selected_rounds"],ascending=[False,True,True])
        selected=table.iloc[0]
        chosen={**params,"num_leaves":int(selected.num_leaves),"min_child_samples":int(selected.min_child_samples),
            "n_estimators":int(selected.selected_rounds)}
        dump("step1_selected.json",{"candidate":selected.candidate,"params":chosen,"inner_metrics":selected.to_dict()})
        return chosen
    def evaluate_full(name,model,inputs,probability,fit_seconds,extra=None):
        truth=np.load(BASE/"val_labels.npy",mmap_mode="r")
        rowids=np.load(BASE/"val_rowids.npy",mmap_mode="r")
        assert model.classes_.tolist()==[1,2,3,4]
        assert np.isfinite(probability).all() and np.allclose(probability.sum(axis=1),1)
        metrics,report,predicted=metric_values(truth,probability)
        pd.DataFrame(report).T.to_csv(OUT/f"{name}_classification.csv")
        pd.DataFrame(confusion_matrix(truth,predicted,labels=[1,2,3,4]),index=[1,2,3,4],columns=[1,2,3,4]).to_csv(OUT/f"{name}_confusion.csv")
        np.savez_compressed(OUT/f"{name}_validation.npz",task_row=rowids,true=truth,predicted=predicted,probabilities=probability)
        artifact=OUT/f"{name}.joblib"
        joblib.dump({"model":model,"inputs":inputs,"status":"research; weather preparation upstream"},artifact,compress=3)
        loaded=joblib.load(artifact)
        raw=pd.read_csv(ROOT/"Data_Preparation/08_Severity_Data.csv",nrows=20,dtype={"zipcode":"string"})
        np.testing.assert_allclose(loaded["inputs"].predict_proba(loaded["model"],raw),inputs.predict_proba(model,raw),rtol=1e-10,atol=1e-12)
        record={"version":name,"fit_seconds":fit_seconds,"model_MB":artifact.stat().st_size/1e6,**metrics,**(extra or {})}
        existing=pd.read_csv(OUT/"full_results.csv").to_dict("records") if (OUT/"full_results.csv").exists() else []
        existing=[r for r in existing if r["version"]!=name]+[record]
        pd.DataFrame(existing).to_csv(OUT/"full_results.csv",index=False)
        print("FULL "+json.dumps(record),flush=True)
        return record
    def full_lgb(name,params,original,removed=()):
        print("Full training "+name,flush=True)
        inputs=SubsetInputs(original,removed)
        x=np.load(REF/"train_features.npy",mmap_mode="r")
        v=np.load(REF/"val_features.npy",mmap_mode="r")
        y=np.load(BASE/"train_labels.npy",mmap_mode="r")
        data=x if not removed else x[:,inputs.keep]
        model=lgb.LGBMClassifier(**params)
        begin=time.perf_counter()
        model.fit(pd.DataFrame(data,columns=inputs.columns,copy=False),y,categorical_feature=inputs.categorical)
        elapsed=time.perf_counter()-begin
        del data
        probability=np.concatenate([model.predict_proba(pd.DataFrame(v[i:i+30_000][:,inputs.keep],columns=inputs.columns))
            for i in range(0,len(v),30_000)])
        record=evaluate_full(name,model,inputs,probability,elapsed,{"removed":",".join(removed),"seed":params["random_state"]})
        # Explicitly verify the removed raw column cannot affect an ablated model.
        if removed:
            raw=pd.read_csv(ROOT/"Data_Preparation/08_Severity_Data.csv",nrows=20,dtype={"zipcode":"string"})
            altered=raw.assign(**{c:"arbitrary_value" for c in removed})
            np.testing.assert_array_equal(inputs.encode(raw.drop(columns=list(removed))),inputs.encode(altered))
        del model,probability
        gc.collect()
        return record
    def catboost_challenge(original):
        from catboost import CatBoostClassifier, Pool
        x,v,y,z,fold_encoder=inner_arrays()
        decoded=CatInputs(fold_encoder)
        print("STEP3 constructing CatBoost training pool",flush=True)
        training=Pool(decoded.decode(x),label=y,cat_features=decoded.categories)
        validation=Pool(decoded.decode(v),label=z,cat_features=decoded.categories)
        candidates=[]
        for depth in [6,8]:
            print(f"STEP3 CatBoost inner depth{depth}",flush=True)
            begin=time.perf_counter()
            config={"iterations":400,"depth":depth,"learning_rate":.05,"l2_leaf_reg":3,
                "loss_function":"MultiClass","eval_metric":"MultiClass","random_seed":SEED,
                "thread_count":6,"max_ctr_complexity":1,"counter_calc_method":"SkipTest",
                "used_ram_limit":"3gb","allow_writing_files":False,
                "task_type":"GPU","devices":"0","gpu_ram_part":.75,"border_count":254}
            model=CatBoostClassifier(**config)
            model.fit(training,eval_set=validation,early_stopping_rounds=40,use_best_model=True,verbose=100)
            metrics,_,_=metric_values(z,model.predict_proba(validation))
            row={"depth":depth,"selected_rounds":model.tree_count_,"fit_eval_seconds":time.perf_counter()-begin,**metrics}
            candidates.append(row)
            pd.DataFrame(candidates).to_csv(OUT/"step3_catboost_inner.csv",index=False)
            print(json.dumps(row),flush=True)
            del model
            gc.collect()
        selected=pd.DataFrame(candidates).sort_values(["macro_f1","log_loss"],ascending=[False,True]).iloc[0]
        config.update(depth=int(selected.depth),iterations=int(selected.selected_rounds))
        dump("step3_selected.json",{"params":config,"inner_metrics":selected.to_dict()})
        del training,validation,x,v
        gc.collect()
        inputs=CatInputs(original)
        x=np.load(REF/"train_features.npy",mmap_mode="r")
        y=np.load(BASE/"train_labels.npy",mmap_mode="r")
        v=np.load(REF/"val_features.npy",mmap_mode="r")
        print("STEP3 full CatBoost training",flush=True)
        pool=Pool(inputs.decode(x),label=y,cat_features=inputs.categories)
        model=CatBoostClassifier(**config)
        begin=time.perf_counter()
        model.fit(pool,verbose=100)
        elapsed=time.perf_counter()-begin
        del pool
        gc.collect()
        probability=np.concatenate([model.predict_proba(inputs.decode(v[i:i+30_000])) for i in range(0,len(v),30_000)])
        evaluate_full("step3_catboost_full",model,inputs,probability,elapsed,{"depth":int(selected.depth)})
    def main():
        OUT.mkdir(parents=True,exist_ok=True)
        reference=joblib.load(REF/"lightgbm_full_none_facilities.joblib")
        source=json.loads((REF/"protocol.json").read_text())
        assert sha256(ROOT/"Data_Preparation/08_Severity_Data.csv")==source["data_sha256"]
        model_hash=sha256(REF/"lightgbm_full_none_facilities.joblib")
        protocol={"date":"2026-12-07","order":["step1_tune","step2_one_field_ablation","step3_catboost"],
            "code_sha256":sha256(Path(__file__)),"reference_sha256":model_hash,"data_sha256":source["data_sha256"],
            "inner_fold":"2016-before2020Q4 training with end<2020-10-01; validate2020Q4; refit weather and vocabulary",
            "weather":"conservative frozen training station bank; existing2021 formal validation reuses original prepared weather; this difference limits transfer of inner choices",
            "step1":"9 configs leaves31/63/127 x min_child100/300/1000; max600 rounds, logloss early-stop40. Original200-round control also eligible. Select inner Macro-F1, then logloss, then fewer rounds.",
            "step1_stability":"Full selected config also rerun with seed+1; main selection stays frozen by inner fold",
            "step2":"3 additional full models; independently remove county/city/zipcode from selected40-feature LightGBM, same parameters and seed. No tune per ablation.",
            "step3":"CatBoost1.2.8 depth6/8 max400 rounds, MultiClass earlystop40; choose innerMacro-F1 thenlogloss, refit fulltrain; same original40 fields and low-frequency pooling, categorical strings no onehot; max_ctr_complexity1 CPU6",
            "full_cohort":"1907547 train;669802 validation. Full validation not used to select parameter search winner. No test predictions.",
            "limitations":"Exploratory single inner period, 31 class1 cases; source/time composition drift; algorithm-specific limited budgets not exhaustive optimization; all candidates retained, no automatic baseline replacement"}
        dump("protocol.json",protocol)
        prepare_inner()
        chosen=tune_lgb(reference["model"].get_params())
        full_lgb("step1_tuned_full",chosen,reference["inputs"])
        full_lgb("step1_tuned_seed2",{**chosen,"random_state":SEED+1},reference["inputs"])
        print("STEP1 complete; beginning STEP2",flush=True)
        for field in ["county","city","zipcode"]:
            full_lgb("step2_drop_"+field,chosen,reference["inputs"],[field])
        print("STEP2 complete; beginning STEP3",flush=True)
        catboost_challenge(reference["inputs"])
        assert sha256(REF/"lightgbm_full_none_facilities.joblib")==model_hash
        dump("verification.json",{"reference_model_unchanged":True,"same_full_cohort":True,
            "raw_reloaded_pipeline_checked_each_model":True,"removed_column_invariance_checked":True,
            "no_test_predictions":True,"step_order_123_completed":True})
        print("STEPS1/2/3 complete",flush=True)


    def command():
        raise SystemExit('Run: python -u -c "import severity_priority123 as s; s.main()"')

    _register('severity_priority123',locals())

def _load_queue_choice_audit():
    __file__ = SOURCE_FILE
    __doc__ = 'Compare choices on identical FIFO-anchored development pending sets.'
    """Compare choices on identical FIFO-anchored development pending sets."""
    from severity import ROOT, source_path
    import json
    from pathlib import Path
    import joblib
    import numpy as np
    import pandas as pd
    from severity_queue_replay import CACHE, DEV, historical_scores
    from severity_stage234 import ROOT, FACILITIES, sha256
    OUT = ROOT / 'Analysis/severity_queue_choice_audit'
    REPLAY = ROOT / 'Analysis/severity_queue_replay'
    def write(name, value):
        (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
            default=lambda x: x.item() if isinstance(x, np.generic) else str(x)), encoding='utf-8')
    def choices(group):
        """Anchor on FIFO starts. Labels are read only after each choice is fixed."""
        group = group.sort_values(['arrival', 'base_row']).reset_index(drop=True)
        arrival = group.arrival.to_numpy()
        labels = group.grade.to_numpy()
        model = group.model_score.to_numpy()
        history = group.historical_score.to_numpy()
        ids = group.base_row.to_numpy()
        rows = []
        for i in np.flatnonzero(group.completion.notna().to_numpy()):
            start = float(group.completion.iloc[i] - group.service_minutes.iloc[i])
            assert arrival[i] <= start + 1e-8
            start = max(start, float(arrival[i]))
            end = int(np.searchsorted(arrival, start + 1e-8, side='right'))
            assert end > i
            if end - i < 2:
                continue
            model_i = i + int(np.argmax(model[i:end]))
            history_i = i + int(np.argmax(history[i:end]))
            positive = labels[i:end] == 4
            rows.append(dict(start=start, candidate_n=end-i, candidate_grade4_n=int(positive.sum()),
                random_hit=float(positive.mean()), fifo_hit=int(labels[i] == 4),
                model_hit=int(labels[model_i] == 4), historical_hit=int(labels[history_i] == 4),
                fifo_id=int(ids[i]), model_id=int(ids[model_i]), historical_id=int(ids[history_i]),
                pending_ids=ids[i:end].tolist()))
        return rows
    def summary(frame):
        rows = []
        for keys, g in frame.groupby(['fold', 'service_minutes']):
            for subset, sample in [('all_contested', g), ('grade4_available', g[g.candidate_grade4_n > 0])]:
                for policy in ['fifo', 'historical', 'model', 'random']:
                    rows.append(dict(fold=keys[0], service_minutes=keys[1], subset=subset,
                        policy=policy, decisions=len(sample), hits=sample[policy+'_hit'].sum(),
                        hit_rate=sample[policy+'_hit'].mean()))
        return pd.DataFrame(rows)
    def explain_cases(selected, raw, bundles):
        records, contributions = [], []
        for kind, decision in selected:
            ids = decision.pending_ids
            frame = raw.loc[ids].copy()
            bundle = bundles['2021']
            encoder = bundle['full_inputs'].baseline
            prepared = bundle['weather'].transform(frame)
            x = pd.DataFrame(encoder.encode(prepared.assign(**dict.fromkeys(FACILITIES, 0))),
                             columns=bundle['columns'])
            probability = bundle['model'].predict_proba(x)
            terms = np.asarray(bundle['model'].booster_.predict(x, pred_contrib=True)).reshape(len(x), 4, len(x.columns)+1)
            contrast = terms[:, 3, :] - terms[:, 1, :]
            np.testing.assert_allclose(contrast.sum(axis=1), np.log(probability[:, 3]/probability[:, 1]), atol=1e-8)
            for j, (base_row, row) in enumerate(frame.iterrows()):
                np.testing.assert_allclose(probability[j, 3], row.model_score, atol=1e-12, rtol=1e-10)
                records.append(dict(case=kind, base_row=int(base_row), state=row.state, county=row.county,
                    local_start=str(row.start_time), grade=int(row.severity),
                    waiting_minutes=float(decision.start-row.arrival), p2=probability[j, 1], p4=probability[j, 3],
                    fifo_chosen=base_row == decision.fifo_id, model_chosen=base_row == decision.model_id,
                    temperature_c=row.temperature_c, visibility_km=row.visibility_km,
                    weather_condition=str(row.weather_condition)))
                for feature, value in zip([*x.columns, 'base_log_odds'], contrast[j]):
                    contributions.append(dict(case=kind, base_row=int(base_row), feature=feature,
                                              class4_vs2_log_odds_contribution=float(value)))
        pd.DataFrame(records).to_csv(OUT / 'case_candidates.csv', index=False)
        pd.DataFrame(contributions).to_csv(OUT / 'case_contributions.csv', index=False)
        return pd.DataFrame(records), pd.DataFrame(contributions)
    def main():
        OUT.mkdir(parents=True, exist_ok=True)
        if (OUT / 'protocol.json').exists():
            raise FileExistsError('Preserve completed or interrupted audit')
        index = json.loads((CACHE / 'cache_index.json').read_text())
        inputs = [REPLAY / 'protocol.json']
        for fold in ['2020Q4', '2021']:
            inputs += [REPLAY / f'{fold}_completion_records.csv.gz', DEV / f'{fold}_evaluation.npz',
                       DEV / f'{fold}_roles.csv.gz', ROOT / f'Analysis/severity_feature_comparison/{fold}_B_model.joblib']
            inputs += [CACHE / 'raw_cache' / name for name in index[fold[:4]]]
        hashes = {str(p.relative_to(ROOT)): sha256(p) for p in inputs}
        write('protocol.json', dict(code_sha256=sha256(Path(__file__)), input_sha256=hashes,
            anchor='Actual completed FIFO service starts and its pending records; same set for all choices',
            capacities=[5, 15, 30], target='historical grade4', random='Exact uniform expectation, no random simulation',
            ties='earliest arrival then base_row; CSV round-trip tolerance 1e-8 minutes for reconstructed starts', repeated='Records can recur across decision sets; dependent descriptive observations',
            cases='2021 15-minute scenario: smallest pending set, then state/county/timezone/start among model-hit FIFO-miss and inverse',
            limits='Previously inspected development data, partial workload, hypothetical capacity, start_time proxies arrival; no causal or staffing inference'))
        decisions, selected, case_raw, bundles = [], [], None, {}
        for fold in ['2020Q4', '2021']:
            raw = pd.concat(pd.read_pickle(CACHE / 'raw_cache' / name) for name in index[fold[:4]]).set_index('base_row')
            roles = pd.read_csv(DEV / f'{fold}_roles.csv.gz')
            start = pd.Timestamp('2020-12-01' if fold == '2020Q4' else '2021-10-01')
            past = raw.loc[roles.loc[roles.role.isin(['calibration', 'selection']), 'base_row']].copy()
            past = past[past.start_time.ge(start-pd.Timedelta(days=90))]
            assert past.end_time.lt(start).all()
            for col in ['state', 'county', 'timezone']:
                past[col] = past[col].astype('string').str.strip().fillna('')
                raw[col] = raw[col].astype('string').str.strip().fillna('')
            with np.load(DEV / f'{fold}_evaluation.npz') as saved:
                current = raw.loc[saved['base_row']].copy()
                np.testing.assert_array_equal(current.severity, saved['true'])
                current['model_score'] = saved['B_raw'][:, 3]
            current['historical_score'], _ = historical_scores(past, current)
            parts = []
            for part in pd.read_csv(REPLAY / f'{fold}_completion_records.csv.gz', chunksize=150000):
                parts.append(part[part.policy.eq('fifo')])
            replay = pd.concat(parts).merge(current[['model_score', 'historical_score']], left_on='base_row', right_index=True, validate='many_to_one')
            fold_rows = []
            for keys, g in replay.groupby(['service_minutes', 'state', 'county', 'timezone']):
                for decision in choices(g):
                    decision.update(fold=fold, service_minutes=keys[0], state=keys[1], county=keys[2], timezone=keys[3])
                    fold_rows.append(decision)
            decisions.extend(fold_rows)
            if fold == '2021':
                candidate = pd.DataFrame(fold_rows)
                for kind, mask in [('success', candidate.model_hit.eq(1)&candidate.fifo_hit.eq(0)),
                                   ('failure', candidate.model_hit.eq(0)&candidate.fifo_hit.eq(1))]:
                    eligible = candidate[mask & candidate.service_minutes.eq(15)]
                    chosen = eligible.sort_values(['candidate_n', 'state', 'county', 'timezone', 'start']).iloc[0]
                    selected.append((kind, chosen))
                ids = sorted({i for _, d in selected for i in d.pending_ids})
                case_raw = current.loc[ids].join(replay[replay.service_minutes.eq(15)].set_index('base_row')[['arrival']])
                bundles[fold] = joblib.load(ROOT / f'Analysis/severity_feature_comparison/{fold}_B_model.joblib')
            print(fold, len(fold_rows), 'contested starts', flush=True)
        frame = pd.DataFrame(decisions)
        frame.drop(columns='pending_ids').to_csv(OUT / 'decisions.csv.gz', index=False)
        scores = summary(frame)
        scores.to_csv(OUT / 'scores.csv', index=False)
        cases, terms = explain_cases(selected, case_raw, bundles)
        lines = ['同一待核实队列选择审查', '',
            '以先到先核实轨迹中每次完成服务前的开始时刻为锚点，只比较当时已到达且尚未开始服务的相同候选集。',
            '仅计至少两条候选的时刻。三种策略各选一条，随机基线为候选中四级占比的精确期望。',
            '每个时刻等权，同一报告可以多次出现。此结果衡量固定候选集上的选择能力，各策略长期队列会不同。',
            'grade4_available只保留候选中有四级的时刻，用于诊断存在可选目标时的表现。', '', scores.to_string(index=False), '',
            '案例按协议确定，展示模型选中四级而FIFO未选中、以及相反情形。均来自2021年15分钟情景。',
            cases.to_string(index=False), '',
            'case_contributions.csv逐字段分解模型四级相对二级的原始对数比。基准项加所有贡献精确还原log(P4/P2)。',
            '正贡献提高该比值，负贡献降低该比值。它解释模型内部评分，不能推断特征的因果作用。',
            '案例经过结果筛选，只用于解释成功和失败过程，整体效果以全部决策统计为准。',
            '先到先核实、随机排序与模型对30分钟期限的差异可能来自积压时处理新到记录的机会，需结合本次同候选集结果。',
            '本次使用已查看开发数据、天气合格子集和虚拟服务时长。实际首报快照、完整工作量、核实记录和可用人员仍缺失。',
            '复现命令 python severity_queue_choice_audit.py。完成目录保留，代码与输入指纹见protocol.json。']
        (OUT / 'report.txt').write_text('\n'.join(lines), encoding='utf-8')
        assert all(sha256(ROOT / p) == digest for p, digest in hashes.items())
        assert sha256(Path(__file__)) == json.loads((OUT / 'protocol.json').read_text())['code_sha256']
        write('verification.json', dict(inputs_unchanged=True, fixed_candidate_sets=True,
            contribution_additivity=True, cached_probabilities_match=True, final_test_loaded=False))


    def command():
        main()

    _register('severity_queue_choice_audit',locals())

def _load_research_b():
    __file__ = SOURCE_FILE
    __doc__ = 'Source-unknown B model for offline evaluation and local research requests.'
    """Source-unknown B model for offline evaluation and local research requests."""
    from severity import ROOT, source_path
    import json
    import joblib
    import numpy as np
    import pandas as pd
    from severity_runtime import ROOT, WEATHER, validate_record
    from severity_stage234 import FACILITIES, sha256
    RESULTS = ROOT / "Analysis/severity_final_holdout"
    MODEL_VERSION = "severity_B_raw_2021_development"
    class SeverityResearchB:
        model_version = MODEL_VERSION

        def __init__(self):
            lock = json.loads((RESULTS / "freeze.json").read_text(encoding="utf-8"))
            path = ROOT / lock["model"]
            if sha256(path) != lock["model_sha256"]:
                raise ValueError("Frozen B model hash mismatch")
            self.bundle = joblib.load(path)
            self.encoder = self.bundle["full_inputs"].baseline
            self.columns = self.bundle["columns"]
            if self.columns != self.encoder.columns or self.columns != lock["feature_order"]:
                raise ValueError("Frozen B feature order mismatch")
            if self.bundle["model"].classes_.tolist() != [1, 2, 3, 4]:
                raise ValueError("Unexpected class order")

        def prepare(self, raw):
            return self.bundle["weather"].transform(raw)

        def predict_prepared(self, prepared):
            # The shared feature builder expects facility columns, then discards
            # them in the B encoder before any values reach the trained model.
            encoded = self.encoder.encode(prepared.assign(**dict.fromkeys(FACILITIES, 0)))
            p = self.bundle["model"].predict_proba(pd.DataFrame(encoded, columns=self.columns))
            if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(axis=1), 1):
                raise ValueError("Invalid class probabilities")
            return p

        def predict(self, records):
            if not isinstance(records, list) or not 1 <= len(records) <= 100:
                raise ValueError("records must contain 1 to 100 items")
            prepared = self.prepare(pd.DataFrame([validate_record(record, facilities=()) for record in records]))
            probabilities = self.predict_prepared(prepared)
            responses = []
            for (_, row), p in zip(prepared.iterrows(), probabilities):
                responses.append(dict(
                    probabilities={str(i): float(value) for i, value in enumerate(p, 1)},
                    most_likely_grade=str(int(p.argmax()) + 1),
                    filled_weather_fields=[c for c in WEATHER if row[c + "_was_missing"]],
                    unseen_categories=[c for c, levels in self.encoder.levels.items()
                        if (str(row[c]).strip().casefold() if pd.notna(row[c]) else "unknown") not in levels],
                ))
            return dict(model_version=self.model_version, status="research_only", probability_calibrated=False,
                        scope="historical_mixed_report_sources;conditional_on_accident",
                        source_generalization_accepted=False, predictions=responses)

    _register('severity_research_b',locals())

def _load_conflict_probability():
    __file__ = SOURCE_FILE
    __doc__ = 'Conflict A/B/C controls, direct three-class control, probability outputs.'
    """Conflict A/B/C controls, direct three-class control, probability outputs."""
    from severity import ROOT, source_path
    import gc
    import json
    import time
    from pathlib import Path
    import joblib
    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    from sklearn.metrics import classification_report, log_loss, average_precision_score
    from severity_stage234 import SEED, sha256
    from severity_priority123 import predict_lgb
    OUT=ROOT/'Analysis/severity_conflict_probability'
    BASE=ROOT/'Analysis/severity_class1'
    FAC=ROOT/'Analysis/severity_facilities'
    AUDIT=ROOT/'Analysis/severity_source_audit'
    def dump(name,obj):
        (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')
    def evaluate(y,p,labels):
        pred=np.array(labels)[p.argmax(axis=1)]
        cr=classification_report(y,pred,labels=labels,output_dict=True,zero_division=0)
        onehot=(y[:,None]==np.array(labels)).astype(float)
        d={'n':len(y),'macro_f1':cr['macro avg']['f1-score'],'accuracy':float(np.mean(y==pred)),
           'log_loss':log_loss(y,p,labels=labels),'multiclass_brier':float(np.mean(np.sum((p-onehot)**2,axis=1)))}
        for k in labels:
            for m in ['precision','recall','f1-score']: d[f'class{k}_{m}']=cr[str(k)][m]
        if labels==[1,2,3,4]:
            d.update(class1_n=int((y==1).sum()),class1_tp=int(((y==1)&(pred==1)).sum()),class1_fp=int(((y!=1)&(pred==1)).sum()),class1_ap=average_precision_score(y==1,p[:,0]) if (y==1).any() else None)
        return d
    def main():
        OUT.mkdir(parents=True,exist_ok=True)
        reference=FAC/'lightgbm_full_none_facilities.joblib'
        bundle=joblib.load(reference); encoder=bundle['inputs']; params=bundle['model'].get_params()
        assert sha256(reference)=='562241838f5d41babf69c8be1989c43d4460b1a05cf8cb07f2dd5868659ddd92'
        dump('protocol.json',{'date':'2026-12-07','seed':SEED,'code_sha256':sha256(Path(__file__)),'params':params,
          'reference_sha256':sha256(reference),'stages':['conflict_AB_C','three_class','probability_interface'],
          'conflict_definition':'retained survivor ID has any different Severity at exact second+6decimal coordinate key in raw history through2021; not truth error',
          'C_matching':'same source/calendar month/retained severity deletion counts as B; one fixed random seed; may by chance include conflict records',
          'preprocessing':'shared existing train-fitted40-feature encodings/weather; isolates removal in model fitting, not fully refitted cleaning pipelines',
          'validation':'all same669802 records; conflict subsets diagnostic only; previously repeatedly inspected2021 development validation',
          'test':'not scored, predicted or selected on','calibration':'not fitted; outputs uncalibrated estimated probabilities',
          'scope':'fixed200 rounds unweighted; single seed exploratory; original datasets/baseline registry unchanged'})
        trace=pd.read_csv(ROOT/'Analysis/severity_stage234/trace.csv.gz').set_index('task_row')
        train_ids=np.load(BASE/'train_rowids.npy'); val_ids=np.load(BASE/'val_rowids.npy')
        a=trace.loc[train_ids].reset_index(); b=trace.loc[val_ids].reset_index()
        x=np.load(FAC/'train_features.npy',mmap_mode='r'); v=np.load(FAC/'val_features.npy',mmap_mode='r')
        y=np.load(BASE/'train_labels.npy'); z=np.load(BASE/'val_labels.npy')
        assert np.array_equal(a.severity,y) and np.array_equal(b.severity,z)
        dup=pd.read_csv(AUDIT/'discarded_exact_duplicates.csv.gz')
        conflict_ids=set(dup.loc[dup.label_conflict,'survivor_id'].astype(int))
        drop=a.accident_id.str.removeprefix('A-').astype(int).isin(conflict_ids).to_numpy()
        val_conflict=b.accident_id.str.removeprefix('A-').astype(int).isin(conflict_ids).to_numpy()
        # Read only task-row time metadata; no test label inspection.
        parts=[]
        for ch in pd.read_csv(ROOT/'Data_Preparation/08_Severity_Data.csv',usecols=['split','start_time'],chunksize=200000):
            parts.append(ch.loc[ch.split.eq('train'),['start_time']])
        dates=pd.concat(parts).loc[train_ids].start_time.str[:7].to_numpy()
        a['month']=dates; a['conflict_removed']=drop
        rng=np.random.default_rng(SEED); random_drop=np.zeros(len(a),bool); checks=[]
        for key,pos in a.groupby(['source','month','severity']).indices.items():
            k=int(drop[pos].sum()); chosen=rng.choice(pos,size=k,replace=False)
            random_drop[chosen]=True; checks.append({'source':key[0],'month':key[1],'severity':key[2],'stratum_n':len(pos),'B_removed':k,'C_removed':len(chosen)})
        assert drop.sum()==random_drop.sum()
        pd.DataFrame(checks).to_csv(OUT/'matched_deletion_counts.csv',index=False)
        pd.DataFrame({'task_row':train_ids,'conflict_removed_B':drop,'matched_random_removed_C':random_drop}).to_csv(OUT/'training_removal_flags.csv.gz',index=False)
        pd.DataFrame({'task_row':val_ids,'conflict_flag':val_conflict}).to_csv(OUT/'validation_conflict_flags.csv',index=False)
        dump('cohorts.json',{'train_n':len(y),'validation_n':len(z),'B_C_removed':int(drop.sum()),'validation_conflict':int(val_conflict.sum()),'train_class_counts':a.groupby('severity').size().to_dict(),'B_removed_classes':a.loc[drop].groupby('severity').size().to_dict(),'random_removed_conflict_overlap':int((drop&random_drop).sum()),'meaning':'no observed conflict is not verified correct; report updates may postdate cutoff because update timestamps absent'})
        results=[]; probabilities={}
        for name,mask in [('A_full',np.ones(len(y),bool)),('B_remove_conflicts',~drop),('C_matched_random',~random_drop),('D_direct_three',np.ones(len(y),bool))]:
            three=name=='D_direct_three'; target=np.where(y<=2,2,y) if three else y
            labels=[2,3,4] if three else [1,2,3,4]
            print(f'Train {name}: {mask.sum()} rows',flush=True)
            begin=time.perf_counter()
            if name=='A_full': model=bundle['model']; fit=0
            else:
                model=lgb.LGBMClassifier(**params)
                model.fit(pd.DataFrame(x[mask],columns=encoder.columns),target[mask],categorical_feature=encoder.categorical)
                fit=time.perf_counter()-begin
                joblib.dump({'model':model,'inputs':encoder,'labels':labels,'status':'research_uncalibrated','probability_calibrated':False},OUT/f'{name}.joblib',compress=3)
            assert model.classes_.tolist()==labels
            p=predict_lgb(model,v,encoder.columns); probabilities[name]=p
            assert np.isfinite(p).all() and np.allclose(p.sum(axis=1),1)
            np.savez_compressed(OUT/f'{name}_validation.npz',task_row=val_ids,true=z,probabilities=p,classes=labels)
            truth=np.where(z<=2,2,z) if three else z
            for group,select in [('all',np.ones(len(z),bool)),('conflict',val_conflict),('no_observed_conflict',~val_conflict)]:
                if select.any(): results.append({'version':name,'target':'three' if three else 'four','subset':group,'fit_seconds':fit,**evaluate(truth[select],p[select],labels)})
            del model; gc.collect()
        # Same target, same validation rows, probability aggregation BEFORE argmax.
        coarse=[]
        for name,p in probabilities.items():
            q=p if name=='D_direct_three' else np.column_stack([p[:,0]+p[:,1],p[:,2],p[:,3]])
            truth=np.where(z<=2,2,z)
            coarse.append({'version':name if name=='D_direct_three' else name+'_sum12','target':'three',**evaluate(truth,q,[2,3,4])})
            pred=np.array([2,3,4])[q.argmax(axis=1)]
            for original in [1,2,3,4]:
                sel=z==original
                for outlabel in [2,3,4]:
                    coarse_row={'version':name,'original_grade':original,'output_group':'1-2' if outlabel==2 else str(outlabel),'n':int((pred[sel]==outlabel).sum()),'original_n':int(sel.sum())}
                    # appended separately below
                    if 'original_rows' not in locals(): original_rows=[]
                    original_rows.append(coarse_row)
        pd.DataFrame(results).to_csv(OUT/'four_and_subset_results.csv',index=False)
        pd.DataFrame(coarse).to_csv(OUT/'same_target_three_comparison.csv',index=False)
        pd.DataFrame(original_rows).to_csv(OUT/'three_predictions_by_original_grade.csv',index=False)
        # Descriptive calibration diagnostics, not a calibration fit or guarantee.
        calibration=[]
        for name,p in probabilities.items():
            labels=[2,3,4] if p.shape[1]==3 else [1,2,3,4]
            truth=np.where(z<=2,2,z) if p.shape[1]==3 else z
            for j,k in enumerate(labels):
                for binid in range(10):
                    select=(np.minimum((p[:,j]*10).astype(int),9)==binid)
                    if select.any(): calibration.append({'version':name,'grade':k,'bin':binid,'n':int(select.sum()),'mean_probability':float(p[select,j].mean()),'observed_rate':float((truth[select]==k).mean())})
        pd.DataFrame(calibration).to_csv(OUT/'probability_reliability_bins.csv',index=False)
        print('EXPERIMENTS COMPLETE',flush=True)


    def command():
        main()

    _register('severity_conflict_probability',locals())

def _load_diagnostic12():
    __file__ = SOURCE_FILE
    __doc__ = 'Matched grade1/2 diagnostics and frozen-pipeline purged temporal development checks.'
    """Matched grade1/2 diagnostics and frozen-pipeline purged temporal development checks."""
    from severity import ROOT, source_path
    import gc
    import json
    from pathlib import Path
    import time
    import joblib
    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    from sklearn.metrics import average_precision_score, roc_auc_score
    from severity_runtime import FrozenWeather, ROOT
    from severity_stage234 import FACILITIES, frame_base, sha256, SEED
    from severity_class1 import CompactInputs
    from severity_facilities import FacilityInputs
    from severity_priority123 import predict_lgb
    from severity_calibration import score
    OUT=ROOT/'Analysis/severity_diagnostic12'
    def dump(name,obj):
        (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')
    def load():
        trace=pd.read_csv(ROOT/'Analysis/severity_stage234/trace.csv.gz').set_index('task_row')
        index=json.loads((ROOT/'Analysis/severity_rolling/cache_index.json').read_text())
        parts=[pd.read_pickle(ROOT/'Analysis/severity_rolling/raw_cache'/n) for names in index.values() for n in names]
        raw=pd.concat(parts,ignore_index=True).set_index('base_row'); del parts; gc.collect()
        frames=[]
        for split in ['train','val']:
            ids=np.load(ROOT/f'Analysis/severity_class1/{split}_rowids.npy')
            f=raw.loc[trace.loc[ids].base_row].reset_index()
            assert np.array_equal(f.severity,np.load(ROOT/f'Analysis/severity_class1/{split}_labels.npy'))
            flags=np.load(ROOT/f'Analysis/severity_facilities/{split}_features.npy',mmap_mode='r')
            for j,c in enumerate(FACILITIES): f[c]=flags[:,28+j].astype('int8')
            f['old_split']=split; f['task_row']=ids
            frames.append(f)
        del raw; gc.collect()
        f=pd.concat(frames,ignore_index=True)
        assert f.base_row.is_unique and f.start_time.max()<pd.Timestamp('2022-01-01')
        for c in ['source','state','county']: f[c]=f[c].astype('string').str.strip().str.casefold().fillna('__missing__')
        f['calendar_month']=f.start_time.dt.strftime('%Y-%m')
        f['season_month']=f.start_time.dt.month
        return f
    def binary_score(y,p):
        return {'n':len(y),'class1_n':int(y.sum()),'prevalence':float(y.mean()),'ap':float(average_precision_score(y,p)),
                'auc':float(roc_auc_score(y,p)),'mean_p1_given_12':float(p.mean())}
    def matched_diagnostics(f,bundle):
        results=[]; coverage=[]; differences=[]; selected=[]
        rng=np.random.default_rng(SEED)
        for split in ['train','val']:
            sub=f.loc[f.old_split.eq(split)].copy().reset_index(drop=True)
            x=np.load(ROOT/f'Analysis/severity_runtime/{split}_features.npy',mmap_mode='r')
            p=predict_lgb(bundle['model'],x,bundle['inputs'].columns)
            np.savez_compressed(OUT/f'original_{split}_scores.npz',base_row=sub.base_row.to_numpy(),p1=p[:,0],p2=p[:,1])
            sub['p12']=p[:,0]/np.maximum(p[:,0]+p[:,1],1e-15)
            for level,keys in [('county',['source','calendar_month','state','county']),('state',['source','calendar_month','state'])]:
                both=sub.loc[sub.severity.isin([1,2])]
                ix=[]; used1=0; eligible1=int((both.severity==1).sum()); strata=0
                for _,g in both.groupby(keys,observed=True,sort=True):
                    one=g.index[g.severity.eq(1)].to_numpy(); two=g.index[g.severity.eq(2)].to_numpy()
                    if not len(one) or not len(two): continue
                    chosen=rng.choice(two,size=min(5*len(one),len(two)),replace=False)
                    ix.extend(one); ix.extend(chosen); used1+=len(one); strata+=1
                m=sub.loc[ix]; y=m.severity.eq(1).to_numpy()
                coverage.append({'split':split,'match':level,'eligible_class1':eligible1,'matched_class1':used1,'class1_coverage':used1/eligible1,'strata':strata,'matched_class2':int((m.severity==2).sum())})
                results.append({'split':split,'match':level,**binary_score(y,m.p12.to_numpy())})
                selected.append(m[['base_row','severity','source','calendar_month','state','county','p12']].assign(split=split,match=level))
                enc=np.asarray(x)[np.asarray(ix)]
                # Only numeric fields and observed flags; category codes have no meaningful distance.
                for j,name in enumerate(bundle['inputs'].columns):
                    if j in bundle['inputs'].categorical: continue
                    a=enc[y,j]; b=enc[~y,j]; scale=np.sqrt((a.var()+b.var())/2)
                    differences.append({'split':split,'match':level,'feature':name,'mean1':a.mean(),'mean2':b.mean(),'smd':(a.mean()-b.mean())/scale if scale>0 else 0})
            del p,x; gc.collect()
        pd.DataFrame(results).to_csv(OUT/'matched_scores.csv',index=False)
        pd.DataFrame(coverage).to_csv(OUT/'matched_coverage.csv',index=False)
        pd.DataFrame(differences).to_csv(OUT/'matched_feature_differences.csv',index=False)
        pd.concat(selected).to_csv(OUT/'matched_rows.csv.gz',index=False)
        train=f.loc[f.old_split.eq('train') & f.severity.eq(1)]
        val=f.loc[f.old_split.eq('val') & f.severity.isin([1,2])].copy()
        rows=[]
        for name,keys in [('source',['source']),('source_state',['source','state']),('source_county',['source','state','county']),('source_county_season',['source','state','county','season_month'])]:
            support=pd.MultiIndex.from_frame(train[keys].drop_duplicates())
            seen=pd.MultiIndex.from_frame(val[keys]).isin(support)
            for grade in [1,2]:
                mask=val.severity.eq(grade).to_numpy()
                rows.append({'support':name,'grade':grade,'n':int(mask.sum()),'seen':int(seen[mask].sum()),'seen_fraction':float(seen[mask].mean())})
        pd.DataFrame(rows).to_csv(OUT/'historical_class1_coverage.csv',index=False)
        print('Matched diagnostics complete',flush=True)
    def event_groups(f):
        # Conservative candidate linkage, not a claim of event identity. Source deliberately excluded.
        z=pd.DataFrame({'lat':f.start_lat.round(3),'lng':f.start_lng.round(3),'time':f.start_time,'row':np.arange(len(f))})
        z=z.sort_values(['lat','lng','time','row'])
        new=z.lat.ne(z.lat.shift())|z.lng.ne(z.lng.shift())|z.time.diff().gt(pd.Timedelta(hours=24))
        z['group']=new.cumsum().to_numpy()
        return z.sort_values('row').group.to_numpy()
    def fit_encoder(weather,train):
        enc=CompactInputs(); counts={}
        for i in range(0,len(train),40000):
            frame=frame_base(weather.transform(train.iloc[i:i+40000]))
            if i==0:
                enc.columns=frame.columns.tolist()
                counts={c:pd.Series(dtype='int64') for c in frame.select_dtypes(include=['string','object']).columns}
            for c in counts: counts[c]=counts[c].add(frame[c].value_counts(),fill_value=0)
        enc.levels={c:sorted(v.index[v>=20].tolist())+['__other__'] for c,v in counts.items()}
        enc.categorical=[enc.columns.index(c) for c in counts]
        return FacilityInputs(enc)
    def encode(weather,encoder,raw,path):
        x=np.lib.format.open_memmap(path,mode='w+',dtype='float64',shape=(len(raw),40))
        for i in range(0,len(raw),40000): x[i:i+40000]=encoder.encode(weather.transform(raw.iloc[i:i+40000]))
        x.flush(); return x
    def prior(y): return (np.bincount(np.asarray(y,dtype=int),minlength=5)[1:]+.5)/(len(y)+2)
    def block_interval(y,p,reference,dates):
        # Paired calendar-week block resampling for probability losses, descriptive only.
        yi=y-1; one=y[:,None]==np.arange(1,5)
        d=pd.DataFrame({'week':dates.dt.to_period('W').astype(str).to_numpy(),
            'll':-np.log(np.clip(p[np.arange(len(y)),yi],1e-15,1))+np.log(np.clip(reference[np.arange(len(y)),yi],1e-15,1)),
            'br':np.sum((p-one)**2,axis=1)-np.sum((reference-one)**2,axis=1),'n':1}).groupby('week').sum()
        rng=np.random.default_rng(SEED); ix=rng.integers(0,len(d),size=(500,len(d))); denom=d.n.to_numpy()[ix].sum(axis=1)
        return {k:np.quantile(d[k].to_numpy()[ix].sum(axis=1)/denom,[.025,.975]).tolist() for k in ['ll','br']}
    def temporal(f,params):
        groups=event_groups(f); f=f.assign(event_group=groups)
        scores=[]; cohorts=[]; intervals=[]
        for fold,cutoff,end in [('2020Q4','2020-10-01','2021-01-01'),('2021','2021-01-01','2022-01-01')]:
            cut=pd.Timestamp(cutoff); stop=pd.Timestamp(end)
            val=f.loc[f.start_time.ge(cut)&f.start_time.lt(stop)].copy()
            before=f.start_time.lt(cut); ready=before&f.end_time.lt(cut)
            candidates=f.loc[ready]; shared=np.intersect1d(candidates.event_group.unique(),val.event_group.unique())
            train=candidates.loc[~candidates.event_group.isin(shared)].copy()
            assert not set(train.event_group)&set(val.event_group)
            assert train.end_time.max()<cut and train.start_time.max()<val.start_time.min()
            assert not set(train.base_row)&set(val.base_row)
            recent=train.loc[train.start_time.ge(cut-pd.Timedelta(days=90))]
            cohort={'fold':fold,'train_n':len(train),'val_n':len(val),'not_ready_removed':int((before&~ready).sum()),'candidate_linked_train_removed':len(candidates)-len(train),'shared_candidate_groups':len(shared),
                'train_counts':train.severity.value_counts().sort_index().to_dict(),'val_counts':val.severity.value_counts().sort_index().to_dict(),'recent90_n':len(recent),'max_training_end':str(train.end_time.max()),'group_overlap_after_purge':0}
            cohorts.append(cohort); dump('cohorts.json',cohorts)
            print(f'{fold}: train={len(train)}, validation={len(val)}, candidate-group purge={len(candidates)-len(train)}',flush=True)
            weather=FrozenWeather().fit(train); encoder=fit_encoder(weather,train)
            x=encode(weather,encoder,train,OUT/f'{fold}_train.npy'); xv=encode(weather,encoder,val,OUT/f'{fold}_val.npy')
            model=lgb.LGBMClassifier(**params); t=time.perf_counter()
            model.fit(pd.DataFrame(x,columns=encoder.columns,copy=False),train.severity,categorical_feature=encoder.categorical)
            cohort['fit_seconds']=time.perf_counter()-t
            joblib.dump({'model':model,'inputs':encoder,'weather':weather,'status':'development_only'},OUT/f'{fold}_model.joblib',compress=3)
            y=val.severity.to_numpy(dtype=int); p=predict_lgb(model,xv,encoder.columns)
            # Training fit is diagnostic and deliberately labelled in-sample.
            pt=predict_lgb(model,x,encoder.columns)
            train12=train.severity.isin([1,2]).to_numpy(); val12=np.isin(y,[1,2])
            dump(f'{fold}_binary_fit.json',{'in_sample':binary_score(train.severity.to_numpy()[train12]==1,pt[train12,0]/(pt[train12,0]+pt[train12,1])),
                'future':binary_score(y[val12]==1,p[val12,0]/(p[val12,0]+p[val12,1]))})
            del pt
            methods={'model':p,'training_prior':np.tile(prior(train.severity),(len(y),1)), 'recent90_prior':np.tile(prior(recent.severity),(len(y),1))}
            ps=methods['recent90_prior'].copy()
            for s,g in recent.groupby('source',observed=True): ps[val.source.eq(s).to_numpy()]=prior(g.severity)
            methods['recent90_source_prior']=ps
            meta=val[['base_row','task_row','event_group','source','start_time','severity']]
            meta.to_csv(OUT/f'{fold}_evaluation_rows.csv.gz',index=False)
            for method,prob in methods.items():
                assert np.isfinite(prob).all() and np.allclose(prob.sum(axis=1),1)
                for scope,mask in [('all',np.ones(len(y),bool))]+[(s,val.source.eq(s).to_numpy()) for s in sorted(val.source.unique())]+[(m,val.calendar_month.eq(m).to_numpy()) for m in sorted(val.calendar_month.unique())]:
                    scores.append({'fold':fold,'method':method,'scope':scope,**score(y[mask],prob[mask])})
                if method!='model': intervals.append({'fold':fold,'comparison':'model minus '+method,**block_interval(y,p,prob,val.start_time)})
            np.savez_compressed(OUT/f'{fold}_predictions.npz',base_row=val.base_row.to_numpy(),true=y,**methods)
            # Reload verifies self-contained training vocabulary/weather/model bundle.
            re=joblib.load(OUT/f'{fold}_model.joblib'); small=val.iloc[:25]
            check=re['model'].predict_proba(pd.DataFrame(re['inputs'].encode(re['weather'].transform(small)),columns=encoder.columns))
            np.testing.assert_allclose(check,p[:25],rtol=1e-12,atol=1e-12)
            dump('cohorts.json',cohorts); pd.DataFrame(scores).to_csv(OUT/'temporal_scores.csv',index=False); dump('paired_week_intervals.json',intervals)
            del train,val,x,xv,model,methods,p,ps,weather,encoder,re; gc.collect()
            print(f'{fold} finished',flush=True)
        return cohorts
    def main():
        OUT.mkdir(parents=True,exist_ok=True)
        if (OUT/'verification.json').exists(): raise FileExistsError('Completed output exists; preserve experiment')
        bundle=joblib.load(ROOT/'Analysis/severity_runtime/runtime.joblib'); params=bundle['model'].get_params()
        protected=[ROOT/'Analysis/severity_runtime/runtime.joblib',ROOT/'Analysis/severity_priority123/step1_tuned_full.joblib',ROOT/'Analysis/severity_class1/baseline_registry.json']
        hashes={str(p):sha256(p) for p in protected}
        dump('protocol.json',{'date':'2026-12-07','seed':SEED,'code_sha256':sha256(Path(__file__)),'protected_hashes':hashes,'params':params,
          'matching':'Source x exact YYYY-MM x county; fallback state reported separately; all eligible grade1, up to5 grade2 per grade1 per stratum; no replacement within stratum; fixed seed',
          'diagnostic_scores':'existing runtime in-sample vs historical validation; conditional P1/(P1+P2); enriched sample AP not population AP; differences descriptive, no causal claim',
          'strict_time':'train start/end < cutoff; val starts [cutoff,end); same historical task cohort; no legacy cross-boundary return to train; end proxy does not establish actual label publication',
          'event_candidate':'rounded3decimal lat/lng, consecutive gap<=24h connected sessions, source ignored; remove training sessions seen in evaluation; approximate, may overmerge or miss adjacent cells/directions; no identity assertion',
          'pipeline':'each fold refits training-only FrozenWeather and vocabulary(min_count20);40 real features;274rounds fixed; no search/early stop/weighting/calibration/threshold tuning',
          'baselines':'training prior,recent90day prior,recent90day source prior with0.5 smoothing; no evaluation labels fitted; source baseline diagnostic only',
          'uncertainty':'500 paired calendar-week block resamples for logloss/Brier differences; descriptive, not independent confirmation; no significance selection',
          'limits':'both evaluation periods previously inspected,274round config was selected on2020Q4; event linkage heuristic; not untouched validation;2022/2023 test never loaded'})
        f=load(); print(f'Loaded {len(f)} historical task rows',flush=True)
        matched_diagnostics(f,bundle); del bundle; gc.collect()
        cohorts=temporal(f,params)
        for path,digest in hashes.items(): assert sha256(Path(path))==digest
        dump('verification.json',{'protected_hashes_unchanged':True,'code_hash_matches':sha256(Path(__file__))==json.loads((OUT/'protocol.json').read_text())['code_sha256'],
           'no_test_rows_loaded':True,'no_event_candidate_overlap':all(c['group_overlap_after_purge']==0 for c in cohorts),'probabilities_and_reload_parity':True,'independent_confirmation':False})


    def command():
        main()

    _register('severity_diagnostic12',locals())

def _load_source_audit():
    __file__ = SOURCE_FILE
    __doc__ = 'Read-only data audit and fixed-source training controls; no test scoring.'
    """Read-only data audit and fixed-source training controls; no test scoring."""
    from severity import ROOT, source_path
    import gc
    import json
    import time
    from pathlib import Path
    import joblib
    import numpy as np
    import pandas as pd
    import lightgbm as lgb
    from scipy.spatial import cKDTree
    from sklearn.metrics import average_precision_score, classification_report, log_loss
    from prepare_model import WEATHER_COLUMNS, weather_lag
    from severity_stage234 import sha256
    from severity_priority123 import predict_lgb
    OUT = ROOT / 'Analysis/severity_source_audit'
    BASE = ROOT / 'Analysis/severity_class1'
    FAC = ROOT / 'Analysis/severity_facilities'
    PRIOR = ROOT / 'Analysis/severity_priority123'
    def dump(name, obj):
        (OUT/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    def ids(s):
        return s.str.removeprefix('A-').astype('int32').to_numpy()
    def counts(frame, stage):
        return frame.groupby(['month','source','severity'], observed=True, dropna=False).size().rename('n').reset_index().assign(stage=stage)
    def keys(f):
        return pd.util.hash_pandas_object(f[['start_time','start_lat','start_lng']],index=False).to_numpy()
    def audit():
        print('STEP1 clean and weather chain',flush=True)
        tables=[]; metadata=[]; clean_rows=0; passed=0; samples=[]
        bitmap=np.zeros(8_000_000,dtype=bool)
        cols=['accident_id','source','severity','split','start_time','end_time','start_lat','start_lng','state','county','street','description','weather_timestamp',*WEATHER_COLUMNS]
        for ch in pd.read_csv(ROOT/'Data_Preparation/03_Cleaned_Data.csv',usecols=cols,chunksize=200000):
            clean_rows+=len(ch); bitmap[ids(ch.accident_id)]=True
            ch=ch.loc[ch.start_time.str[:4].le('2021')].copy()
            ch['month']=ch.start_time.str[:7]
            tables.append(counts(ch,'clean'))
            lag=weather_lag(ch); win=lag.between(0,30); miss=ch[list(WEATHER_COLUMNS)].isna().sum(axis=1)
            tables.append(counts(ch.loc[win],'weather_0_30'))
            ok=win & miss.le(1) & ch.severity.isin([1,2,3,4])
            tables.append(counts(ch.loc[ok],'task_expected'))
            ch['base_row']=ch.index; ch['weather_retained']=ok
            meta=ch[['accident_id','source','severity','start_time','start_lat','start_lng','base_row','weather_retained']].copy()
            meta['accident_id']=ids(meta.accident_id)
            for c in ['source','start_time']: meta[c]=meta[c].astype('category') if c=='source' else meta[c]
            metadata.append(meta)
            # Deterministic hash-priority sample; labels/source are hidden in reviewer files.
            ch['priority']=pd.util.hash_pandas_object(ch.accident_id,index=False)
            ch['year']=ch.start_time.str[:4]
            samples.append(ch.sort_values('priority').groupby(['year','source','severity'],observed=True).head(8)[['accident_id','source','severity','start_time','end_time','state','county','street','description','year','priority']])
            passed+=int(ok.sum())
        meta=pd.concat(metadata,ignore_index=True); del metadata; gc.collect()
        # Canonical key is exactly second timestamp + six-decimal coordinates, as in clean_data.py.
        meta['start_lat']=meta.start_lat.round(6); meta['start_lng']=meta.start_lng.round(6)
        kh=keys(meta); assert not pd.Index(kh).has_duplicates
        lookup=meta.set_index(kh)
        removed=[]; raw_total=0; raw_hist=0; unknown=0; changed=0; dup_samples=[]
        print('STEP1 raw membership and discarded exact-key label conflicts',flush=True)
        rawcols=['ID','Source','Severity','Start_Time','Start_Lat','Start_Lng']
        for raw in pd.read_csv(ROOT/'US_Accidents_March23.csv',usecols=rawcols,chunksize=250000):
            raw_total+=len(raw)
            raw=raw.rename(columns={'ID':'accident_id','Source':'source','Severity':'severity','Start_Time':'start_time','Start_Lat':'start_lat','Start_Lng':'start_lng'})
            raw['start_time']=pd.to_datetime(raw.start_time.str.replace(r'\.\d+$','',regex=True),format='%Y-%m-%d %H:%M:%S',errors='coerce').dt.strftime('%Y-%m-%d %H:%M:%S')
            raw=raw.loc[raw.start_time.notna() & raw.start_time.str[:4].le('2021')].copy(); raw_hist+=len(raw)
            raw['month']=raw.start_time.str[:7]; tables.append(counts(raw,'raw'))
            ni=ids(raw.accident_id); keep=bitmap[ni]
            for c in ['start_lat','start_lng']: raw[c]=raw[c].round(6)
            bad=(~raw.start_lat.between(17,72)) | (~raw.start_lng.between(-180,-60)); raw.loc[bad,['start_lat','start_lng']]=np.nan
            rr=raw.loc[~keep].copy()
            if len(rr):
                target=lookup.reindex(keys(rr)).reset_index(drop=True)
                rr=rr.reset_index(drop=True)
                match=target.accident_id.notna() & rr.start_time.eq(target.start_time) & rr.start_lat.eq(target.start_lat) & rr.start_lng.eq(target.start_lng)
                unknown+=int((~match).sum())
                rr['reason']=np.where(match,'exact_key_dedup','unexplained_removed')
                tables.append(counts(rr,'removed_raw_to_clean'))
                rr['survivor_id']=target.accident_id; rr['survivor_source']=target.source.astype('string'); rr['survivor_severity']=target.severity
                rr['exact_verified']=match
                removed.append(rr)
            if keep.any():
                # Check retained labels using independent ID-indexed lookup after scan below.
                dup_samples.append(raw.loc[keep,['accident_id','severity']].assign(accident_id=ni[keep]))
        retained=pd.concat(dup_samples).set_index('accident_id').severity
        assert retained.index.is_unique
        changed=int(np.sum(retained.reindex(meta.accident_id).to_numpy()!=meta.severity.to_numpy()))
        assert changed==0 and unknown==0
        discarded=pd.concat(removed,ignore_index=True)
        discarded['label_conflict']=discarded.severity.ne(discarded.survivor_severity)
        discarded['cross_source']=discarded.source.ne(discarded.survivor_source)
        discarded.to_csv(OUT/'discarded_exact_duplicates.csv.gz',index=False)
        discarded.groupby(['source','survivor_source','severity','survivor_severity'],dropna=False).size().rename('n').to_csv(OUT/'exact_duplicate_label_matrix.csv')
        chain=pd.concat(tables).groupby(['month','source','severity','stage'],dropna=False).n.sum().unstack('stage',fill_value=0)
        for stage,den in [('clean','raw'),('weather_0_30','clean'),('task_expected','weather_0_30')]: chain[stage+'_retention']=chain[stage]/chain[den].replace(0,np.nan)
        # Actual task membership is independently represented by the previously row-verified trace.
        trace=pd.read_csv(ROOT/'Analysis/severity_stage234/trace.csv.gz',usecols=['base_row','task_row','split','source','severity','year'])
        hist=trace.loc[trace.year.le(2021)]
        assert set(meta.loc[meta.weather_retained,'base_row'])==set(hist.base_row)
        chain.to_csv(OUT/'chain_by_month_source_severity.csv')
        chain.groupby(['source','severity']).sum(numeric_only=True)[['raw','clean','weather_0_30','task_expected','removed_raw_to_clean']].to_csv(OUT/'chain_by_source_severity.csv')
        sample=pd.concat(samples).sort_values('priority').groupby(['year','source','severity'],observed=True).head(8)
        sample=sample.loc[sample.severity.isin([1,2])].copy().sort_values('priority').reset_index(drop=True)
        sample['card_id']=['C%04d'%i for i in range(len(sample))]
        sample[['card_id','accident_id','source','severity','year','priority']].to_csv(OUT/'review_key.csv',index=False)
        blind=sample[['card_id','start_time','state','county','street','description']].copy()
        for col in ['evidence_sufficient','impact_grade_or_range','blocked_lanes_evidence','confidence','note']: blind[col]=''
        for reviewer in ['A','B']: blind.to_csv(OUT/f'blind_review_{reviewer}.csv',index=False,encoding='utf-8-sig')
        check={'raw_all_rows':raw_total,'clean_all_rows':clean_rows,'history_raw_rows':raw_hist,'history_clean_rows':len(meta),'history_task_expected_rows':passed,'history_trace_rows':len(hist),'retained_label_changes':changed,'unexplained_removed':unknown,'history_discarded_exact_duplicates':len(discarded),'duplicate_conflicts':int(discarded.label_conflict.sum()),'cross_source_duplicate_conflicts':int((discarded.cross_source & discarded.label_conflict).sum()),'blind_cards':len(blind),'source_name_mapping':'unverified; no inferred vendor names','human_review':'pending; no relabeling performed'}
        dump('audit_verification.json',check)
        print(check,flush=True)
        del lookup,kh,retained,dup_samples,discarded; gc.collect()
        print('STEP2 fuzzy cross-source candidates around every historical class1',flush=True)
        t=pd.to_datetime(meta.start_time).astype('int64').to_numpy(dtype=float)
        # pandas3 datetime resolution is not assumed: use explicit seconds.
        t=(pd.to_datetime(meta.start_time)-pd.Timestamp('1970-01-01')).dt.total_seconds().to_numpy()
        good=meta.start_lat.notna() & meta.start_lng.notna(); positions=np.flatnonzero(good)
        space=np.column_stack([meta.start_lat.to_numpy()[good]/.00225,meta.start_lng.to_numpy()[good]/.006,t[good]/600])
        tree=cKDTree(space); records=[]
        src=meta.source.astype(str).to_numpy(); labels=meta.severity.to_numpy(); idv=meta.accident_id.to_numpy()
        queries=np.flatnonzero(labels[positions]==1)
        for q in queries:
            i=positions[q]
            for r in tree.query_ball_point(space[q],1.05,p=np.inf):
                j=positions[r]
                if src[i]==src[j] or (labels[j]==1 and idv[i]>=idv[j]): continue
                lat1,lat2=np.radians(meta.start_lat.iloc[[i,j]].to_numpy()); dl=np.radians(meta.start_lng.iloc[j]-meta.start_lng.iloc[i])
                d=6371000*2*np.arcsin(np.sqrt(np.sin((lat2-lat1)/2)**2+np.cos(lat1)*np.cos(lat2)*np.sin(dl/2)**2))
                dt=abs(t[i]-t[j])
                if d<=250 and dt<=600: records.append((int(idv[i]),int(idv[j]),src[i],src[j],int(labels[i]),int(labels[j]),float(d),float(dt)))
        pairs=pd.DataFrame(records,columns=['id_a','id_b','source_a','source_b','label_a','label_b','distance_m','time_gap_s'])
        pairs['same_event_human']=''; pairs['note']=''
        pairs.to_csv(OUT/'fuzzy_class1_candidates.csv',index=False)
        dump('fuzzy_summary.json',{'class1_query_count':len(queries),'candidate_pairs':len(pairs),'different_label_candidates':int(pairs.label_a.ne(pairs.label_b).sum()),'warning':'candidate links only; neither conflicts nor duplicates established without road/direction/text review; cleaned data may already have removed matches'})
        # Fetch descriptions for candidate review and a small exact-discard sample from raw.
        wanted=set(pairs.id_a)|set(pairs.id_b)
        parts=[]
        for ch in pd.read_csv(ROOT/'US_Accidents_March23.csv',usecols=['ID','Description','Street','City','State'],chunksize=300000):
            take=np.isin(ids(ch.ID),list(wanted))
            if take.any(): parts.append(ch.loc[take])
        if parts: pd.concat(parts).to_csv(OUT/'fuzzy_candidate_context.csv',index=False,encoding='utf-8-sig')
        del meta,space,tree; gc.collect()
    def metrics(y,p):
        pred=np.arange(1,5)[p.argmax(axis=1)]; cr=classification_report(y,pred,labels=[1,2,3,4],output_dict=True,zero_division=0)
        n1=int((y==1).sum()); order=np.argsort(-p[:,0])
        return {'n':len(y),'class1_n':n1,'macro_f1':cr['macro avg']['f1-score'],'log_loss':log_loss(y,p,labels=[1,2,3,4]),'class1_tp':int(((y==1)&(pred==1)).sum()),'class1_fp':int(((y!=1)&(pred==1)).sum()),'class1_ap':average_precision_score(y==1,p[:,0]) if n1 else None,'class1_prevalence':n1/len(y),'top1000_hits':int((y[order[:1000]]==1).sum()),'class3_recall':cr['3']['recall'],'class4_recall':cr['4']['recall']}
    def controls():
        print('STEP3 fixed source controls',flush=True)
        tr=pd.read_csv(ROOT/'Analysis/severity_stage234/trace.csv.gz')
        task=tr.set_index('task_row'); bybase=tr.set_index('base_row')
        params=json.loads((FAC/'protocol.json').read_text())['params']
        summary=[]
        for fold in ['2020Q4','2021']:
            if fold=='2021':
                x=np.load(FAC/'train_features.npy',mmap_mode='r'); v=np.load(FAC/'val_features.npy',mmap_mode='r')
                y=np.load(BASE/'train_labels.npy'); z=np.load(BASE/'val_labels.npy')
                a=task.loc[np.load(BASE/'train_rowids.npy')].reset_index(); b=task.loc[np.load(BASE/'val_rowids.npy')].reset_index()
                encoder=joblib.load(FAC/'lightgbm_full_none_facilities.joblib')['inputs']
            else:
                x=np.load(PRIOR/'inner_train_features.npy',mmap_mode='r'); v=np.load(PRIOR/'inner_val_features.npy',mmap_mode='r')
                y=np.load(PRIOR/'inner_train_labels.npy'); z=np.load(PRIOR/'inner_val_labels.npy')
                a=bybase.loc[np.load(PRIOR/'inner_train_base_rows.npy')].reset_index(); b=bybase.loc[np.load(PRIOR/'inner_val_base_rows.npy')].reset_index()
                encoder=joblib.load(PRIOR/'inner_inputs.joblib')
            assert np.array_equal(a.severity,y) and np.array_equal(b.severity,z)
            for group in ['mixed','Source1','Source2','Source3','without_Source1']:
                mask=np.ones(len(a),bool) if group=='mixed' else a.source.ne('Source1').to_numpy() if group=='without_Source1' else a.source.eq(group).to_numpy()
                print(f'{fold} {group} train={mask.sum()}',flush=True)
                begin=time.perf_counter()
                if fold=='2021' and group=='mixed': model=joblib.load(FAC/'lightgbm_full_none_facilities.joblib')['model']; elapsed=0
                else:
                    model=lgb.LGBMClassifier(**params)
                    model.fit(pd.DataFrame(x[mask],columns=encoder.columns),y[mask],categorical_feature=encoder.categorical)
                    elapsed=time.perf_counter()-begin
                    joblib.dump({'model':model,'inputs':encoder,'protocol':'shared frozen cohort preprocessing; source-specific model fitting only; research'},OUT/f'{fold}_{group}.joblib',compress=3)
                pp=predict_lgb(model,v,encoder.columns); p=np.zeros((len(z),4)); p[:,model.classes_.astype(int)-1]=pp
                np.savez_compressed(OUT/f'{fold}_{group}_validation.npz',base_row=b.base_row.to_numpy(),true=z,probabilities=p)
                for target in ['all','Source1','Source2','Source3']:
                    sel=np.ones(len(b),bool) if target=='all' else b.source.eq(target).to_numpy()
                    if not sel.any(): continue
                    summary.append({'fold':fold,'train_source':group,'validation_source':target,'train_n':int(mask.sum()),'train_class1':int((y[mask]==1).sum()),'fit_seconds':elapsed,**metrics(z[sel],p[sel])})
                pd.DataFrame(summary).to_csv(OUT/'source_control_results.csv',index=False)
                del model,p,pp; gc.collect()
        dump('training_verification.json',{'rows_and_labels_match_trace':True,'test_scoring':False,'configuration':'fixed unweighted original40-field200-round baseline; no tuning','preprocessing':'shared train-fitted vocabulary/weather per fold; NOT fully source-independent pipelines','folds':'2020Q4 strict cutoff existing inner cache;2021 existing retrospective cohort; weather modes differ','models_fitted':9,'baseline_2021_reused':True})
    def main():
        OUT.mkdir(parents=True,exist_ok=True)
        dump('protocol.json',{'date':'2026-12-07','code_sha256':sha256(Path(__file__)),'order':['cleaning_chain','label_consistency_candidates','fixed_source_controls'],'history':'through2021 only for label diagnostics; raw/clean full row totals only','no_label_changes':True,'source_mapping':'unverified','training_parameters':json.loads((FAC/'protocol.json').read_text())['params'],'selection':'no model selection or promotion','human_review_required':'two independent reviewers; no fabricated adjudication'})
        audit(); controls()


    def command():
        main()

    _register('severity_source_audit',locals())

def _load_feature_comparison():
    __file__ = SOURCE_FILE
    __doc__ = 'Fixed-parameter A/B/C/D development comparison; reuse strict temporal caches.\nRun: python -u severity_feature_comparison.py\nCompleted outputs are preserved; interrupted runs resume saved A/B/C predictions.'
    """Fixed-parameter A/B/C/D development comparison; reuse strict temporal caches.
    Run: python -u severity_feature_comparison.py
    Completed outputs are preserved; interrupted runs resume saved A/B/C predictions.
    """
    from severity import ROOT, source_path
    import gc
    import json
    import time
    from pathlib import Path
    import joblib
    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    from sklearn.metrics import classification_report, confusion_matrix
    from severity_diagnostic12 import load, event_groups, prior, block_interval
    from severity_calibration import score
    from severity_priority123 import predict_lgb
    from severity_stage234 import ROOT, FACILITIES, sha256
    OUT = ROOT / 'Analysis/severity_feature_comparison'
    REF = ROOT / 'Analysis/severity_diagnostic12'
    def dump(name, value):
        (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
            default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item() if isinstance(x, np.generic) else str(x)), encoding='utf-8')
    def inventory():
        rows = [
            ('severity_class1', '旧回顾性划分；上游天气', '复用历史算法/权重结论；不混入严格时序排名', '原28列；200轮；含线性/权重对照'),
            ('severity_facilities', '旧划分1907547/669802', '保留B→D历史证据；本轮需补同严格划分B', '同旧样本、200轮；天气上游依赖'),
            ('severity_geo_ablation', '旧划分；保留部分地理', '地理诊断；不是A/B/C/D对照', '仅去县/城市/邮编；未重拟合天气'),
            ('severity_priority123', '旧划分和内部开发', '参数来源与稀有类探索；不直接作公平特征比较', '配置与候选/权重不同'),
            ('severity_rolling', '滚动开发窗口', '跨期诊断；不直接合并指标', '逐窗模型和样本范围不同'),
            ('severity_runtime', '旧划分；冻结训练天气', '复用输入契约、批次一致处理和服务工程', '完整2021；非严格跨边界划分'),
            ('severity_diagnostic12', '严格2020Q4/2021；训练起止均早于截止且疑似组隔离', '直接复用D和三种比例基线；A/B/C缺失', '274轮；冻结训练天气/词表；同40列缓存'),
            ('severity_calibration', '较早修正→较晚评估；旧队列', '概率修正诊断；不混入全2021特征比较', '评价窗口与预处理不同'),
            ('severity_source_probability', '严格模型；2020Dec/2021H2', '单列来源已知研究对照', '需要Source；修正后预测；非同等输入'),
            ('severity_protected_decision', '2020Dec/2021H2；显式决策', '单列来源/决策研究对照', '含门控和保护；拟合与门控选择未独立'),
            ('severity_source_audit', '来源/覆盖审计', '复用解释证据', '不是统一特征实验'),
            ('severity_conflict_probability', '标签冲突与概率诊断', '复用解释证据', '不是统一特征实验'),
        ]
        records = []
        for name, cohort, reuse, limitation in rows:
            folder = ROOT / 'Analysis' / name
            records.append(dict(experiment=name, cohort=cohort, reuse_decision=reuse, limitation=limitation,
                protocol=str((folder/'protocol.json').relative_to(ROOT)), protocol_exists=(folder/'protocol.json').exists(),
                evidence_sha256=sha256(folder/'protocol.json') if (folder/'protocol.json').exists() else None))
        pd.DataFrame(records).to_csv(OUT/'experiment_inventory.csv', index=False, encoding='utf-8-sig')
    def details(y, p):
        result = score(y, p)
        cr = classification_report(y, p.argmax(1)+1, labels=[1,2,3,4], output_dict=True, zero_division=0)
        for k in range(1,5):
            result[f'class{k}_precision'] = cr[str(k)]['precision']
            result[f'class{k}_f1'] = cr[str(k)]['f1-score']
            result[f'class{k}_fn'] = result[f'class{k}_n']-result[f'class{k}_tp']
        return result
    def main():
        OUT.mkdir(parents=True, exist_ok=True)
        if (OUT/'verification.json').exists():
            raise FileExistsError('Completed comparison exists; preserve outputs')
        inventory()
        ref_protocol = json.loads((REF/'protocol.json').read_text())
        ref_cohorts = json.loads((REF/'cohorts.json').read_text())
        bundle = joblib.load(REF/'2021_model.joblib')
        cols = bundle['inputs'].columns
        a = [c for c in cols if c in ['start_lat','start_lng','hour_sin','hour_cos','weekday_sin','weekday_cos','month_sin','month_cos','county','city','zipcode','state','sunrise_sunset']]
        groups = {'A':a, 'B':[c for c in cols if c not in FACILITIES], 'C':[c for c in cols if c in a+FACILITIES], 'D':cols}
        assert [len(groups[k]) for k in groups] == [13,28,25,40]
        assert not {'source','severity','duration_min','end_time'} & set(cols)
        del bundle
        protected = [REF/'protocol.json', REF/'cohorts.json', ROOT/'Analysis/severity_runtime/runtime.joblib',
                     ROOT/'Analysis/severity_class1/baseline_registry.json']
        for fold in ['2020Q4','2021']:
            protected.extend(REF/f'{fold}_{suffix}' for suffix in ['model.joblib','train.npy','val.npy','predictions.npz','evaluation_rows.csv.gz'])
        hashes = {str(p.relative_to(ROOT)):sha256(p) for p in protected}
        protocol = dict(date='2026-12-08', experiment='source_unknown_fixed_feature_comparison_v1',
            code_sha256=sha256(Path(__file__)), protected_hashes=hashes, params=ref_protocol['params'], groups=groups,
            strict_time=ref_protocol['strict_time'], event_candidate=ref_protocol['event_candidate'],
            reuse='D plus training/recent90/source90 priors from severity_diagnostic12; verify row IDs, labels, encoding, priors, model parity; A/B/C train same cached columns',
            controls='same rows/labels/parameters/seed/train-only vocabulary and weather; no calibration/weights/search/early-stop; subset categorical indices remapped',
            schedule=['train<2020-10-01, evaluate2020Q4','train<2021-01-01, evaluate2021'],
            baselines='training-majority one-hot (logloss clips zeros); training prior/recent90 prior with0.5 smoothing; source90 diagnostic only',
            feature_scope='Day/Night is time/location; weather flags belong to B/D; A/C use same weather-eligible cohort; no Source predictor',
            interpretation='fixed learning procedure increment, not causal; .9 feature sampling changes with feature set; one seed; development only;274 rounds previously selected on2020Q4',
            test='2022/2023 not loaded or predicted; final selection/confirmation is later work')
        if (OUT/'protocol.json').exists():
            assert json.loads((OUT/'protocol.json').read_text()) == protocol, 'Resume protocol mismatch'
        else:
            dump('protocol.json', protocol)
        print('Protocol written before training; reconstructing historical cohorts', flush=True)
        f = load()
        f['event_group'] = event_groups(f)
        allscores, intervals, timings, checks = [], [], [], []
        for fold, cutoff, end in [('2020Q4','2020-10-01','2021-01-01'),('2021','2021-01-01','2022-01-01')]:
            cut, stop = pd.Timestamp(cutoff), pd.Timestamp(end)
            val = f.loc[f.start_time.ge(cut)&f.start_time.lt(stop)].copy()
            candidates = f.loc[f.start_time.lt(cut)&f.end_time.lt(cut)]
            train = candidates.loc[~candidates.event_group.isin(val.event_group.unique())]
            cohort = next(c for c in ref_cohorts if c['fold']==fold)
            assert len(train)==cohort['train_n'] and len(val)==cohort['val_n']
            assert not set(train.event_group)&set(val.event_group)
            assert train.end_time.max()<cut
            saved = np.load(REF/f'{fold}_predictions.npz')
            meta = pd.read_csv(REF/f'{fold}_evaluation_rows.csv.gz')
            for name in ['base_row','task_row','event_group','severity']:
                np.testing.assert_array_equal(meta[name], val[name])
            y, yt = val.severity.to_numpy(dtype=int), train.severity.to_numpy(dtype=int)
            np.testing.assert_array_equal(saved['base_row'],val.base_row)
            np.testing.assert_array_equal(saved['true'],y)
            x, xv = [np.load(REF/f'{fold}_{s}.npy', mmap_mode='r') for s in ['train','val']]
            old = joblib.load(REF/f'{fold}_model.joblib')
            assert old['model'].get_params()==protocol['params'] and old['inputs'].columns==cols
            for raw, arr in [(train,x),(val,xv)]:
                ix = np.linspace(0,len(raw)-1,50,dtype=int)
                np.testing.assert_array_equal(old['inputs'].encode(old['weather'].transform(raw.iloc[ix])),arr[ix])
            np.testing.assert_allclose(predict_lgb(old['model'],xv[:50],cols),saved['model'][:50],rtol=1e-12,atol=1e-12)
            recent = train.loc[train.start_time.ge(cut-pd.Timedelta(days=90))]
            np.testing.assert_allclose(saved['training_prior'], np.broadcast_to(prior(yt),(len(y),4)))
            np.testing.assert_allclose(saved['recent90_prior'],np.broadcast_to(prior(recent.severity),(len(y),4)))
            sourcep=saved['recent90_prior'].copy()
            for source, g in recent.groupby('source',observed=True):
                sourcep[val.source.eq(source).to_numpy()] = prior(g.severity)
            np.testing.assert_allclose(saved['recent90_source_prior'],sourcep)
            np.save(OUT/f'{fold}_train_base_rows.npy',train.base_row.to_numpy())
            majority=np.zeros((len(y),4)); majority[:,np.bincount(yt,minlength=5)[1:].argmax()]=1
            methods={'D':saved['model'],'training_majority':majority,'training_prior':saved['training_prior'],
                     'recent90_prior':saved['recent90_prior'],'recent90_source_prior':sourcep}
            for method in ['A','B','C']:
                names = groups[method]; ix = [cols.index(c) for c in names]
                target = OUT/f'{fold}_{method}_model.joblib'
                predpath = OUT/f'{fold}_{method}_predictions.npz'
                if predpath.exists():
                    checkpoint=np.load(predpath)
                    np.testing.assert_array_equal(checkpoint['base_row'],val.base_row)
                    np.testing.assert_array_equal(checkpoint['true'],y)
                    p=checkpoint['probabilities']; pack=joblib.load(target)
                    elapsed=pack['fit_seconds']
                else:
                    print(f'Training {fold} {method}: {len(names)} features',flush=True)
                    model=lgb.LGBMClassifier(**protocol['params']); t=time.perf_counter()
                    model.fit(pd.DataFrame(x[:,ix],columns=names),yt,
                        categorical_feature=[names.index(cols[j]) for j in old['inputs'].categorical if cols[j] in names])
                    elapsed=time.perf_counter()-t
                    p=predict_lgb(model,xv[:,ix],names)
                    pack=dict(model=model,full_inputs=old['inputs'],weather=old['weather'],columns=names,
                        fit_seconds=elapsed,status='development_only',protocol_sha256=sha256(OUT/'protocol.json'))
                    joblib.dump(pack,target,compress=3)
                    np.savez_compressed(predpath,base_row=val.base_row.to_numpy(),true=y,probabilities=p)
                re=joblib.load(target)
                assert re['protocol_sha256']==sha256(OUT/'protocol.json')
                raw=val.iloc[:30]
                encoded=re['full_inputs'].encode(re['weather'].transform(raw))[:,ix]
                np.testing.assert_allclose(predict_lgb(re['model'],encoded,names),p[:30],rtol=1e-12,atol=1e-12)
                methods[method]=p
                timings.append(dict(fold=fold,method=method,features=len(names),fit_seconds=elapsed))
                del pack,re; gc.collect()
            for method,p in methods.items():
                assert p.shape==(len(y),4) and np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1)
                scopes=[('all',np.ones(len(y),bool))]
                scopes += [('source:'+s,val.source.eq(s).to_numpy()) for s in sorted(val.source.unique())]
                scopes += [('month:'+s,val.calendar_month.eq(s).to_numpy()) for s in sorted(val.calendar_month.unique())]
                for scope,mask in scopes:
                    allscores.append(dict(fold=fold,method=method,scope=scope,information='source_known_diagnostic' if method=='recent90_source_prior' else 'source_unknown',**details(y[mask],p[mask])))
                pd.DataFrame(confusion_matrix(y,p.argmax(1)+1,labels=[1,2,3,4]),index=[1,2,3,4],columns=[1,2,3,4]).to_csv(OUT/f'{fold}_{method}_confusion.csv')
            for candidate,reference in [('B','A'),('C','A'),('D','B'),('D','C'),('D','A'),('D','recent90_prior'),('A','recent90_prior')]:
                intervals.append(dict(fold=fold,candidate=candidate,reference=reference,**block_interval(y,methods[candidate],methods[reference],val.start_time)))
            checks.append(dict(fold=fold,train_n=len(train),val_n=len(val),row_label_parity=True,encoding_sample_parity=True,prior_parity=True,reload_parity=True,candidate_group_overlap=0))
            pd.DataFrame(allscores).to_csv(OUT/'scores.csv',index=False)
            dump('paired_week_intervals.json',intervals); dump('cohort_verification.json',checks)
            print(f'{fold} completed',flush=True)
            del train,val,candidates,old,x,xv,methods,saved; gc.collect()
        scores=pd.DataFrame(allscores)
        scores.loc[scores.scope.eq('all')].to_csv(OUT/'overall_scores.csv',index=False)
        pd.DataFrame(timings).to_csv(OUT/'fit_times.csv',index=False)
        deltas=[]
        for fold in ['2020Q4','2021']:
            s=scores.loc[scores.fold.eq(fold)&scores.scope.eq('all')].set_index('method')
            for candidate,reference in [('B','A'),('C','A'),('D','B'),('D','C'),('D','A'),('D','recent90_prior')]:
                deltas.append(dict(fold=fold,candidate=candidate,reference=reference,**{k:float(s.loc[candidate,k]-s.loc[reference,k]) for k in ['log_loss','brier','macro_f1','accuracy','class1_recall','class3_recall','class4_recall','class1_fp','class4_fp']}))
        pd.DataFrame(deltas).to_csv(OUT/'feature_deltas.csv',index=False)
        assert all(sha256(ROOT/p)==h for p,h in hashes.items())
        dump('verification.json',dict(protected_hashes_unchanged=True,code_hash_matches=sha256(Path(__file__))==protocol['code_sha256'],
            probability_and_reload_checks=True,same_cohort_and_cached_encoding=True,source_excluded_from_ABCD=True,
            test_rows_loaded=False,independent_confirmation=False,completed_methods=['A','B','C','D','training_majority','training_prior','recent90_prior','recent90_source_prior']))
        print('Completed fixed feature comparison',flush=True)


    def command():
        main()

    _register('severity_feature_comparison',locals())

def _load_source_probability():
    __file__ = SOURCE_FILE
    __doc__ = 'Frozen temporal models: source-conditioned probability corrections, development only.'
    """Frozen temporal models: source-conditioned probability corrections, development only."""
    from severity import ROOT, source_path
    import json
    from pathlib import Path
    import joblib
    import numpy as np
    import pandas as pd
    from scipy.special import softmax
    from severity_runtime import ROOT
    from severity_calibration import ProbabilityCalibrator,score
    from severity_diagnostic12 import block_interval,prior
    from severity_stage234 import sha256
    OUT=ROOT/'Analysis/severity_source_probability'; REF=ROOT/'Analysis/severity_diagnostic12'
    OUT=ROOT/'Analysis/severity_source_probability'; REF=ROOT/'Analysis/severity_diagnostic12'
    def dump(name,obj):
        (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')
    class SourceProbability:
        """3-offset calibration, source offsets shrunk toward global; unknown -> global."""
        def fit(self,p,y,sources):
            self.global_=ProbabilityCalibrator('class_bias',penalty=.01).fit(p,y)
            self.sources_={}; self.counts_={}; self.prior_=prior(y); self.priors_={}
            for source in sorted(set(sources)):
                mask=sources==source; n=int(mask.sum()); self.counts_[source]=n
                # Prespecified pseudo-count prevents tiny source estimates from dominating.
                self.priors_[source]=(np.bincount(y[mask],minlength=5)[1:]+5000*self.prior_)/(n+5000)
                if n>=200:
                    fit=ProbabilityCalibrator('class_bias',penalty=.01).fit(p[mask],y[mask])
                    weight=n/(n+5000)
                    self.sources_[source]=weight*fit.theta_+(1-weight)*self.global_.theta_
            return self
        def transform(self,p,sources):
            offset=np.tile(self.global_.theta_,(len(p),1))
            for s,t in self.sources_.items(): offset[np.asarray(sources)==s]=t
            return softmax(np.log(np.clip(p,1e-15,1))+np.column_stack([offset,-offset.sum(axis=1)]),axis=1)
        def baseline(self,sources):
            q=np.tile(self.prior_,(len(sources),1))
            for s,t in self.priors_.items(): q[np.asarray(sources)==s]=t
            return q
    def ends_for_history():
        idx=json.loads((ROOT/'Analysis/severity_rolling/cache_index.json').read_text())
        chunks=[]
        for year in ['2020','2021']:
            for n in idx[year]: chunks.append(pd.read_pickle(ROOT/'Analysis/severity_rolling/raw_cache'/n)[['base_row','end_time']])
        ends=pd.concat(chunks).set_index('base_row').end_time
        assert ends.index.is_unique
        return ends
    def main():
        OUT.mkdir(parents=True,exist_ok=True)
        if (OUT/'verification.json').exists(): raise FileExistsError('Preserve completed experiment')
        protected=[ROOT/'Analysis/severity_runtime/runtime.joblib',ROOT/'Analysis/severity_priority123/step1_tuned_full.joblib',REF/'2020Q4_model.joblib',REF/'2021_model.joblib']
        hashes={str(p):sha256(p) for p in protected}
        dump('protocol.json',{'date':'2026-12-07','code_sha256':sha256(Path(__file__)),'protected':hashes,
            'folds':'strict2020Q4:Oct-Nov calibrate->Dec evaluate; strict2021:Jan-Jun calibrate->Jul-Dec evaluate',
            'time_event':'calibration end<evaluation cutoff; remove calibration candidate groups shared with evaluation; inherit strict model-training purge',
            'methods':['raw','global_bias_l2.01','source_bias_shrunk5000_l2.01','source_calibration_prior_shrunk5000','raw75_prior25','raw50_prior50'],
            'parameters':'no search; each source3free zero-sum offsets; min200rows;source shrink n/(n+5000);unknown source falls back global;prior pseudo-count5000 global',
            'uncertainty':'500 paired calendar-week resamples; differences versus raw; no performance-driven selection',
            'limits':'development periods previously inspected; source identities/production availability unresolved; no final test; no default/API replacement; external adapters and initial-report labels unavailable'})
        ends=ends_for_history(); records=[]; checks=[]; cohorts=[]; intervals=[]; top=[]; params=[]
        for fold,cutoff in [('2020Q4','2020-12-01'),('2021','2021-07-01')]:
            meta=pd.read_csv(REF/f'{fold}_evaluation_rows.csv.gz',parse_dates=['start_time']); z=np.load(REF/f'{fold}_predictions.npz'); p=z['model']; y=z['true']
            assert np.array_equal(z['base_row'],meta.base_row) and np.array_equal(y,meta.severity)
            cut=pd.Timestamp(cutoff); evaluate=meta.start_time.ge(cut).to_numpy()
            before=meta.start_time.lt(cut).to_numpy(); ready=ends.reindex(meta.base_row).lt(cut).to_numpy()
            linked=meta.event_group.isin(meta.loc[evaluate,'event_group']).to_numpy()
            calibrate=before&ready&~linked
            assert not set(meta.loc[calibrate,'event_group'])&set(meta.loc[evaluate,'event_group'])
            assert not set(meta.loc[calibrate,'base_row'])&set(meta.loc[evaluate,'base_row'])
            pc=p[calibrate]; yc=y[calibrate]; sc=meta.source.to_numpy()[calibrate]
            pe=p[evaluate]; ye=y[evaluate]; se=meta.source.to_numpy()[evaluate]; me=meta.loc[evaluate].reset_index(drop=True)
            fit=SourceProbability().fit(pc,yc,sc); joblib.dump(fit,OUT/f'{fold}_correction.joblib',compress=3)
            q=fit.baseline(se)
            methods={'raw':pe,'global_bias':fit.global_.transform(pe),'source_bias':fit.transform(pe,se),'source_prior':q,'mix25':.75*pe+.25*q,'mix50':.5*pe+.5*q}
            cohorts.append({'fold':fold,'calibration_n':int(calibrate.sum()),'evaluation_n':int(evaluate.sum()),'not_ready':int((before&~ready).sum()),'linked_calibration_removed':int((before&ready&linked).sum()),
                'calibration_counts':np.bincount(yc,minlength=5)[1:],'evaluation_counts':np.bincount(ye,minlength=5)[1:],'source_counts':fit.counts_})
            params.append({'fold':fold,'global_theta':fit.global_.theta_,'source_theta':fit.sources_,'prior':fit.prior_,'source_priors':fit.priors_})
            for method,prob in methods.items():
                assert np.isfinite(prob).all() and np.allclose(prob.sum(axis=1),1)
                scopes=[('all',np.ones(len(ye),bool))]+[(s,se==s) for s in sorted(set(se))]+[(m,me.start_time.dt.strftime('%Y-%m').eq(m).to_numpy()) for m in sorted(me.start_time.dt.strftime('%Y-%m').unique())]
                for scope,mask in scopes:
                    result=score(ye[mask],prob[mask]); prev=result['class1_prevalence']; ap=result['class1_ap']
                    records.append({'fold':fold,'method':method,'scope':scope,'class1_ap_lift':ap/prev if prev else None,**result})
                if method!='raw': intervals.append({'fold':fold,'comparison':method+' minus raw',**block_interval(ye,prob,pe,me.start_time)})
                ranking=np.argsort(-prob[:,0],kind='stable')
                for k in [100,1000,5000]: top.append({'fold':fold,'method':method,'k':k,'class1_hits':int((ye[ranking[:k]]==1).sum())})
            np.savez_compressed(OUT/f'{fold}_evaluation.npz',base_row=me.base_row.to_numpy(),true=ye,**methods)
            me.to_csv(OUT/f'{fold}_evaluation_rows.csv.gz',index=False)
            # Fit replay is independent of labels in evaluation; source is an explicit required metadata input.
            re=joblib.load(OUT/f'{fold}_correction.joblib')
            np.testing.assert_allclose(re.transform(pe[:30],se[:30]),methods['source_bias'][:30],atol=1e-14)
            np.testing.assert_allclose(re.transform(pe[:1],se[:1]),re.transform(pe[:30],se[:30])[:1],atol=1e-14)
            np.testing.assert_allclose(re.transform(pe[:3],np.array(['unseen']*3)),re.global_.transform(pe[:3]),atol=1e-14)
            checks.append({'fold':fold,'group_and_row_disjoint':True,'reload_batch_and_unknown_source_fallback':True,'finite_normalized':True})
            print(f'{fold} probability controls finished',flush=True)
        pd.DataFrame(records).to_csv(OUT/'scores.csv',index=False); pd.DataFrame(top).to_csv(OUT/'class1_topk.csv',index=False)
        dump('cohorts.json',cohorts); dump('parameters.json',params); dump('paired_week_intervals.json',intervals)
        for path,h in hashes.items(): assert sha256(Path(path))==h
        dump('verification.json',{'checks':checks,'protected_hashes_unchanged':True,'no_test_loaded':True,'code_hash_matches':sha256(Path(__file__))==json.loads((OUT/'protocol.json').read_text())['code_sha256']})
        print(pd.DataFrame(records).query("scope=='all'")[['fold','method','log_loss','brier','macro_f1','class1_tp','class1_fp','class3_recall','class4_recall']].to_string(index=False))


    def command():
        main()

    _register('severity_source_probability',locals())

def _load_drift_audit():
    __file__ = SOURCE_FILE
    __doc__ = 'Describe frozen-model temporal error and source/state composition shifts.'
    """Describe frozen-model temporal error and source/state composition shifts."""
    from severity import ROOT, source_path
    import json
    from pathlib import Path
    import numpy as np
    import pandas as pd
    from sklearn.metrics import average_precision_score
    from severity_feature_comparison import details
    from severity_stage234 import ROOT, sha256
    OUT = ROOT / 'Analysis/severity_drift_audit'
    FEATURE = ROOT / 'Analysis/severity_feature_comparison'
    DEV = ROOT / 'Analysis/severity_separated_evaluation'
    HOLDOUT = ROOT / 'Analysis/severity_final_holdout'
    CACHE = ROOT / 'Analysis/severity_rolling'
    def write(name, value):
        (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
            default=lambda x: x.item() if isinstance(x, np.generic) else str(x)), encoding='utf-8')
    def attach_losses(frame, y, probabilities):
        frame = frame.copy().reset_index(drop=True)
        frame['grade'] = y
        frame['p4'] = probabilities[:, 3]
        frame['prediction'] = probabilities.argmax(axis=1)+1
        frame['log_loss'] = -np.log(np.clip(probabilities[np.arange(len(y)), y-1], 1e-15, 1))
        frame['brier'] = ((probabilities-(y[:, None] == np.arange(1, 5)))**2).sum(axis=1)
        frame['start_time'] = pd.to_datetime(frame.start_time)
        for col in ['state', 'source']:
            frame[col] = frame[col].astype('string').str.strip().str.upper().fillna('UNKNOWN')
        return frame
    def decompose(reference, target, keys, metric):
        """Exact composition/within-group/new-or-disappearing-group decomposition."""
        old = reference.groupby(keys, observed=True)[metric].agg(['size', 'mean'])
        new = target.groupby(keys, observed=True)[metric].agg(['size', 'mean'])
        old['weight'] = old['size']/len(reference)
        new['weight'] = new['size']/len(target)
        common = old.index.intersection(new.index)
        only_old = old.index.difference(new.index)
        only_new = new.index.difference(old.index)
        composition = ((new.loc[common, 'weight']-old.loc[common, 'weight'])*old.loc[common, 'mean']).sum()
        within = (new.loc[common, 'weight']*(new.loc[common, 'mean']-old.loc[common, 'mean'])).sum()
        unmatched = (new.loc[only_new, 'weight']*new.loc[only_new, 'mean']).sum() - (old.loc[only_old, 'weight']*old.loc[only_old, 'mean']).sum()
        difference = target[metric].mean()-reference[metric].mean()
        np.testing.assert_allclose(composition+within+unmatched, difference, atol=1e-12)
        return dict(grouping='+'.join(keys), metric=metric, reference_error=reference[metric].mean(),
            target_error=target[metric].mean(), difference=difference, composition=composition,
            within_group=within, unmatched_groups=unmatched,
            reference_common_fraction=old.loc[common, 'weight'].sum(),
            target_common_fraction=new.loc[common, 'weight'].sum())
    def metrics(frame):
        positive = frame.grade.eq(4)
        predicted = frame.prediction.eq(4)
        hits = int((positive & predicted).sum())
        return dict(n=len(frame), log_loss=frame.log_loss.mean(), brier=frame.brier.mean(),
            grade4_n=int(positive.sum()), grade4_share=positive.mean(), grade4_tp=hits,
            grade4_recall=hits/positive.sum() if positive.any() else None,
            grade4_precision=hits/predicted.sum() if predicted.any() else None,
            grade4_average_precision=average_precision_score(positive, frame.p4) if positive.any() else None,
            mean_p4=frame.p4.mean())
    def main():
        OUT.mkdir(exist_ok=True)
        if (OUT / 'protocol.json').exists():
            raise FileExistsError('Preserve the recorded diagnostic run')
        index = json.loads((CACHE / 'cache_index.json').read_text())
        paths = [FEATURE / '2021_B_predictions.npz', FEATURE / '2021_train_base_rows.npy',
            DEV / '2021_evaluation.npz', HOLDOUT / 'predictions.npz', HOLDOUT / 'rows.csv.gz',
            HOLDOUT / 'freeze.json', HOLDOUT / 'overall_scores.csv']
        paths += [CACHE / 'raw_cache' / name for names in index.values() for name in names]
        hashes = {str(p.relative_to(ROOT)): sha256(p) for p in paths}
        write('protocol.json', dict(code_sha256=sha256(Path(__file__)), inputs=hashes,
            purpose='Post-evaluation diagnostic of the same frozen B model, no new model selection',
            reference='2021Q4 separated evaluation; targets 2022 and 2023Jan-Mar',
            decomposition='Shared-group old-error composition plus target-weighted within-group error plus new/disappeared group remainder',
            groups=['source', 'state', 'source+state'],
            limits='All evaluation periods previously inspected. Frozen-model age and calendar-time changes are confounded; retraining effects cannot be identified. Incomplete first-report inputs and weather-selected workload. Source is diagnostic only.'))
        columns = ['base_row', 'start_time', 'state', 'source', 'severity']
        history = pd.concat(pd.read_pickle(CACHE / 'raw_cache' / name)[columns]
            for names in index.values() for name in names).set_index('base_row', verify_integrity=True)
        train = history.loc[np.load(FEATURE / '2021_train_base_rows.npy')].copy()
        assert pd.to_datetime(train.start_time).max() < pd.Timestamp('2021-01-01')
        with np.load(FEATURE / '2021_B_predictions.npz') as saved:
            frame = history.loc[saved['base_row']]
            np.testing.assert_array_equal(frame.severity, saved['true'])
            development = attach_losses(frame, saved['true'], saved['probabilities'])
        with np.load(DEV / '2021_evaluation.npz') as saved:
            frame = history.loc[saved['base_row']]
            np.testing.assert_array_equal(frame.severity, saved['true'])
            reference = attach_losses(frame, saved['true'], saved['B_raw'])
        holdout_rows = pd.read_csv(HOLDOUT / 'rows.csv.gz')
        with np.load(HOLDOUT / 'predictions.npz') as saved:
            np.testing.assert_array_equal(holdout_rows.base_row, saved['base_row'])
            holdout = attach_losses(holdout_rows, saved['true'], saved['probabilities'])
            expected = pd.read_csv(HOLDOUT / 'overall_scores.csv')
            for year in [2022, 2023]:
                mask = holdout.start_time.dt.year.eq(year)
                row = expected[expected.period.astype(str).eq(str(year)) & expected.method.eq('B_raw')].iloc[0]
                actual = details(saved['true'][mask], saved['probabilities'][mask])
                np.testing.assert_allclose([actual['log_loss'], actual['brier']], [row.log_loss, row.brier], atol=1e-12)
        monthly = pd.concat([development, holdout], ignore_index=True)
        monthly['month'] = monthly.start_time.dt.strftime('%Y-%m')
        pd.DataFrame([dict(month=month, **metrics(g)) for month, g in monthly.groupby('month')]).to_csv(OUT / 'monthly_scores.csv', index=False)
        periods = {'2021Q4': reference, '2022': holdout[holdout.start_time.dt.year.eq(2022)],
                   '2023JanMar': holdout[holdout.start_time.dt.year.eq(2023)]}
        scores, shifts, distributions = [], [], []
        for period, frame in periods.items():
            scores.append(dict(period=period, scope='all', value='all', **metrics(frame)))
            for col in ['source', 'state']:
                for key, g in frame.groupby(col):
                    scores.append(dict(period=period, scope=col, value=key, **metrics(g)))
            if period != '2021Q4':
                for keys in [['source'], ['state'], ['source', 'state']]:
                    for metric in ['log_loss', 'brier']:
                        shifts.append(dict(period=period, **decompose(reference, frame, keys, metric)))
        for period, frame in {'training': train.rename(columns={'severity': 'grade'}), **periods}.items():
            for col in ['source', 'state', 'grade']:
                values = frame[col].astype('string').str.strip().str.upper().fillna('UNKNOWN')
                for key, count in values.value_counts().items():
                    distributions.append(dict(period=period, field=col, value=key, n=count, share=count/len(frame)))
        scores = pd.DataFrame(scores)
        shifts = pd.DataFrame(shifts)
        scores.to_csv(OUT / 'scores.csv', index=False)
        shifts.to_csv(OUT / 'loss_decomposition.csv', index=False)
        pd.DataFrame(distributions).to_csv(OUT / 'distributions.csv', index=False)
        lines = ['冻结模型的时间与样本构成诊断', '',
            '同一B模型使用2021年前训练数据。参考为2021Q4分段评价，目标为已查看的2022与2023年1—3月保留测试。',
            '月度趋势含2021完整开发候选集，2021Q4分解参考沿用分段评价的精确队列，两个样本范围需按文件区分。',
            '', scores[scores.scope.eq('all')].to_string(index=False), '', '分来源结果',
            scores[scores.scope.eq('source')].to_string(index=False), '', '误差变化分解', shifts.to_string(index=False), '',
            'composition为共同分组的占比变化乘参考期该组误差；within_group为目标期占比乘该组误差变化。',
            'unmatched_groups单列新增或消失分组的误差贡献。三项精确相加等于目标误差减参考误差。',
            '正值表示误差增加，负值表示减少。分组由粗到细的结果相互替代，不能跨行相加。',
            '分解依赖参考期，不是因果归因；同一来源或州内仍可能存在等级构成、字段质量和记录规则变化。',
            'grade4_average_precision衡量按P4排列时的识别，需结合grade4_share解释，不等同于核实队列的实时效用。',
            '模型距训练截止时间越来越久与样本构成同时变化。本次未训练近期模型，无法估计更新模型带来的改善。',
            'distributions.csv保留训练/参考/目标期的等级、来源、州比例；monthly_scores.csv保留逐月概率误差与四级识别。',
            '下一轮若比较近期训练，应先在2021以前构造较早训练与近期训练的同配置、同样本量对照，固定词表和天气统计的拟合边界。',
            '使用后续开发窗口比较，记录各来源和地区结果。2022—2023已查看，重用结果须明确为探索性评价。',
            '代码整理后的报告入口为python -m severity_reports NAME。本诊断复现python severity_drift_audit.py。']
        (OUT / 'report.txt').write_text('\n'.join(lines), encoding='utf-8')
        assert all(sha256(ROOT / path) == digest for path, digest in hashes.items())
        assert sha256(Path(__file__)) == json.loads((OUT / 'protocol.json').read_text())['code_sha256']
        write('verification.json', dict(inputs_unchanged=True, code_hash_matches=True,
            holdout_losses_match=True, decomposition_identity=True, retraining_performed=False))
        print(scores[scores.scope.eq('all')].to_string(index=False))


    def command():
        main()

    _register('severity_drift_audit',locals())

def _load_protected_decision():
    __file__ = SOURCE_FILE
    __doc__ = 'Preserve grade4 probability and test explicit classification/alert decision rules.'
    """Preserve grade4 probability and test explicit classification/alert decision rules."""
    from severity import ROOT, source_path
    import json
    from pathlib import Path
    import joblib
    import numpy as np
    import pandas as pd
    from scipy.optimize import minimize
    from scipy.special import softmax,logsumexp
    from sklearn.metrics import classification_report,confusion_matrix
    from severity_runtime import ROOT
    from severity_source_probability import ends_for_history,SourceProbability
    from severity_diagnostic12 import block_interval
    from severity_calibration import score
    from severity_stage234 import sha256
    OUT=ROOT/'Analysis/severity_protected_decision'; REF=ROOT/'Analysis/severity_diagnostic12'; PREV=ROOT/'Analysis/severity_source_probability'
    OUT=ROOT/'Analysis/severity_protected_decision'; REF=ROOT/'Analysis/severity_diagnostic12'; PREV=ROOT/'Analysis/severity_source_probability'
    OUT=ROOT/'Analysis/severity_protected_decision'; REF=ROOT/'Analysis/severity_diagnostic12'; PREV=ROOT/'Analysis/severity_source_probability'
    def dump(name,obj):
        (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')
    def load_legacy_source(path):
        # Previous script-run artifacts referenced __main__; keep originals and migrate a copy.
        import __main__
        sentinel=object(); previous=getattr(__main__,'SourceProbability',sentinel)
        __main__.SourceProbability=SourceProbability
        try: return joblib.load(path)
        finally:
            if previous is sentinel: del __main__.SourceProbability
            else: __main__.SourceProbability=previous
    class ProtectedThree:
        """Fit only conditional grades1-3. Original grade4 probability remains exact."""
        @staticmethod
        def offsets(p,y):
            mask=y!=4; lp=np.log(np.clip(p[mask,:3],1e-15,1)); yi=y[mask]-1
            def loss(theta):
                t=np.r_[theta,-theta.sum()]; logits=lp+t
                return float(np.mean(logsumexp(logits,axis=1)-logits[np.arange(len(yi)),yi])+.01*np.mean(t*t)/2)
            fit=minimize(loss,np.zeros(2),method='L-BFGS-B',bounds=[(-8,8)]*2,options={'maxiter':200,'ftol':1e-11})
            if not fit.success: raise RuntimeError(fit.message)
            return fit.x
        def fit(self,p,y,sources):
            self.global_=self.offsets(p,y); self.sources_={}
            for s in sorted(set(sources)):
                mask=sources==s; n=int((mask&(y!=4)).sum())
                if n>=200:
                    w=n/(n+5000); self.sources_[s]=w*self.offsets(p[mask],y[mask])+(1-w)*self.global_
            return self
        def transform(self,p,sources):
            t=np.tile(self.global_,(len(p),1))
            for s,v in self.sources_.items(): t[np.asarray(sources)==s]=v
            q=np.empty_like(p); q[:,3]=p[:,3]
            q[:,:3]=softmax(np.log(np.clip(p[:,:3],1e-15,1))+np.column_stack([t,-t.sum(axis=1)]),axis=1)*(1-p[:,3,None])
            return q
    def decisions(y,pred):
        cr=classification_report(y,pred,labels=[1,2,3,4],output_dict=True,zero_division=0)
        result={'n':len(y),'accuracy':float((y==pred).mean()),'macro_f1':cr['macro avg']['f1-score']}
        for grade in [1,2,3,4]:
            result.update({f'class{grade}_{key}':cr[str(grade)][key] for key in ['precision','recall','f1-score','support']})
            result[f'class{grade}_tp']=int(((y==grade)&(pred==grade)).sum())
            result[f'class{grade}_fp']=int(((y!=grade)&(pred==grade)).sum())
        return result
    def threshold_for_budget(p,y,budget):
        negative=np.sort(p[y!=4])[::-1]
        if budget>=len(negative): return 0.
        return float(np.nextafter(negative[int(budget)],np.inf))
    def main():
        OUT.mkdir(parents=True,exist_ok=True)
        if (OUT/'verification.json').exists(): raise FileExistsError('Preserve completed experiment')
        paths=[ROOT/'Analysis/severity_runtime/runtime.joblib',REF/'2020Q4_model.joblib',REF/'2021_model.joblib',PREV/'2020Q4_correction.joblib',PREV/'2021_correction.joblib']
        hashes={str(p):sha256(p) for p in paths}
        dump('protocol.json',{'date':'2026-12-07','code_sha256':sha256(Path(__file__)),'protected':hashes,
           'schedule':'same earlier calibration/later evaluation IDs as source probability experiment;strict time/end/candidate-group purge',
           'probability':'freeze original P4 exactly, fit conditional1/2/3 log offsets only;2free zero-sum offsets;L2=.01;source min200non4,n/(n+5000) shrink to global;no search',
           'decisions':['raw argmax','source_bias argmax reference','protected probability argmax','raw grade4 flags unchanged; otherwise protected conditional argmax1-3','all grade2 baseline'],
           'alert':'separate binary grade4 alert; each score threshold fitted on calibration negatives to <= original calibration argmax grade4 FP count; globally fitted, no evaluation budget tuning',
           'limits':'different decision_grade and most_likely_grade explicit;grade4 classification preservation is by construction not new detection;source known only research;periods repeatedly observed;no final test/default change'})
        ends=ends_for_history(); probabilities=[]; results=[]; alerts=[]; checks=[]; thresholds=[]; intervals=[]; report_classes=[]
        for fold,cutoff in [('2020Q4','2020-12-01'),('2021','2021-07-01')]:
            meta=pd.read_csv(REF/f'{fold}_evaluation_rows.csv.gz',parse_dates=['start_time']); z=np.load(REF/f'{fold}_predictions.npz'); p=z['model']; y=z['true']; sources=meta.source.to_numpy()
            assert np.array_equal(z['base_row'],meta.base_row)
            cut=pd.Timestamp(cutoff); ev=meta.start_time.ge(cut).to_numpy()
            cal=(meta.start_time.lt(cut).to_numpy()&ends.reindex(meta.base_row).lt(cut).to_numpy()&~meta.event_group.isin(meta.loc[ev,'event_group']).to_numpy())
            oldcohort=next(c for c in json.loads((PREV/'cohorts.json').read_text()) if c['fold']==fold)
            assert cal.sum()==oldcohort['calibration_n'] and ev.sum()==oldcohort['evaluation_n']
            assert not set(meta.loc[cal,'event_group'])&set(meta.loc[ev,'event_group'])
            pc=p[cal]; yc=y[cal]; sc=sources[cal]; pe=p[ev]; ye=y[ev]; se=sources[ev]; me=meta.loc[ev].reset_index(drop=True)
            fitted=ProtectedThree().fit(pc,yc,sc); q=fitted.transform(pe,se); qc=fitted.transform(pc,sc)
            old=load_legacy_source(PREV/f'{fold}_correction.joblib'); oldp=old.transform(pe,se); oldc=old.transform(pc,sc)
            joblib.dump(old,OUT/f'{fold}_source_portable.joblib',compress=3)
            assert np.array_equal(q[:,3],pe[:,3]) and np.allclose(q.sum(axis=1),1) and np.isfinite(q).all()
            joblib.dump(fitted,OUT/f'{fold}_protected.joblib',compress=3)
            reload=joblib.load(OUT/f'{fold}_protected.joblib')
            np.testing.assert_allclose(reload.transform(pe[:25],se[:25]),q[:25],atol=1e-14)
            np.testing.assert_allclose(reload.transform(pe[:1],se[:1]),q[:1],atol=1e-14)
            rawpred=pe.argmax(axis=1)+1; protectedpred=q.argmax(axis=1)+1
            guard=np.where(rawpred==4,4,q[:,:3].argmax(axis=1)+1)
            assert np.array_equal(guard==4,rawpred==4)
            rules={'raw_argmax':rawpred,'source_bias_argmax':oldp.argmax(axis=1)+1,'protected_argmax':protectedpred,'protected_decision_keep4':guard,'all_grade2':np.full(len(ye),2)}
            scopes=[('all',np.ones(len(ye),bool))]+[(s,se==s) for s in sorted(set(se))]
            for name,prob in [('raw',pe),('source_bias',oldp),('protected',q)]:
                for scope,mask in scopes: probabilities.append({'fold':fold,'method':name,'scope':scope,**score(ye[mask],prob[mask])})
            for name,pred in rules.items():
                for scope,mask in scopes: results.append({'fold':fold,'rule':name,'scope':scope,**decisions(ye[mask],pred[mask])})
                cr=classification_report(ye,pred,labels=[1,2,3,4],output_dict=True,zero_division=0)
                for grade in [1,2,3,4]: report_classes.append({'fold':fold,'rule':name,'grade':grade,**cr[str(grade)]})
                pd.DataFrame(confusion_matrix(ye,pred,labels=[1,2,3,4]),index=[1,2,3,4],columns=[1,2,3,4]).to_csv(OUT/f'{fold}_{name}_confusion.csv')
            intervals.append({'fold':fold,'comparison':'protected minus raw',**block_interval(ye,q,pe,me.start_time)})
            budget=int(((yc!=4)&(pc.argmax(axis=1)==3)).sum())
            for name,cscore,escore in [('raw_p4',pc[:,3],pe[:,3]),('source_bias_p4',oldc[:,3],oldp[:,3])]:
                threshold=threshold_for_budget(cscore,yc,budget)
                achieved=int(((yc!=4)&(cscore>=threshold)).sum()); assert achieved<=budget
                thresholds.append({'fold':fold,'score':name,'threshold':threshold,'calibration_fp_budget':budget,'calibration_fp':achieved,'calibration_negative_n':int((yc!=4).sum())})
                for scope,mask in scopes:
                    flag=escore[mask]>=threshold; truth=ye[mask]==4
                    tp=int((flag&truth).sum()); fp=int((flag&~truth).sum())
                    alerts.append({'fold':fold,'score':name,'scope':scope,'n':int(mask.sum()),'grade4_n':int(truth.sum()),'tp':tp,'fp':fp,'recall':tp/truth.sum() if truth.sum() else None,'precision':tp/(tp+fp) if tp+fp else 0,'false_positive_rate':fp/(~truth).sum()})
            np.savez_compressed(OUT/f'{fold}_evaluation.npz',base_row=me.base_row.to_numpy(),true=ye,probability=q,most_likely_grade=protectedpred,decision_grade=guard,raw_grade=rawpred)
            checks.append({'fold':fold,'calibration_ids_match_previous':True,'exact_P4_and_decision_preservation':True,'normalized_finite_reload_batch_parity':True})
            print(f'{fold}: probability/decision/alert comparisons completed',flush=True)
        pd.DataFrame(probabilities).to_csv(OUT/'probability_scores.csv',index=False); pd.DataFrame(results).to_csv(OUT/'decision_scores.csv',index=False)
        pd.DataFrame(alerts).to_csv(OUT/'grade4_alerts.csv',index=False); pd.DataFrame(report_classes).to_csv(OUT/'per_class.csv',index=False)
        dump('thresholds.json',thresholds); dump('paired_week_intervals.json',intervals)
        for path,h in hashes.items(): assert sha256(Path(path))==h
        dump('verification.json',{'checks':checks,'protected_hashes_unchanged':True,'no_test_used':True,'code_hash_matches':sha256(Path(__file__))==json.loads((OUT/'protocol.json').read_text())['code_sha256']})
        print(pd.DataFrame(results).query("scope=='all'")[['fold','rule','accuracy','macro_f1','class1_tp','class3_recall','class4_recall','class4_fp']].to_string(index=False))
        print(pd.DataFrame(alerts).query("scope=='all'").to_string(index=False))


    def command():
        main()

    _register('severity_protected_decision',locals())

def _load_separated_evaluation():
    __file__ = SOURCE_FILE
    __doc__ = 'Step 3: freeze, fit calibration, select on a later block, evaluate once later.\n\npython -u severity_separated_evaluation.py\nOnly historical development caches are read. Completed output cannot be overwritten.'
    """Step 3: freeze, fit calibration, select on a later block, evaluate once later.

    python -u severity_separated_evaluation.py
    Only historical development caches are read. Completed output cannot be overwritten.
    """
    from severity import ROOT, source_path
    import json
    from pathlib import Path
    import joblib
    import numpy as np
    import pandas as pd
    from severity_stage234 import ROOT, sha256
    from severity_calibration import ProbabilityCalibrator
    from severity_feature_comparison import details
    from severity_diagnostic12 import prior, block_interval
    from severity_source_probability import ends_for_history
    OUT=ROOT/'Analysis/severity_separated_evaluation'
    REF=ROOT/'Analysis/severity_diagnostic12'
    FEATURE=ROOT/'Analysis/severity_feature_comparison'
    EPS=1e-12
    CANDIDATES=['B_raw','B_temperature','D_raw','D_temperature']
    BASELINES=['training_prior','recent90_training_prior','calibration_prior','recent90_calibration_prior']
    SCHEDULE=[dict(fold='2020Q4',train_before='2020-10-01',selection_start='2020-11-01',evaluation_start='2020-12-01',stop='2021-01-01'),
              dict(fold='2021',train_before='2021-01-01',selection_start='2021-07-01',evaluation_start='2021-10-01',stop='2022-01-01')]
    def dump(name,value):
        (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,
            default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')
    def partition(meta,ends,schedule):
        """Ends affect only earlier fit/selection rows; evaluation membership is start-only."""
        first,sel,ev,stop=[pd.Timestamp(schedule[k]) for k in ['train_before','selection_start','evaluation_start','stop']]
        times=pd.to_datetime(meta.start_time)
        assert times.ge(first).all() and times.lt(stop).all()
        ready=pd.to_datetime(ends)
        evaluation=times.ge(ev).to_numpy()
        selection_window=(times.ge(sel)&times.lt(ev)).to_numpy()
        selection=selection_window&ready.lt(ev).to_numpy()&~meta.event_group.isin(meta.loc[evaluation,'event_group']).to_numpy()
        # Purge calibration against both later nominal windows, including discarded rows.
        future=times.ge(sel).to_numpy()
        calibration_window=times.lt(sel).to_numpy()
        calibration=calibration_window&ready.lt(sel).to_numpy()&~meta.event_group.isin(meta.loc[future,'event_group']).to_numpy()
        masks=dict(calibration=calibration,selection=selection,evaluation=evaluation)
        for i,(name,mask) in enumerate(masks.items()):
            assert mask.any(),name+' empty'
            for other in list(masks)[i+1:]:
                assert not (mask&masks[other]).any()
                assert not set(meta.loc[mask,'event_group'])&set(meta.loc[masks[other],'event_group'])
        return masks
    def loss_pair(y,p):
        assert len(y)>0 and p.shape==(len(y),4)
        assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1)
        # Same clipping semantics as sklearn multinomial log_loss for float64.
        return dict(log_loss=float(-np.log(np.clip(p[np.arange(len(y)),y-1],np.finfo(float).eps,1)).mean()),
                    brier=float(np.mean(np.sum((p-(y[:,None]==np.arange(1,5)))**2,axis=1))))
    def freeze_selection(y,probabilities,baselines,sources):
        """No calibration or evaluation labels are accepted by this selector."""
        assert set(probabilities)==set(CANDIDATES) and set(baselines)==set(BASELINES)
        scores={name:loss_pair(y,p) for name,p in {**probabilities,**baselines}.items()}
        gates={}; eligible=[]; admissible=[]
        for name,p in probabilities.items():
            raw=probabilities[name.split('_')[0]+'_raw']
            group_checks=[]
            for source in sorted(set(sources)):
                m=sources==source
                if m.sum()<200:
                    group_checks.append(dict(source=source,n=int(m.sum()),assessed=False,passed=None))
                    continue
                r,c=loss_pair(y[m],raw[m]),loss_pair(y[m],p[m])
                group_checks.append(dict(source=source,n=int(m.sum()),assessed=True,
                    passed=bool(c['log_loss']<=r['log_loss']+EPS and c['brier']<=r['brier']+EPS)))
            preserve=bool(np.array_equal(p.argmax(1),raw.argmax(1)))
            no_regression=all(scores[name][k]<=loss_pair(y,raw)[k]+EPS for k in ['log_loss','brier'])
            correction_pass=preserve and no_regression and all(g['passed'] for g in group_checks if g['assessed'])
            baseline_pass=all(scores[name][k]<=scores[b][k]+EPS for b in BASELINES for k in ['log_loss','brier'])
            if correction_pass: admissible.append(name)
            if correction_pass and baseline_pass: eligible.append(name)
            gates[name]=dict(correction_pass=correction_pass,preserves_own_raw_argmax=preserve,
                baseline_pass=baseline_pass,source_checks=group_checks)
        def order(name):
            return (scores[name]['log_loss'],scores[name]['brier'],28 if name.startswith('B') else 40,
                    0 if name.endswith('_raw') else 1,name)
        # Exact lexicographic ordering: no hidden practically-equivalent margin.
        ranking=sorted(admissible,key=order)
        winner=sorted(eligible,key=order)[0] if eligible else None
        reference=winner or ranking[0]
        return dict(increment_candidate=winner,research_reference=reference,ranking=ranking,
            gate_results=gates,selection_losses=scores,
            status='baseline_screen_passed_on_selection_only' if winner else 'no_increment_candidate_on_selection;reference_only',
            production_accepted=False)
    def protocol(protected):
        return dict(date='2026-12-08',version='separated_development_v1',scope='source_unknown_report_grade',
            schedule=SCHEDULE,candidates=CANDIDATES,baselines=BASELINES,
            candidate_reason='B best Brier;D best MacroF1 in step2. A/C remain feature diagnostics. Development-informed shortlist, not preregistration before all prior observations.',
            model_training='reuse frozen B/D274-round LightGBM bundles; train-only weather/vocabulary; no retraining after calibration/selection',
            calibration='one global temperature per B/D on calibration only;T in[.1,10],L-BFGS-B max200 ftol1e-11; no hyperparameter search; failure becomes identity with recorded reason',
            split='calibration end<selection_start, purge groups in either later nominal window;selection end<evaluation_start,purge evaluation groups; evaluation uses start only; inherited base-training purge retained',
            availability='end time is only historical label-ready proxy; no actual publication chain; retrospective purge uses future unlabeled time/location metadata, not online event identification',
            correction_gate='selection only; require same argmax as own raw for every row; overall LL/Brier<=own raw and each observed source n>=200 LL/Brier<=own raw; numeric epsilon1e-12 only. Source checks are global offline veto, never Source-conditional inference.',
            sparse_support='source n<200 flagged unassessed; grade positive counts<30 flagged sparse (reporting convention, not power/acceptance threshold). No deployment/rare-class reliability assertion.',
            increment_gate='selection LL and Brier no worse than EACH of four probability baselines; no arbitrary loss/recall business tolerance. Unmet gate gives no_increment_candidate, never promote a convenient score.',
            ranking='eligible: ascending LL,Brier,feature_count,raw_before_temperature,name; no epsilon ranking tie. If none: reference by same order among correction-admissible candidates, labelled reference_only.',
            baselines_information='training/recent90_training priors use base-train labels only;calibration/recent90_calibration priors use only eligible calibration labels;all frozen before selection/evaluation;0.5 per-class smoothing;no source priors in primary comparison',
            evaluation='write per-fold locked selection JSON and hash BEFORE scoring evaluation labels;freeze candidate/calibrator/baselines;evaluate all candidates diagnostically but never reselect by evaluation;report LL/Brier/MacroF1,per-class TP/FN/FP/precision/recall/F1/AP,sources,months,coverage,500 paired calendar-week intervals',
            continuation='only if a preselected increment candidate has LL/Brier nonregression vs every baseline on evaluation in BOTH windows and is supported by descriptive paired intervals may it proceed as an incremental research candidate; otherwise retain reference-only outcome. Even pass is not deployment or independent proof.',
            confirmation='2020Q4/2021 repeatedly inspected; temporal separation fixes within-run fit/selection reuse but cannot unsee prior outcomes; do not load/score2022/2023 in step3. Final test only after step4 locks one recipe and snapshot;score2022 and2023 separately and pooled with same frozen model, no test-label updates/reselection. Failure closes this iteration or requires new confirmation data.',
            changes='no class-bias/source correction, thresholds, oversampling,weights or class merges; no default API replacement',
            code_sha256=sha256(Path(__file__)),protected=protected)
    def main():
        OUT.mkdir(parents=True,exist_ok=True)
        if (OUT/'protocol.json').exists(): raise FileExistsError('Preserve frozen run; never overwrite/revise protocol after results')
        refs=[ROOT/'Analysis/severity_runtime/runtime.joblib',FEATURE/'protocol.json',FEATURE/'verification.json',
              source_path('severity_calibration.py'),source_path('severity_feature_comparison.py'),source_path('severity_diagnostic12.py'),
              source_path('severity_source_probability.py'),ROOT/'Analysis/severity_rolling/cache_index.json']
        for fold in ['2020Q4','2021']:
            refs += [REF/f'{fold}_predictions.npz',REF/f'{fold}_evaluation_rows.csv.gz',REF/f'{fold}_model.joblib',
                     FEATURE/f'{fold}_B_predictions.npz',FEATURE/f'{fold}_B_model.joblib',FEATURE/f'{fold}_train_base_rows.npy']
        frozen={str(p.relative_to(ROOT)):sha256(p) for p in refs}
        dump('protocol.json',protocol(frozen)); protocol_hash=sha256(OUT/'protocol.json')
        print('Protocol frozen before calibration, selection and evaluation',flush=True)
        index=json.loads((ROOT/'Analysis/severity_rolling/cache_index.json').read_text())
        assert all(int(year)<=2021 for year in index)
        ends=ends_for_history(); records=[]; audits=[]; intervals=[]; parameters=[]; outcomes=[]
        for schedule in SCHEDULE:
            fold=schedule['fold']
            meta=pd.read_csv(REF/f'{fold}_evaluation_rows.csv.gz',parse_dates=['start_time'])
            original=np.load(REF/f'{fold}_predictions.npz'); b=np.load(FEATURE/f'{fold}_B_predictions.npz')
            for z in [original,b]:
                np.testing.assert_array_equal(z['base_row'],meta.base_row)
                np.testing.assert_array_equal(z['true'],meta.severity)
            trainids=np.load(FEATURE/f'{fold}_train_base_rows.npy')
            assert not np.isin(meta.base_row,trainids).any()
            rowends=ends.reindex(meta.base_row).reset_index(drop=True)
            assert rowends.notna().all()
            masks=partition(meta,rowends,schedule)
            yc=meta.loc[masks['calibration'],'severity'].to_numpy(dtype=int)
            ys=meta.loc[masks['selection'],'severity'].to_numpy(dtype=int)
            raw={'B':b['probabilities'],'D':original['model']}
            probabilities={}; calibration_states={}
            for feature,p in raw.items():
                name=feature+'_raw'; probabilities[name]=p
                try:
                    fit=ProbabilityCalibrator('temperature').fit(p[masks['calibration']],yc)
                    q=fit.transform(p); reason=None
                except RuntimeError as exc:
                    fit=None; q=p.copy(); reason=str(exc)
                assert np.array_equal(q.argmax(1),p.argmax(1))
                joblib.dump(fit,OUT/f'{fold}_{feature}_temperature.joblib',compress=3)
                re=joblib.load(OUT/f'{fold}_{feature}_temperature.joblib')
                sample=p[masks['selection']][:30]
                check=sample if re is None else re.transform(sample)
                np.testing.assert_allclose(check,q[masks['selection']][:30],rtol=1e-12,atol=1e-12)
                probabilities[feature+'_temperature']=q
                calibration_states[feature]=dict(temperature=float(np.exp(fit.theta_[0])) if fit else 1.,fallback_reason=reason,
                    count=len(yc),calibrator_sha256=sha256(OUT/f'{fold}_{feature}_temperature.joblib'))
            calmeta=meta.loc[masks['calibration']]
            recent=calmeta.start_time.ge(pd.Timestamp(schedule['selection_start'])-pd.Timedelta(days=90)).to_numpy()
            assert recent.any()
            baselines={'training_prior':original['training_prior'], 'recent90_training_prior':original['recent90_prior'],
                'calibration_prior':np.tile(prior(yc),(len(meta),1)),
                'recent90_calibration_prior':np.tile(prior(yc[recent]),(len(meta),1))}
            selection=freeze_selection(ys,{n:p[masks['selection']] for n,p in probabilities.items()},
                {n:p[masks['selection']] for n,p in baselines.items()},meta.loc[masks['selection'],'source'].to_numpy())
            selection.update(fold=fold,protocol_sha256=protocol_hash,calibration_states=calibration_states,
                selection_rows_sha256=__import__('hashlib').sha256(meta.loc[masks['selection'],'base_row'].to_numpy().tobytes()).hexdigest())
            lock=f'{fold}_selection_lock.json';dump(lock,selection); lockhash=sha256(OUT/lock)
            print(f'{fold}: locked {selection["research_reference"]}; increment={selection["increment_candidate"]}',flush=True)
            # Evaluation labels enter scoring only AFTER the selection snapshot is written.
            manifest=meta[['base_row','task_row','event_group','source','start_time']].copy()
            manifest['end_time']=rowends; manifest['role']='excluded'
            for role,mask in masks.items(): manifest.loc[mask,'role']=role
            manifest.to_csv(OUT/f'{fold}_roles.csv.gz',index=False)
            counts={}
            for role,mask in masks.items():
                y=meta.loc[mask,'severity'].to_numpy(dtype=int)
                counts[role]=dict(n=int(mask.sum()),classes=np.bincount(y,minlength=5)[1:].tolist(),
                    sparse_classes=[k for k in range(1,5) if (y==k).sum()<30],
                    source_counts=meta.loc[mask,'source'].value_counts().to_dict(),
                    max_end=str(rowends[mask].max()),min_start=str(meta.loc[mask,'start_time'].min()),max_start=str(meta.loc[mask,'start_time'].max()))
                if role=='calibration': continue
                for name,p in {**probabilities,**baselines}.items():
                    scopes=[('all',np.ones(len(meta),bool))]
                    scopes += [('source:'+s,meta.source.eq(s).to_numpy()) for s in sorted(meta.source.unique())]
                    scopes += [('month:'+m,meta.start_time.dt.strftime('%Y-%m').eq(m).to_numpy()) for m in sorted(meta.start_time.dt.strftime('%Y-%m').unique())]
                    for scope,submask in scopes:
                        use=mask&submask
                        if not use.any(): continue
                        records.append(dict(fold=fold,role=role,method=name,scope=scope,**details(meta.loc[use,'severity'].to_numpy(dtype=int),p[use])))
            ev=masks['evaluation']; ye=meta.loc[ev,'severity'].to_numpy(dtype=int)
            chosen=selection['research_reference']; pe=probabilities[chosen][ev]
            comparisons={n:p[ev] for n,p in baselines.items()}
            comparisons['own_raw']=probabilities[chosen.split('_')[0]+'_raw'][ev]
            fold_intervals=[]
            for name,refp in comparisons.items():
                fold_intervals.append(dict(fold=fold,candidate=chosen,reference=name,**block_interval(ye,pe,refp,meta.loc[ev,'start_time'])))
            intervals.extend(fold_intervals)
            np.savez_compressed(OUT/f'{fold}_evaluation.npz',base_row=meta.loc[ev,'base_row'].to_numpy(),true=ye,
                **{n:p[ev] for n,p in {**probabilities,**baselines}.items()})
            chosenmetrics=loss_pair(ye,pe)
            evaluation_pass=all(chosenmetrics[k]<=loss_pair(ye,baselines[n][ev])[k]+EPS for n in BASELINES for k in ['log_loss','brier'])
            interval_pass=all(r[k][1]<=EPS for r in fold_intervals if r['reference'] in BASELINES for k in ['ll','br'])
            outcome=dict(fold=fold,research_reference=chosen,increment_candidate=selection['increment_candidate'],
                locked_selection_sha256=lockhash,evaluation_baseline_screen_pass=evaluation_pass,
                descriptive_interval_screen_pass=interval_pass,
                eligible_for_increment_confirmation=bool(selection['increment_candidate'] and evaluation_pass and interval_pass),production_accepted=False)
            outcomes.append(outcome);parameters.append(dict(fold=fold,**calibration_states))
            audits.append(dict(fold=fold,counts=counts,excluded=int((manifest.role=='excluded').sum()),
                calibration_window_excluded=int((meta.start_time.lt(schedule['selection_start']).to_numpy()&~masks['calibration']).sum()),
                selection_window_excluded=int(((meta.start_time.ge(schedule['selection_start'])&meta.start_time.lt(schedule['evaluation_start'])).to_numpy()&~masks['selection']).sum()),
                groups_pairwise_disjoint=True,base_training_ids_disjoint=True))
            assert sha256(OUT/lock)==lockhash
            print(f'{fold}: evaluation complete; baseline screen={evaluation_pass}',flush=True)
        pd.DataFrame(records).to_csv(OUT/'scores.csv',index=False)
        pd.DataFrame(records).query("scope=='all'").to_csv(OUT/'overall_scores.csv',index=False)
        dump('cohort_audit.json',audits);dump('calibration_parameters.json',parameters)
        dump('paired_week_intervals.json',intervals);dump('outcomes.json',outcomes)
        assert all(sha256(ROOT/p)==h for p,h in frozen.items())
        assert sha256(Path(__file__))==json.loads((OUT/'protocol.json').read_text())['code_sha256']
        assert sha256(OUT/'protocol.json')==protocol_hash
        dump('verification.json',dict(protected_hashes_unchanged=True,protocol_hash_matches=True,code_hash_matches=True,
            roles_and_candidate_groups_disjoint=True,correction_argmax_preserved=True,reload_parity=True,
            selection_locked_before_evaluation_scoring=True,evaluation_did_not_change_lock=True,
            test_rows_loaded=False,independent_confirmation=False,default_api_replaced=False))
        print('Step3 completed',flush=True)


    def command():
        main()

    _register('severity_separated_evaluation',locals())

def _load_final_holdout():
    __file__ = SOURCE_FILE
    __doc__ = 'Freeze the selected B research reference, then evaluate it on 2022–2023.'
    """Freeze the selected B research reference, then evaluate it on 2022–2023."""
    from severity import ROOT, source_path
    import argparse
    import json
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.metrics import confusion_matrix
    from prepare_model import weather_lag
    from severity_diagnostic12 import block_interval, event_groups
    from severity_feature_comparison import details
    from severity_research_b import RESULTS, ROOT, WEATHER, SeverityResearchB
    from severity_separated_evaluation import BASELINES
    from severity_stage234 import sha256
    DATA = ROOT / "Data_Preparation/03_Cleaned_Data.csv"
    MODEL = ROOT / "Analysis/severity_feature_comparison/2021_B_model.joblib"
    DEV = ROOT / "Analysis/severity_separated_evaluation"
    CACHE = ROOT / "Analysis/severity_rolling"
    MODEL_NAME = "B_raw"
    COLUMNS = ["start_time", "weather_timestamp", "start_lat", "start_lng", "state", "county",
               "city", "zipcode", "sunrise_sunset", "timezone", "airport_code", *WEATHER]
    def write(name, obj, mode="w"):
        with (RESULTS / name).open(mode, encoding="utf-8") as file:
            json.dump(obj, file, ensure_ascii=False, indent=2, allow_nan=False)
    def freeze():
        RESULTS.mkdir(parents=True, exist_ok=True)
        if (RESULTS / "freeze.json").exists():
            raise FileExistsError("Freeze already exists")
        outcome = next(row for row in json.loads((DEV / "outcomes.json").read_text()) if row["fold"] == "2021")
        path = DEV / "2021_selection_lock.json"
        assert outcome["research_reference"] == MODEL_NAME and outcome["increment_candidate"] is None
        assert sha256(path) == outcome["locked_selection_sha256"]
        model = joblib.load(MODEL)
        assert len(model["columns"]) == 28
        with np.load(DEV / "2021_evaluation.npz") as dev:
            baselines = {name: dev[name][0].tolist() for name in BASELINES}
            for name, p in baselines.items():
                assert np.array_equal(dev[name], np.broadcast_to(p, dev[name].shape))
        code = ["severity_final_holdout.py", "severity_research_b.py", "severity_runtime.py", "severity_class1.py",
                "severity_stage234.py", "weather_processing.py", "prepare_model.py", "severity_diagnostic12.py",
                "severity_feature_comparison.py", "severity_calibration.py"]
        write("freeze.json", dict(
            selected="2021 development B_raw, trained on starts and ends before 2021-01-01",
            purpose="Confirm historical performance of a research reference; no development increment candidate passed",
            model=str(MODEL.relative_to(ROOT)), model_sha256=sha256(MODEL), feature_order=model["columns"],
            code_sha256={name: sha256(ROOT / name) for name in code}, selection_lock_sha256=sha256(path),
            data=str(DATA.relative_to(ROOT)), data_sha256=sha256(DATA), classes=[1,2,3,4], correction="none",
            decision="row-wise argmax; first class wins ties", baselines=baselines,
            window="2022-01-01 <= local start_time < 2024-01-01; 2023 has only data available in the original extract",
            eligibility="cleaned data, valid grades, weather from 0 to 30 minutes before local recorded start, <=1 missing of seven weather fields",
            exclusion="exclude eligible holdout rows in a candidate event group with any retained development/history row before 2022; location rounded to 3 decimals with adjacent gaps <=24h; no duration or old split filters",
            outputs="2022, available 2023 and pooled; paired LL/Brier vs all frozen baselines, Macro-F1 and counts; state/source strata; descriptive calendar-week block intervals",
            interpretation="previous descriptive label audit acknowledged; one frozen predictive comparison; no test-label baseline refresh or model reselection; sample size <30 is flagged, not a deployment threshold",
        ), "x")
        print("Frozen model, code, data file and pre-2022 baseline vectors", flush=True)
    def history_locations():
        index = json.loads((CACHE / "cache_index.json").read_text())
        assert all(int(year) <= 2021 for year in index)
        return pd.concat([
            pd.read_pickle(CACHE / "raw_cache" / name)[["start_time", "start_lat", "start_lng"]]
            for names in index.values() for name in names
        ], ignore_index=True)
    def load_test():
        parts = []
        totals = {}
        for chunk in pd.read_csv(DATA, usecols=[*COLUMNS, "source", "severity"], dtype={"zipcode": "string"},
                                 chunksize=200_000):
            raw = chunk[chunk.start_time.str.slice(0,4).isin(["2022","2023"])].copy()
            if raw.empty:
                continue
            for year, count in raw.start_time.str.slice(0,4).value_counts().items():
                totals[year] = totals.get(year, 0) + int(count)
            eligible = (raw.severity.isin([1,2,3,4]) & weather_lag(raw).between(0,30) &
                        raw[WEATHER].isna().sum(axis=1).le(1))
            parts.append(raw.loc[eligible])
        test = pd.concat(parts).rename_axis("base_row").reset_index()
        test["start_time"] = pd.to_datetime(test.start_time, format="mixed")
        test["year"] = test.start_time.dt.year
        prior = history_locations()
        names = ["start_time", "start_lat", "start_lng"]
        groups = event_groups(pd.concat([prior, test[names]], ignore_index=True))
        overlap = np.isin(groups[len(prior):], np.unique(groups[:len(prior)]))
        coverage = []
        for year, group in test.groupby("year"):
            retained = group.loc[~overlap[group.index]]
            coverage.append(dict(year=int(year), clean_rows=totals[str(year)], weather_eligible=len(group),
                                 history_link_removed=len(group)-len(retained), scored=len(retained),
                                 start=str(retained.start_time.min()), end=str(retained.start_time.max())))
        return test.loc[~overlap].reset_index(drop=True), coverage
    def evaluate():
        if (RESULTS / "verification.json").exists():
            raise FileExistsError("Completed held-out evaluation already exists")
        manifest_path = RESULTS / "freeze.json"
        manifest_hash = sha256(manifest_path)
        lock = json.loads(manifest_path.read_text(encoding="utf-8"))
        for name, digest in lock["code_sha256"].items():
            assert sha256(ROOT / name) == digest
        assert sha256(DATA) == lock["data_sha256"]
        runtime = SeverityResearchB()
        test, coverage = load_test()
        print("Eligible holdout rows:", coverage, flush=True)
        probabilities = np.concatenate([
            runtime.predict_prepared(runtime.prepare(test.iloc[i:i+35_000]))
            for i in range(0, len(test), 35_000)
        ])
        y = test.severity.to_numpy(int)
        methods = {MODEL_NAME: probabilities, **{
            name: np.broadcast_to(vector, probabilities.shape) for name, vector in lock["baselines"].items()}}
        rows, intervals = [], []
        for period, mask in [("2022", test.year.eq(2022)), ("2023", test.year.eq(2023)),
                             ("pooled", pd.Series(True, index=test.index))]:
            truth = y[mask]
            for name, p in methods.items():
                candidate = p[mask]
                rows.append(dict(period=period, group="all", value="all", method=name, **details(truth, candidate)))
                confusion = confusion_matrix(truth, candidate.argmax(1)+1, labels=[1,2,3,4])
                assert confusion.sum() == len(truth)
                pd.DataFrame(confusion, index=range(1,5), columns=range(1,5)).to_csv(RESULTS / f"{period}_{name}_confusion.csv")
                if name != MODEL_NAME:
                    intervals.append(dict(period=period, baseline=name, **block_interval(
                        truth, probabilities[mask], candidate, test.loc[mask, "start_time"])))
                for column in ["state","source"]:
                    for value, subset in test.loc[mask].groupby(column, dropna=False):
                        ix = subset.index.to_numpy()
                        rows.append(dict(period=period, group=column, value=value, method=name, **details(y[ix],p[ix])))
        scores = pd.DataFrame(rows)
        scores["class1_support_below_30"] = scores.class1_n < 30
        scores["class4_support_below_30"] = scores.class4_n < 30
        scores.to_csv(RESULTS / "scores.csv", index=False)
        scores.query("group == 'all'").to_csv(RESULTS / "overall_scores.csv", index=False)
        np.savez_compressed(RESULTS / "predictions.npz", base_row=test.base_row.to_numpy(), true=y,
                           probabilities=probabilities)
        test[["base_row","start_time","state","source"]].to_csv(RESULTS / "rows.csv.gz", index=False)
        write("cohort.json", coverage)
        write("paired_week_intervals.json", intervals)
        assert sha256(manifest_path) == manifest_hash and sha256(MODEL) == lock["model_sha256"]
        assert sha256(DATA) == lock["data_sha256"]
        write("verification.json", dict(freeze_sha256=manifest_hash, same_model_each_period=True,
              test_labels_used_for_metrics_only=True, probabilities_valid=True,
              row_ids_unique=bool(test.base_row.is_unique), scored_rows=len(test)), "x")
        print(scores.query("group == 'all'")[["period","method","n","log_loss","brier","macro_f1","accuracy"]].to_string(index=False))


    def command():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('action', choices=['freeze', 'evaluate'])
        {'freeze': freeze, 'evaluate': evaluate}[parser.parse_args().action]()

    _register('severity_final_holdout',locals())

def _load_gated_decision():
    __file__ = SOURCE_FILE
    __doc__ = 'Calibration-only source acceptance gate for protected correction and explicit decision.'
    """Calibration-only source acceptance gate for protected correction and explicit decision."""
    from severity import ROOT, source_path
    import json
    from pathlib import Path
    import joblib
    import numpy as np
    import pandas as pd
    from severity_protected_decision import OUT as BASE,REF,PREV,dump as unused,decisions
    from severity_source_probability import ends_for_history
    from severity_calibration import score
    from severity_stage234 import sha256
    def main():
        out=BASE/'gated'; out.mkdir(exist_ok=True)
        if (out/'verification.json').exists(): raise FileExistsError('Completed experiment exists')
        def dump(name,obj): (out/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')
        codehash=sha256(Path(__file__))
        dump('protocol.json',{'date':'2026-12-07','code_sha256':codehash,'gate':'calibration source n>=200,LL<=raw,Brier<=raw,decision MacroF1>=raw,grade3 recall>=raw when supported;grade4 flags structurally identical',
            'selection':'gate computed ONLY on earlier calibration labels;same fitted protected correction;no parameter search;unknown or failed source uses raw probabilities/decision',
            'limits':'gate proposed after observing earlier source3 degradation;development amendment, not independent confirmation or business acceptance;exact grade4 preservation not improved detection;no final test'})
        ends=ends_for_history(); gates=[]; results=[]; probability=[]; checks=[]
        for fold,cutoff in [('2020Q4','2020-12-01'),('2021','2021-07-01')]:
            meta=pd.read_csv(REF/f'{fold}_evaluation_rows.csv.gz',parse_dates=['start_time']); z=np.load(REF/f'{fold}_predictions.npz'); p=z['model']; y=z['true']; sources=meta.source.to_numpy()
            ev=meta.start_time.ge(cutoff).to_numpy()
            cal=meta.start_time.lt(cutoff).to_numpy()&ends.reindex(meta.base_row).lt(cutoff).to_numpy()&~meta.event_group.isin(meta.loc[ev,'event_group']).to_numpy()
            fit=joblib.load(BASE/f'{fold}_protected.joblib'); pc=p[cal]; yc=y[cal]; sc=sources[cal]; qc=fit.transform(pc,sc)
            rawcal=pc.argmax(axis=1)+1; guardedcal=np.where(rawcal==4,4,qc[:,:3].argmax(axis=1)+1)
            accepted=[]
            for s in sorted(set(sc)):
                m=sc==s; r=decisions(yc[m],rawcal[m]); c=decisions(yc[m],guardedcal[m]); rp=score(yc[m],pc[m]); cp=score(yc[m],qc[m])
                passed=bool(m.sum()>=200 and cp['log_loss']<=rp['log_loss'] and cp['brier']<=rp['brier'] and c['macro_f1']>=r['macro_f1'] and (r['class3_support']==0 or c['class3_recall']>=r['class3_recall']))
                if passed: accepted.append(s)
                gates.append({'fold':fold,'source':s,'n':int(m.sum()),'accepted':passed,'logloss_delta':cp['log_loss']-rp['log_loss'],'brier_delta':cp['brier']-rp['brier'],'macro_delta':c['macro_f1']-r['macro_f1'],'recall3_delta':c['class3_recall']-r['class3_recall']})
            pe=p[ev]; ye=y[ev]; se=sources[ev]; q=pe.copy(); use=np.isin(se,accepted)
            q[use]=fit.transform(pe[use],se[use])
            raw=pe.argmax(axis=1)+1; decision=raw.copy(); decision[use]=np.where(raw[use]==4,4,q[use,:3].argmax(axis=1)+1)
            assert np.array_equal(q[:,3],pe[:,3]) and np.array_equal(decision==4,raw==4)
            assert np.array_equal(q[~use],pe[~use]) and np.array_equal(decision[~use],raw[~use])
            assert np.isfinite(q).all() and np.allclose(q.sum(axis=1),1)
            for scope,mask in [('all',np.ones(len(ye),bool))]+[(s,se==s) for s in sorted(set(se))]:
                results.append({'fold':fold,'rule':'calibration_gate_keep4','scope':scope,**decisions(ye[mask],decision[mask])})
                probability.append({'fold':fold,'method':'calibration_gated','scope':scope,**score(ye[mask],q[mask])})
            joblib.dump({'correction':fit,'accepted_sources':accepted,'fallback':'raw','decision':'keep raw grade4 flags; conditional1-3 argmax for accepted source only','status':'development_only'},out/f'{fold}_gated.joblib',compress=3)
            np.savez_compressed(out/f'{fold}_evaluation.npz',base_row=meta.loc[ev,'base_row'].to_numpy(),probability=q,decision_grade=decision,true=ye)
            checks.append({'fold':fold,'probability_normalized':True,'P4_and_grade4_flags_identical':True,'failed_source_exact_fallback':True,'evaluation_labels_not_used_by_gate':True})
        pd.DataFrame(gates).to_csv(out/'calibration_gates.csv',index=False); pd.DataFrame(results).to_csv(out/'decision_scores.csv',index=False); pd.DataFrame(probability).to_csv(out/'probability_scores.csv',index=False)
        assert sha256(Path(__file__))==codehash
        dump('verification.json',{'checks':checks,'code_hash_matches':True,'test_used':False})
        print(pd.DataFrame(gates).to_string(index=False))
        print(pd.DataFrame(results).query("scope=='all'")[['fold','rule','accuracy','macro_f1','class1_tp','class3_recall','class4_recall','class4_fp']].to_string(index=False))


    def command():
        main()

    _register('severity_gated_decision',locals())

def _load_region_audit():
    __file__ = SOURCE_FILE
    __doc__ = 'Add state-level scores to the completed development evaluation.'
    """Add state-level scores to the completed development evaluation."""
    from severity import ROOT, source_path
    import json
    import numpy as np
    import pandas as pd
    from severity_feature_comparison import details
    from severity_separated_evaluation import BASELINES, OUT, ROOT
    from severity_stage234 import sha256
    def main():
        cache = ROOT / "Analysis/severity_rolling"
        index = json.loads((cache / "cache_index.json").read_text())
        records = []
        original = pd.read_csv(OUT / "overall_scores.csv")
        for outcome in json.loads((OUT / "outcomes.json").read_text()):
            fold = outcome["fold"]
            method = outcome["research_reference"]
            assert sha256(OUT / f"{fold}_selection_lock.json") == outcome["locked_selection_sha256"]
            history = pd.concat(
                pd.read_pickle(cache / "raw_cache" / name)[["base_row", "state", "severity", "start_time"]]
                for name in index[fold[:4]]
            ).set_index("base_row", verify_integrity=True)
            with np.load(OUT / f"{fold}_evaluation.npz") as saved:
                y = saved["true"]
                rows = history.loc[saved["base_row"]]
                np.testing.assert_array_equal(rows.severity, y)
                state = rows.state.astype("string").str.strip().str.upper().fillna("UNKNOWN").to_numpy()
                for candidate in [method, *BASELINES]:
                    scores = saved[candidate]
                    expected = original.query("fold == @fold and role == 'evaluation' and method == @candidate").iloc[0]
                    assert len(y) == expected.n
                    np.testing.assert_allclose(details(y, scores)["log_loss"], expected.log_loss)
                    for key in sorted(set(state)):
                        match = state == key
                        records.append(dict(fold=fold, state=key, method=candidate, **details(y[match], scores[match])))
        result = pd.DataFrame(records)
        result["class1_support_below_30"] = result.class1_n < 30
        result["class4_support_below_30"] = result.class4_n < 30
        result.to_csv(OUT / "state_scores.csv", index=False)
        print(result.query("method == 'B_raw'").groupby("fold").agg(states=("state","size"), rows=("n","sum"),
              grade1_sparse_states=("class1_support_below_30","sum"), grade4_sparse_states=("class4_support_below_30","sum")))


    def command():
        main()

    _register('severity_region_audit',locals())

def _load_retrain():
    __file__ = SOURCE_FILE
    __doc__ = 'Two fixed recent-year B-model fits, future-year comparisons and one report.'
    """Two fixed recent-year B-model fits, future-year comparisons and one report."""
    from severity import ROOT, source_path
    import gc
    import json
    import time
    from pathlib import Path
    import joblib
    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    from sklearn.metrics import average_precision_score
    from prepare_model import weather_lag
    from severity_class1 import CompactInputs
    from severity_diagnostic12 import event_groups, prior, block_interval
    from severity_feature_comparison import details
    from severity_final_holdout import COLUMNS
    from severity_runtime import FrozenWeather, WEATHER
    from severity_stage234 import ROOT, FACILITIES, frame_base, sha256
    OUT = ROOT / 'Analysis/severity_retrain'
    CACHE = ROOT / 'Analysis/severity_rolling'
    HOLDOUT = ROOT / 'Analysis/severity_final_holdout'
    DATA = ROOT / 'Data_Preparation/03_Cleaned_Data.csv'
    def write(name, value):
        (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
            default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item() if isinstance(x, np.generic) else str(x),
            allow_nan=False), encoding='utf-8')
    def load_recent():
        index = json.loads((CACHE / 'cache_index.json').read_text())
        training = pd.concat(pd.read_pickle(CACHE / 'raw_cache' / name) for name in index['2021'])
        parts = []
        columns = list(dict.fromkeys([*COLUMNS, 'source', 'severity', 'end_time']))
        for chunk in pd.read_csv(DATA, usecols=columns, dtype={'zipcode': 'string'}, chunksize=200000):
            raw = chunk[chunk.start_time.str[:4].isin(['2022', '2023'])].copy()
            if raw.empty:
                continue
            keep = raw.severity.isin([1, 2, 3, 4]) & weather_lag(raw).between(0, 30) & raw[WEATHER].isna().sum(axis=1).le(1)
            parts.append(raw.loc[keep].rename_axis('base_row').reset_index())
        recent = pd.concat(parts, ignore_index=True)
        frame = pd.concat([training, recent], ignore_index=True)
        for column in ['start_time', 'end_time']:
            frame[column] = pd.to_datetime(frame[column], format='mixed')
        assert frame.base_row.is_unique
        frame['event_group'] = event_groups(frame)
        for column in ['source', 'state']:
            frame[column] = frame[column].astype('string').str.strip().str.upper().fillna('UNKNOWN')
        return frame
    def fit_inputs(train):
        weather = FrozenWeather().fit(train)
        encoder = CompactInputs()
        counts = {}
        for offset in range(0, len(train), 40000):
            prepared = weather.transform(train.iloc[offset:offset+40000])
            features = frame_base(prepared.assign(**dict.fromkeys(FACILITIES, 0)))
            if offset == 0:
                encoder.columns = features.columns.tolist()
                counts = {c: pd.Series(dtype='int64') for c in features.select_dtypes(include=['string', 'object']).columns}
            for column in counts:
                counts[column] = counts[column].add(features[column].value_counts(), fill_value=0)
        encoder.levels = {column: sorted(values[values >= 20].index.tolist())+['__other__'] for column, values in counts.items()}
        encoder.categorical = [encoder.columns.index(column) for column in counts]
        assert len(encoder.columns) == 28
        assert not set(encoder.columns) & {'source', 'severity', 'end_time', 'duration_min'}
        return weather, encoder
    def encode(raw, weather, encoder):
        values = np.empty((len(raw), len(encoder.columns)), dtype='float64')
        for offset in range(0, len(raw), 40000):
            prepared = weather.transform(raw.iloc[offset:offset+40000])
            values[offset:offset+40000] = encoder.encode(prepared.assign(**dict.fromkeys(FACILITIES, 0)))
        assert np.isfinite(values).all()
        return pd.DataFrame(values, columns=encoder.columns, copy=False)
    def ranking(truth, probabilities, rows):
        positive = truth == 4
        chosen = []
        for _, group in rows.assign(score=probabilities[:, 3], position=np.arange(len(rows))).groupby(rows.start_time.dt.date):
            n = int(np.ceil(len(group)*.1))
            chosen.extend(group.sort_values(['score', 'base_row'], ascending=[False, True]).position.iloc[:n])
        hits = int(positive[chosen].sum())
        recall = hits/positive.sum() if positive.any() else None
        return dict(grade4_ap=float(average_precision_score(positive, probabilities[:, 3])) if positive.any() else None,
            grade4_prevalence=float(positive.mean()), top10_selected=len(chosen), top10_grade4_hits=hits,
            top10_grade4_recall=float(recall) if recall is not None else None,
            top10_grade4_precision=hits/len(chosen),
            top10_grade4_lift=(hits/len(chosen))/positive.mean() if positive.any() else None)
    def report(scores, cohorts):
        overall = scores[scores.scope.eq('all')]
        columns = ['year', 'method', 'n', 'accuracy', 'macro_f1', 'log_loss', 'brier',
                   'class1_recall', 'class4_precision', 'class4_recall', 'grade4_ap', 'top10_grade4_recall', 'top10_grade4_lift']
        lines = ['近期年度数据重训与跨年探索性评价', '',
            '预先固定两次训练：2021年→2022年；2022年→2023年1—3月。沿用原B模型274轮及其余参数、28特征、无类别权重。',
            '训练期重新拟合天气填补及频数至少20的类别词表。开始和结束均在训练截止前，移除与评价共享候选事件组的训练记录。',
            '约0.001度坐标、连续24小时组关联仅为近似去重。训练标签可用性以end_time有限代理，缺真实发布时间。',
            '评价使用原保留测试完全相同的记录；2022—2023旧结果已经查看，本轮是探索性对照。',
            '两次方案同时固定，没有依据2022结果调整第二次参数。2022标签在第二次实验中作为训练标签使用。',
            '训练窗口和样本量同时变化，新旧差异不能单独解释为数据新近性的因果作用。', '',
            overall[columns].round(6).to_string(index=False), '', '训练队列',
            pd.DataFrame(cohorts).to_string(index=False), '',
            'old_B为2021年前冻结模型；recent_2021/recent_2022为本轮模型；training_prior/recent90_prior使用各自清除后的训练标签。',
            'recent_2021在2023也作一年未更新对照。每年各方法使用同一批评价记录。',
            'top10为每个当地日按P4取前ceil(10%样本)的离线排序诊断，未限制报告到达顺序和辖区，不代表实时调度。',
            '比例基线评分相同，按记录ID打破并列；其top10成绩受并列规则影响。随机抽取10%的期望覆盖约10%的四级。',
            'AP需结合四级占比解释。概率可靠性另见calibration.csv固定分箱的P4均值与真实四级占比。', '',
            '完成标准与下一阶段要求',
            '课程交付应具备可复现训练/时间划分、强基线、逐级误报漏报、来源地区分解、解释与诚实局限。实验未超过基线也应如实交付。',
            '研究推进门槛建议为两个后续时间窗口LL与Brier均优于近期比例基线，四级AP和固定核实预算下覆盖超过简单排序，报告配对区间与代价。',
            '若需一个可讨论的排序里程碑，可先设前10%核实量覆盖至少20%四级，即约2倍随机覆盖；此数值是项目建议，需交通使用方确认。',
            '实际核实辅助应使用首报时可得输入、完整到达队列、真实辖区和人员能力，预先约定允许漏核实、额外核实量和最长等待。',
            '警力人数和装备建议还需直接的占道/处置需求标签、出警与资源记录及真实流程验证；现有历史等级无法确定人数。',
            '通用准确率不能替代用途指标。真实使用的验收幅度需由漏核实损失与可承受工作量决定。',
            'NIST AI RMF的MEASURE框架要求结合用途和接近部署环境的条件评价，并记录基线与不确定性。',
            '参考 https://airc.nist.gov/airmf-resources/airmf/5-sec-core/', '',
            '复现 python severity_retrain.py；完成文件可复用，中断可从保存的模型和预测继续，协议或输入变化会拒绝混用。']
        (OUT / 'report.txt').write_text('\n'.join(lines), encoding='utf-8')
    def main():
        OUT.mkdir(exist_ok=True)
        protocol_path = OUT / 'protocol.json'
        params = json.loads((ROOT / 'Analysis/severity_diagnostic12/protocol.json').read_text())['params']
        protected = [DATA, HOLDOUT / 'predictions.npz', HOLDOUT / 'rows.csv.gz', HOLDOUT / 'freeze.json',
                     ROOT / 'Analysis/severity_feature_comparison/2021_B_model.joblib']
        index = json.loads((CACHE / 'cache_index.json').read_text())
        protected += [CACHE / 'raw_cache' / name for name in index['2021']]
        protocol = dict(code_sha256=sha256(Path(__file__)), input_sha256={str(p.relative_to(ROOT)): sha256(p) for p in protected},
            params=params, schedules=[dict(train_year=2021, evaluation_years=[2022, 2023]), dict(train_year=2022, evaluation_years=[2023])],
            preprocessing='Fit only on each purged training year, category min_count20, frozen row-independent weather, B28 features',
            exclusion='Train start/end before next Jan1; candidate groups with any evaluation record removed from training; identical original holdout rows',
            status='Exploratory reuse of previously evaluated future data, no calibration/weights/threshold search',
            ranking='Fixed top10% per local day offline; grade4 AP, recall/precision at argmax; source/state/month groups',
            selection='No automatic promotion or reselection based on these evaluation results')
        if protocol_path.exists():
            assert json.loads(protocol_path.read_text()) == protocol, 'Resume protocol mismatch'
        else:
            write('protocol.json', protocol)
        if (OUT / 'verification.json').exists():
            raise FileExistsError('Completed retraining run preserved')
        print('Protocol saved. Loading recent eligible records.', flush=True)
        frame = load_recent()
        holdout_rows = pd.read_csv(HOLDOUT / 'rows.csv.gz')
        frame = frame.set_index('base_row', drop=False)
        evaluation = frame.loc[holdout_rows.base_row].reset_index(drop=True)
        with np.load(HOLDOUT / 'predictions.npz') as saved:
            np.testing.assert_array_equal(evaluation.base_row, saved['base_row'])
            np.testing.assert_array_equal(evaluation.severity, saved['true'])
            old_probabilities = saved['probabilities'].copy()
        records, cohorts, intervals, calibration = [], [], [], []
        predictions_2021 = {}
        for train_year in [2021, 2022]:
            cutoff = pd.Timestamp(f'{train_year+1}-01-01')
            target_years = [2022, 2023] if train_year == 2021 else [2023]
            targets = evaluation[evaluation.start_time.dt.year.isin(target_years)]
            candidate = frame[frame.start_time.dt.year.eq(train_year) & frame.end_time.lt(cutoff)]
            train = candidate[~candidate.event_group.isin(targets.event_group)].reset_index(drop=True)
            assert len(train) and train.start_time.max() < cutoff and train.end_time.max() < cutoff
            assert not set(train.event_group) & set(targets.event_group)
            recent = train[train.start_time.ge(cutoff-pd.Timedelta(days=90))]
            model_path = OUT / f'recent_{train_year}_model.joblib'
            if model_path.exists():
                bundle = joblib.load(model_path)
                assert bundle['protocol_sha256'] == sha256(protocol_path)
            else:
                print(f'Fitting preprocessing on {train_year}: {len(train)} rows.', flush=True)
                weather, encoder = fit_inputs(train)
                values = encode(train, weather, encoder)
                model = lgb.LGBMClassifier(**params)
                start = time.perf_counter()
                model.fit(values, train.severity, categorical_feature=encoder.categorical)
                elapsed = time.perf_counter()-start
                bundle = dict(model=model, encoder=encoder, weather=weather, columns=encoder.columns,
                    train_year=train_year, train_n=len(train), status='exploratory_research',
                    fit_seconds=elapsed, protocol_sha256=sha256(protocol_path))
                joblib.dump(bundle, model_path, compress=3)
                del values, model, weather, encoder
                gc.collect()
            for grade in range(1, 5):
                cohorts.append(dict(train_year=train_year, grade=grade, train_n=len(train), grade_n=int(train.severity.eq(grade).sum()),
                    recent90_n=len(recent), end_boundary_excluded=int(frame.start_time.dt.year.eq(train_year).sum()-len(candidate)),
                    event_overlap_removed=len(candidate)-len(train), fit_seconds=bundle['fit_seconds']))
            for year in target_years:
                mask = evaluation.start_time.dt.year.eq(year).to_numpy()
                rows = evaluation.loc[mask].reset_index(drop=True)
                truth = rows.severity.to_numpy(int)
                cache_path = OUT / f'recent_{train_year}_on_{year}.npz'
                if cache_path.exists():
                    with np.load(cache_path) as saved:
                        np.testing.assert_array_equal(rows.base_row, saved['base_row'])
                        np.testing.assert_array_equal(truth, saved['true'])
                        p = saved['probabilities'].copy()
                else:
                    values = encode(rows, bundle['weather'], bundle['encoder'])
                    p = bundle['model'].predict_proba(values)
                    np.savez_compressed(cache_path, base_row=rows.base_row.to_numpy(), true=truth, probabilities=p)
                    del values
                assert np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1) and (p >= 0).all()
                reloaded = joblib.load(model_path)
                probe = encode(rows.iloc[:25], reloaded['weather'], reloaded['encoder'])
                np.testing.assert_allclose(reloaded['model'].predict_proba(probe), p[:25], atol=1e-12)
                del reloaded, probe
                method = f'recent_{train_year}'
                if train_year == 2021:
                    predictions_2021[year] = p.copy()
                methods = {method: p, 'old_B': old_probabilities[mask],
                    'training_prior': np.broadcast_to(prior(train.severity), p.shape),
                    'recent90_prior': np.broadcast_to(prior(recent.severity), p.shape)}
                if train_year == 2022:
                    methods['recent_2021'] = predictions_2021[year]
                for name, probabilities in methods.items():
                    scopes = [('all', 'all', np.ones(len(rows), dtype=bool))]
                    for column in ['source', 'state']:
                        scopes += [(column, str(key), rows[column].eq(key).to_numpy()) for key in sorted(rows[column].unique())]
                    scopes += [('month', month, rows.start_time.dt.strftime('%Y-%m').eq(month).to_numpy())
                               for month in sorted(rows.start_time.dt.strftime('%Y-%m').unique())]
                    for scope, value, subset in scopes:
                        record = dict(experiment=train_year, year=year, method=name, scope=scope, value=value,
                                      **details(truth[subset], probabilities[subset]))
                        if scope == 'all':
                            record.update(ranking(truth, probabilities, rows))
                        records.append(record)
                    if name != method:
                        intervals.append(dict(experiment=train_year, year=year, comparator=name,
                            **block_interval(truth, p, probabilities, rows.start_time)))
                    bins = pd.cut(probabilities[:, 3], [-1e-12, .01, .02, .05, .1, .2, .5, 1.000001])
                    diagnostic = pd.DataFrame(dict(bin=bins, p4=probabilities[:, 3], grade4=truth == 4))
                    for key, group in diagnostic.groupby('bin', observed=True):
                        calibration.append(dict(experiment=train_year, year=year, method=name, bin=str(key),
                            n=len(group), mean_p4=group.p4.mean(), observed_grade4=group.grade4.mean()))
                print(f'{method} evaluated on {year}', flush=True)
            pd.DataFrame(records).to_csv(OUT / 'scores.csv', index=False)
            write('cohorts.json', cohorts)
            write('paired_week_intervals.json', intervals)
            del train, candidate, recent, bundle
            gc.collect()
        scores = pd.DataFrame(records)
        scores[scores.scope.eq('all')].to_csv(OUT / 'overall_scores.csv', index=False)
        pd.DataFrame(calibration).to_csv(OUT / 'calibration.csv', index=False)
        report(scores, cohorts)
        assert all(sha256(ROOT / path) == digest for path, digest in protocol['input_sha256'].items())
        assert sha256(Path(__file__)) == protocol['code_sha256']
        write('verification.json', dict(input_hashes_match=True, code_hash_matches=True, same_evaluation_ids=True,
            training_only_preprocessing=True, candidate_event_overlap=0, reload_prediction_parity=True,
            exploratory_reused_test=True, model_sha256={str(year): sha256(OUT / f'recent_{year}_model.joblib') for year in [2021, 2022]}))
        print(scores[scores.scope.eq('all')][['experiment', 'year', 'method', 'log_loss', 'brier', 'macro_f1', 'class4_recall', 'class4_precision']].to_string(index=False))


    def command():
        main()

    _register('severity_retrain',locals())

def _load_binary():
    __file__ = SOURCE_FILE
    __doc__ = 'Train six fixed binary severity candidates, lock one, and evaluate later periods.'
    """Train six fixed binary severity candidates, lock one, and evaluate later periods."""
    from severity import ROOT, source_path
    import argparse
    import gc
    import json
    import time
    from pathlib import Path
    import joblib
    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, precision_recall_curve
    from prepare_model import weather_lag
    from severity_diagnostic12 import event_groups
    from severity_retrain import load_recent, fit_inputs, encode, CACHE, DATA, HOLDOUT
    from severity_runtime import WEATHER, validate_record
    from severity_stage234 import ROOT, sha256
    OUT = ROOT / 'Analysis/severity_binary'
    def write(name, obj):
        (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False,
            default=lambda x: x.item() if isinstance(x, np.generic) else str(x)), encoding='utf-8')
    def probability_metrics(y, p):
        y = np.asarray(y, dtype=bool)
        p = np.clip(p, 1e-15, 1-1e-15)
        return dict(log_loss=float(-(y*np.log(p)+(1-y)*np.log1p(-p)).mean()),
                    brier=float(((p-y)**2).mean()))
    def metrics(frame, p, threshold):
        y = frame.severity.to_numpy() >= 3
        predicted = p >= threshold
        tp = int((y & predicted).sum())
        four = frame.severity.to_numpy() == 4
        return dict(n=len(y), positive_n=int(y.sum()), tp=tp, fp=int((~y & predicted).sum()),
            fn=int((y & ~predicted).sum()), precision=tp/int(predicted.sum()) if predicted.any() else 0.,
            recall=tp/int(y.sum()) if y.any() else None, alert_fraction=float(predicted.mean()),
            grade4_n=int(four.sum()), grade4_recall=float(predicted[four].mean()) if four.any() else None,
            ap=float(average_precision_score(y, p)) if y.any() else None, **probability_metrics(y, p))
    def choose_threshold(y, p):
        precision, recall, thresholds = precision_recall_curve(y, p)
        eligible = np.flatnonzero(recall[:-1] >= .6)
        # Highest precision, then highest threshold (fewest alerts).
        index = max(eligible, key=lambda i: (precision[i], thresholds[i]))
        return float(thresholds[index])
    def logits(p):
        p = np.clip(p, 1e-8, 1-1e-8)
        return np.log(p/(1-p)).reshape(-1, 1)
    def calibrated(calibrator, p):
        return calibrator.predict_proba(logits(p))[:, 1]
    def historical(train, rows):
        keys = ['state', 'county', 'slot']
        prior = (train.severity.ge(3).sum()+.5)/(len(train)+1)
        left = train.assign(slot=train.start_time.dt.hour//6, positive=train.severity.ge(3).astype(int))
        stats = left.groupby(keys, observed=True).positive.agg(['sum', 'count'])
        rates = (stats['sum']+100*prior)/(stats['count']+100)
        right = rows.assign(slot=rows.start_time.dt.hour//6)
        return rates.reindex(pd.MultiIndex.from_frame(right[keys])).fillna(prior).to_numpy(float)
    def audit_labels():
        tables = []
        for stage, path, names in [('raw', ROOT/'US_Accidents_March23.csv', ['Start_Time', 'Source', 'Severity']),
                                    ('cleaned', DATA, ['start_time', 'source', 'severity'])]:
            for chunk in pd.read_csv(path, usecols=names, chunksize=250000):
                chunk.columns = chunk.columns.str.lower()
                chunk['month'] = chunk.start_time.str[:7]
                tables.append(chunk.groupby(['month', 'source', 'severity']).size().rename('n').reset_index().assign(stage=stage))
        # Weather eligibility on cleaned records, independently of cached train/evaluation roles.
        for chunk in pd.read_csv(DATA, usecols=['start_time', 'source', 'severity', 'weather_timestamp', *WEATHER], chunksize=250000):
            keep = chunk.severity.isin([1, 2, 3, 4]) & weather_lag(chunk).between(0, 30) & chunk[WEATHER].isna().sum(axis=1).le(1)
            chunk = chunk.loc[keep].assign(month=chunk.loc[keep, 'start_time'].str[:7])
            tables.append(chunk.groupby(['month', 'source', 'severity']).size().rename('n').reset_index().assign(stage='weather_eligible'))
        result = pd.concat(tables).groupby(['stage', 'month', 'source', 'severity'], as_index=False).n.sum()
        result.to_csv(OUT/'label_audit.csv', index=False)
    def evaluate_methods(rows, methods, phase, scores):
        for name, (p, threshold) in methods.items():
            scores.append(dict(phase=phase, method=name, scope='all', value='all', **metrics(rows, p, threshold)))
            for column in ['source', 'state']:
                for key, indices in rows.groupby(column, observed=True).indices.items():
                    scores.append(dict(phase=phase, method=name, scope=column, value=str(key),
                        **metrics(rows.iloc[indices], p[indices], threshold)))
    def main():
        OUT.mkdir(exist_ok=True)
        params = json.loads((ROOT/'Analysis/severity_diagnostic12/protocol.json').read_text())['params']
        params.update(objective='binary', class_weight=None)
        index = json.loads((CACHE/'cache_index.json').read_text())
        protected = [DATA, ROOT/'US_Accidents_March23.csv', HOLDOUT/'predictions.npz', HOLDOUT/'rows.csv.gz',
            ROOT/'Analysis/severity_feature_comparison/2021_B_predictions.npz', source_path('severity_retrain.py'),
            source_path('severity_runtime.py'), source_path('severity_class1.py'), ROOT/'weather_processing.py']
        protected += [CACHE/'raw_cache'/name for year in ['2020', '2021'] for name in index[year]]
        protocol = dict(code_sha256=sha256(Path(__file__)), inputs={str(p.relative_to(ROOT)):sha256(p) for p in protected},
            params=params, candidates={f'{window}{weight}':dict(start=start, positive_weight=weight)
                for window, start in [('A','2020-10-01'), ('B','2021-04-01')] for weight in [1,2,4]},
            roles='train through Sep2021, calibration Oct, threshold Nov, selection Dec, evaluation 2022Q1-Q4 and 2023Q1',
            target='severity>=3', sigmoid='LogisticRegression on clipped binary logits, C=1e6, max_iter1000, calibration October only',
            probability_choice='Use sigmoid only if November LL and Brier both <= raw, otherwise raw',
            threshold='November recall>=.6 then highest precision then largest threshold',
            acceptance='December precision>=.3,recall>=.6; same-alert-count precision beats training county/6h prior; grade4 recall >= old four-class sum with its November threshold',
            selection='Eligible candidates first, then precision desc, grade4 recall desc, logloss asc, name; if none eligible research reference only',
            purge='Earlier stage end before next stage and remove candidate event groups of all later nominal windows; train purged through available2023. Location rounded3 decimals and consecutive24h sessions.',
            historical='Training county/six-hour positive rates, 100 pseudocounts toward global prior; source excluded',
            uncertainty='500 paired local-calendar-week resamples for selected model vs baselines',
            status='Previously inspected historical data, exploratory; 60%/30% course targets, not operational acceptance')
        if (OUT/'protocol.json').exists():
            assert json.loads((OUT/'protocol.json').read_text()) == protocol, 'Protocol mismatch'
        else:
            write('protocol.json', protocol)
        if (OUT/'verification.json').exists():
            raise FileExistsError('Completed run preserved')
        print('Protocol frozen. Auditing original, cleaned and weather-eligible labels.', flush=True)
        if not (OUT/'label_audit.csv').exists():
            audit_labels()
        recent = load_recent()
        earlier = pd.concat(pd.read_pickle(CACHE/'raw_cache'/name) for name in index['2020'])
        frame = pd.concat([earlier, recent], ignore_index=True)
        del recent, earlier
        for column in ['start_time','end_time']:
            frame[column] = pd.to_datetime(frame[column], format='mixed')
        for column in ['state','source','county']:
            frame[column] = frame[column].astype('string').str.strip().str.upper().fillna('UNKNOWN')
        assert frame.base_row.is_unique
        frame['event_group'] = event_groups(frame)
        frame['role'] = 'unused'
        for role, start, end in [('calibration','2021-10-01','2021-11-01'), ('threshold','2021-11-01','2021-12-01'), ('selection','2021-12-01','2022-01-01')]:
            nominal = frame.start_time.ge(start) & frame.start_time.lt(end)
            future_groups = frame.loc[frame.start_time.ge(end), 'event_group']
            keep = nominal & frame.end_time.lt(end) & ~frame.event_group.isin(future_groups)
            frame.loc[keep, 'role'] = role
        future_groups = frame.loc[frame.start_time.ge('2021-10-01'), 'event_group']
        frame.loc[frame.start_time.ge('2020-10-01') & frame.start_time.lt('2021-10-01') & frame.end_time.lt('2021-10-01') & ~frame.event_group.isin(future_groups), 'role'] = 'train_A'
        stages = {role:frame[frame.role.eq(role)].reset_index(drop=True) for role in ['calibration','threshold','selection','train_A']}
        stages['train_B'] = stages['train_A'][stages['train_A'].start_time.ge('2021-04-01')].reset_index(drop=True)
        roles = frame[['base_row','start_time','end_time','event_group','role','severity','source','state']]
        roles.to_csv(OUT/'roles.csv.gz', index=False)
        for a, b in [('train_A','calibration'),('calibration','threshold'),('threshold','selection')]:
            assert not set(stages[a].event_group) & set(stages[b].event_group)
        cohorts = [dict(role=role,n=len(rows), positives=int(rows.severity.ge(3).sum()), grade4=int(rows.severity.eq(4).sum())) for role,rows in stages.items()]
        write('cohorts.json', cohorts)
        old = {}
        for path, key in [(ROOT/'Analysis/severity_feature_comparison/2021_B_predictions.npz','probabilities'),(HOLDOUT/'predictions.npz','probabilities')]:
            with np.load(path) as saved:
                old.update(zip(saved['base_row'].tolist(), saved[key][:,2:].sum(axis=1).tolist()))
        old_threshold = choose_threshold(stages['threshold'].severity.ge(3), np.array([old[i] for i in stages['threshold'].base_row]))
        old_selection = metrics(stages['selection'],np.array([old[i] for i in stages['selection'].base_row]),old_threshold)
        candidates, scores = [], []
        for window in ['A','B']:
            train = stages['train_'+window]
            print('Preparing window', window, len(train), flush=True)
            weather, encoder = fit_inputs(train)
            x = encode(train, weather, encoder)
            encoded = {role:encode(stages[role],weather,encoder) for role in ['calibration','threshold','selection']}
            h_selection = historical(train, stages['selection'])
            for weight in [1,2,4]:
                name = window+str(weight)
                path = OUT/f'{name}_model.joblib'
                if path.exists():
                    bundle = joblib.load(path)
                    assert bundle['protocol_sha256'] == sha256(OUT/'protocol.json')
                else:
                    model = lgb.LGBMClassifier(**params, scale_pos_weight=weight)
                    start = time.perf_counter()
                    model.fit(x, train.severity.ge(3).astype(int), categorical_feature=encoder.categorical)
                    p = {role:model.predict_proba(values)[:,1] for role,values in encoded.items()}
                    calibrator = LogisticRegression(C=1e6,max_iter=1000).fit(logits(p['calibration']),stages['calibration'].severity.ge(3))
                    adjusted = calibrated(calibrator,p['threshold'])
                    raw_metrics = probability_metrics(stages['threshold'].severity.ge(3),p['threshold'])
                    adjusted_metrics = probability_metrics(stages['threshold'].severity.ge(3),adjusted)
                    version = 'sigmoid' if all(adjusted_metrics[k] <= raw_metrics[k] for k in raw_metrics) else 'raw'
                    threshold = choose_threshold(stages['threshold'].severity.ge(3),adjusted if version=='sigmoid' else p['threshold'])
                    bundle = dict(model=model,weather=weather,encoder=encoder,calibrator=calibrator,
                        probability_version=version,threshold=threshold,name=name,fit_seconds=time.perf_counter()-start,
                        protocol_sha256=sha256(OUT/'protocol.json'))
                    joblib.dump(bundle,path,compress=3)
                p = bundle['model'].predict_proba(encoded['selection'])[:,1]
                if bundle['probability_version']=='sigmoid':
                    p = calibrated(bundle['calibrator'],p)
                record = metrics(stages['selection'],p,bundle['threshold'])
                n_alerts = int((p>=bundle['threshold']).sum())
                baseline_order = np.lexsort((stages['selection'].base_row.to_numpy(),-h_selection))[:n_alerts]
                baseline_precision = float(stages['selection'].severity.iloc[baseline_order].ge(3).mean()) if n_alerts else 0.
                eligible = record['precision']>=.3 and record['recall']>=.6 and record['precision']>baseline_precision and record['grade4_recall']>=old_selection['grade4_recall']
                candidates.append(dict(name=name,eligible=bool(eligible),threshold=bundle['threshold'],probability_version=bundle['probability_version'],historical_matched_precision=baseline_precision,**record))
                evaluate_methods(stages['selection'],{name:(p,bundle['threshold'])},'selection',scores)
                np.savez_compressed(OUT/f'{name}_selection.npz',base_row=stages['selection'].base_row.to_numpy(),probabilities=p)
                pd.DataFrame(candidates).to_csv(OUT/'candidates.csv',index=False)
                print(name,record['precision'],record['recall'],bundle['probability_version'],flush=True)
            del x,encoded,weather,encoder,bundle
            gc.collect()
        chosen = sorted(candidates,key=lambda r:(not r['eligible'],-r['precision'],-r['grade4_recall'],r['log_loss'],r['name']))[0]
        lock = dict(selected=chosen['name'],increment_candidate=chosen['name'] if chosen['eligible'] else None,
            research_only=True,selected_metrics=chosen,old_selection=old_selection,old_threshold=old_threshold,
            model_sha256=sha256(OUT/f"{chosen['name']}_model.joblib"),protocol_sha256=sha256(OUT/'protocol.json'))
        if (OUT/'selection_lock.json').exists():
            assert json.loads((OUT/'selection_lock.json').read_text()) == lock
        else:
            write('selection_lock.json',lock)
        lock_hash = sha256(OUT/'selection_lock.json')
        print('Selected',chosen['name'],'eligible',chosen['eligible'],'before future scoring',flush=True)
        bundle = joblib.load(OUT/f"{chosen['name']}_model.joblib")
        train = stages['train_'+chosen['name'][0]]
        recent_train = train[train.start_time.ge(pd.Timestamp('2021-10-01')-pd.Timedelta(days=90))]
        rows = frame.set_index('base_row').loc[pd.read_csv(HOLDOUT/'rows.csv.gz').base_row].reset_index()
        assert not set(train.event_group) & set(rows.event_group)
        values = encode(rows,bundle['weather'],bundle['encoder'])
        raw_p = bundle['model'].predict_proba(values)[:,1]
        p = calibrated(bundle['calibrator'],raw_p) if bundle['probability_version']=='sigmoid' else raw_p
        sample = encode(rows.iloc[:20],bundle['weather'],bundle['encoder'])
        np.testing.assert_allclose(bundle['model'].predict_proba(sample)[:,1],raw_p[:20],atol=1e-12)
        np.savez_compressed(OUT/'evaluation.npz',base_row=rows.base_row.to_numpy(),true=rows.severity.to_numpy(),probabilities=p)
        base = {'training_prior':np.full(len(rows),(train.severity.ge(3).sum()+.5)/(len(train)+1)),
            'recent90_prior':np.full(len(rows),(recent_train.severity.ge(3).sum()+.5)/(len(recent_train)+1)),
            'historical':historical(train,rows),'old_four_sum':np.array([old[i] for i in rows.base_row])}
        thresholds = {}
        for name in base:
            nov = stages['threshold']
            if name=='historical':
                nov_p = historical(train,nov)
            elif name=='old_four_sum':
                nov_p = np.array([old[i] for i in nov.base_row])
            else:
                nov_p = np.full(len(nov),base[name][0])
            thresholds[name] = choose_threshold(nov.severity.ge(3),nov_p)
        intervals = []
        for period in ['2022Q1','2022Q2','2022Q3','2022Q4','2023Q1']:
            mask = rows.start_time.dt.to_period('Q').astype(str).eq(period).to_numpy()
            sub = rows.loc[mask].reset_index(drop=True)
            methods = {chosen['name']:(p[mask],chosen['threshold'])}
            methods.update({name:(q[mask],thresholds[name]) for name,q in base.items()})
            evaluate_methods(sub,methods,period,scores)
            for name,q in base.items():
                work = pd.DataFrame(dict(week=sub.start_time.dt.to_period('W').astype(str),
                    ll=-(sub.severity.ge(3)*np.log(np.clip(p[mask],1e-15,1))+(~sub.severity.ge(3))*np.log(np.clip(1-p[mask],1e-15,1)))+
                        sub.severity.ge(3)*np.log(np.clip(q[mask],1e-15,1))+(~sub.severity.ge(3))*np.log(np.clip(1-q[mask],1e-15,1)),
                    br=(p[mask]-sub.severity.ge(3))**2-(q[mask]-sub.severity.ge(3))**2,n=1)).groupby('week').sum()
                indices = np.random.default_rng(20261208).integers(0,len(work),size=(500,len(work)))
                intervals.append(dict(period=period,comparator=name,**{k:np.quantile(work[k].to_numpy()[indices].sum(axis=1)/work.n.to_numpy()[indices].sum(axis=1),[.025,.975]).tolist() for k in ['ll','br']}))
        table = pd.DataFrame(scores)
        table.to_csv(OUT/'scores.csv',index=False)
        overall = table[table.scope.eq('all')]
        overall.to_csv(OUT/'overall_scores.csv',index=False)
        write('paired_week_intervals.json',intervals)
        (OUT/'report.txt').write_text('\n'.join(['两档事故等级预测实验','',
            '目标为历史Severity1–2与3–4。六候选训练/校准/阈值/选模按2021年9月底、10月、11月、12月分段，后续2022逐季及2023Q1固定评价。',
            '标签审计见label_audit.csv，分角色样本见cohorts.json，逐条划分见roles.csv.gz。',
            '全流程使用天气合格队列，开始与结束限制及近似候选事件清除。缺首报快照与真实标签发布时间，历史数据此前已查看，属于探索性研究。',
            '60%召回与30%精确率为课程原型建议目标。原四分类与概率接口、所有历史结果有独立记录。',
            '候选',pd.DataFrame(candidates).round(5).to_string(index=False),'',
            f"选择{chosen['name']}，通过选择门槛={chosen['eligible']}。锁定在后续评价之前，未达标时保留研究参照。",'',
            overall.round(5).to_string(index=False),'',
            '所有阈值在11月确定并固定。比例基线阈值可能提示所有事故，需结合alert_fraction理解精确率与召回。',
            '来源、州分解见scores.csv。四级召回单列。周重采样区间只描述已查看历史数据。',
            '单次预测 python severity_binary.py --predict 请求JSON路径。请求格式沿用records数组、时间地点天气字段。',
            '复现 python severity_binary.py。完成运行保留，中断可复用保存候选。']),encoding='utf-8')
        assert sha256(OUT/'selection_lock.json') == lock_hash
        assert all(sha256(ROOT/path)==digest for path,digest in protocol['inputs'].items())
        assert sha256(Path(__file__))==protocol['code_sha256']
        write('verification.json',dict(inputs_unchanged=True,code_hash_matches=True,selection_locked_before_future=True,
            role_event_overlap=0,reload_prediction_parity=True,exploratory=True))
        print(overall.to_string(index=False),flush=True)
    def predict(path):
        lock = json.loads((OUT/'selection_lock.json').read_text())
        model_path = OUT/f"{lock['selected']}_model.joblib"
        assert sha256(model_path)==lock['model_sha256']
        bundle = joblib.load(model_path)
        payload = json.loads(Path(path).read_text(encoding='utf-8-sig'))
        raw = pd.DataFrame([validate_record(record,facilities=()) for record in payload['records']])
        p = bundle['model'].predict_proba(encode(raw,bundle['weather'],bundle['encoder']))[:,1]
        if bundle['probability_version']=='sigmoid':
            p = calibrated(bundle['calibrator'],p)
        print(json.dumps(dict(model=lock['selected'],research_only=True,accepted=lock['increment_candidate'] is not None,
            predictions=[dict(high_impact_probability=float(q),threshold=bundle['threshold'],predicted_group='3–4' if q>=bundle['threshold'] else '1–2') for q in p]),ensure_ascii=False,indent=2))


    def command():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--predict')
        args = parser.parse_args()
        predict(args.predict) if args.predict else main()

    _register('severity_binary',locals())

def _load_workflow():
    __file__ = SOURCE_FILE
    __doc__ = 'Shared data selection and linear preprocessing for severity experiments.'
    """Shared data selection and linear preprocessing for severity experiments."""
    from severity import ROOT, source_path
    import json
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from severity_retrain import CACHE, DATA
    from severity_retrain import encode
    from severity_binary import calibrated, logits, probability_metrics
    def cached_history():
        index = json.loads((CACHE/'cache_index.json').read_text())
        return pd.concat(pd.read_pickle(CACHE/'raw_cache'/name)
            for year in ['2020','2021'] for name in index[year])
    def cleaned_rows(row_ids, columns, chunksize=200000):
        wanted = set(row_ids)
        parts = [chunk.loc[chunk.index.isin(wanted)].rename_axis('base_row').reset_index()
            for chunk in pd.read_csv(DATA,usecols=columns,dtype={'zipcode':'string'},chunksize=chunksize)]
        return pd.concat(parts,ignore_index=True)
    def rolling_roles(history, month):
        cutoff = pd.Timestamp(month)
        boundary = cutoff+pd.offsets.MonthBegin(1)
        finish = boundary+pd.offsets.MonthBegin(1)
        threshold = history[history.start_time.ge(cutoff)&history.start_time.lt(boundary)&history.end_time.lt(boundary)].copy()
        evaluation = history[history.start_time.ge(boundary)&history.start_time.lt(finish)].copy()
        threshold = threshold[~threshold.event_group.isin(evaluation.event_group)]
        train = history[history.start_time.lt(cutoff)&history.end_time.lt(cutoff)].copy()
        train = train[~train.event_group.isin(pd.concat([threshold,evaluation]).event_group)]
        return dict(train=train,threshold=threshold,evaluation=evaluation)
    def linear_model(encoder, class_weight=None):
        numeric = [i for i in range(28) if i not in encoder.categorical]
        return make_pipeline(ColumnTransformer([
            ('numeric',StandardScaler(),numeric),
            ('category',OneHotEncoder(handle_unknown='ignore'),encoder.categorical)]),
            LogisticRegression(C=1,solver='lbfgs',max_iter=1000,tol=1e-4,class_weight=class_weight))
    def calibrated_bundle(model, weather, encoder, calibration_rows, threshold_rows):
        calibration_p = model.predict_proba(encode(calibration_rows,weather,encoder))[:,1]
        calibrator = LogisticRegression(C=1e6,max_iter=1000).fit(logits(calibration_p),calibration_rows.severity.eq(4))
        raw_p = model.predict_proba(encode(threshold_rows,weather,encoder))[:,1]
        adjusted_p = calibrated(calibrator,raw_p)
        raw_loss = probability_metrics(threshold_rows.severity.eq(4),raw_p)
        adjusted_loss = probability_metrics(threshold_rows.severity.eq(4),adjusted_p)
        version = 'sigmoid' if all(adjusted_loss[key]<=raw_loss[key] for key in raw_loss) else 'raw'
        return dict(model=model,weather=weather,encoder=encoder,calibrator=calibrator,probability_version=version,
            raw_november_losses=raw_loss,calibrated_november_losses=adjusted_loss)

    _register('severity_workflow',locals())

def _load_followup():
    __file__ = SOURCE_FILE
    __doc__ = 'Fixed rolling model diagnosis, first-report audit and county/shift replay.'
    """Fixed rolling model diagnosis, first-report audit and county/shift replay."""
    from severity import ROOT, source_path
    import gc
    import json
    import warnings
    from pathlib import Path
    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    from sklearn.exceptions import ConvergenceWarning
    from severity_binary import choose_threshold, metrics
    from severity_retrain import fit_inputs, encode
    from severity_queue_replay import simulate, timestamps, metric
    from severity_stage234 import ROOT, sha256
    from severity_workflow import cached_history, cleaned_rows, rolling_roles, linear_model
    OUT = ROOT / 'Analysis/severity_followup'
    SOURCE = ROOT / 'Analysis/severity_source1'
    def write(name, value):
        (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
            default=lambda x: x.item() if isinstance(x, np.generic) else str(x), allow_nan=False), encoding='utf-8')
    def diagnosis(history):
        params = json.loads((SOURCE/'protocol.json').read_text())['params']
        results, cohorts, cases = [], [], []
        for threshold_month in ['2021-04', '2021-07', '2021-10']:
            roles = rolling_roles(history,threshold_month)
            train,threshold_rows,evaluation = (roles[name] for name in ['train','threshold','evaluation'])
            for name, rows in roles.items():
                cohorts.append(dict(fold=threshold_month, role=name, n=len(rows), four=int(rows.severity.eq(4).sum())))
            assert not set(train.event_group) & set(pd.concat([threshold_rows, evaluation]).event_group)
            weather, encoder = fit_inputs(train)
            xs = {name: encode(rows, weather, encoder) for name, rows in roles.items()}
            linear = linear_model(encoder)
            models = {'logistic': linear,
                'current': lgb.LGBMClassifier(**params),
                'shallow': lgb.LGBMClassifier(**{**params, 'num_leaves': 15, 'n_estimators': 150}),
                'deeper': lgb.LGBMClassifier(**{**params, 'num_leaves': 63, 'min_child_samples': 100, 'n_estimators': 400})}
            for name, model in models.items():
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always', ConvergenceWarning)
                    if name == 'logistic':
                        model.fit(xs['train'], train.severity.eq(4).astype(int))
                    else:
                        model.fit(xs['train'], train.severity.eq(4).astype(int), categorical_feature=encoder.categorical)
                probabilities = {role: model.predict_proba(x)[:, 1] for role, x in xs.items()}
                threshold = choose_threshold(threshold_rows.severity.eq(4), probabilities['threshold'])
                for role, rows in roles.items():
                    p = probabilities[role]
                    oracle = choose_threshold(rows.severity.eq(4), p)
                    oracle_metrics = metrics(rows, p, oracle)
                    results.append(dict(fold=threshold_month, model=name, role=role, threshold=threshold,
                        diagnostic_precision60=oracle_metrics['precision'], diagnostic_recall=oracle_metrics['recall'],
                        convergence_warning=any(isinstance(w.message, ConvergenceWarning) for w in caught),
                        **metrics(rows, p, threshold)))
                if name == 'current':
                    # Find observable near-neighbours for deterministic error examples.
                    evaluation = evaluation.assign(probability=probabilities['evaluation'])
                    fp = evaluation[evaluation.severity.eq(2) & evaluation.probability.ge(threshold)]
                    fn = evaluation[evaluation.severity.eq(4) & evaluation.probability.lt(threshold)]
                    for row in fp.sort_values(['probability', 'base_row'], ascending=[False, True]).head(30).itertuples():
                        matches = fn[fn.state.eq(row.state) & fn.county.eq(row.county)]
                        if matches.empty:
                            continue
                        distance = ((matches.start_lat-row.start_lat)**2 + (matches.start_lng-row.start_lng)**2)**.5
                        hours = (matches.start_time-row.start_time).abs().dt.total_seconds()/3600
                        candidate = matches.loc[(distance <= .02) & (hours <= 168)]
                        if candidate.empty:
                            continue
                        other = candidate.loc[(distance.loc[candidate.index] + hours.loc[candidate.index]/168).idxmin()]
                        for kind, record in [('false_positive', pd.Series(row._asdict())), ('false_negative', other)]:
                            cases.append(dict(fold=threshold_month, pair=len(cases)//2, kind=kind,
                                **{c: record[c] for c in ['base_row','severity','probability','start_time','state','county',
                                    'start_lat','start_lng','temperature_c','visibility_km','weather_condition']}))
                        if sum(c['fold']==threshold_month for c in cases) >= 10:
                            break
                print('Finished', threshold_month, name, flush=True)
            pd.DataFrame(results).to_csv(OUT/'model_scores.csv', index=False)
            pd.DataFrame(cohorts).to_csv(OUT/'rolling_cohorts.csv', index=False)
            pd.DataFrame(cases).to_csv(OUT/'error_pairs.csv', index=False)
            del xs, models, model, train, weather, encoder
            gc.collect()
    def queue_metric(frame):
        """Use relative times rounded to 0.6 microseconds for deadline comparisons."""
        relative = frame.assign(
            completion=(frame.completion-frame.arrival).round(8),
            stop=(frame.stop-frame.arrival).round(8),
            arrival=0.)
        return metric(relative)
    def replay():
        rows = pd.read_csv(SOURCE/'evaluation_rows.csv.gz', parse_dates=['start_time'])
        with np.load(SOURCE/'predictions.npz') as saved:
            np.testing.assert_array_equal(rows.base_row, saved['base_row'])
            rows['severity'] = saved['true']
            rows['model'] = saved['source1_specific']
            rows['historical'] = saved['historical']
        rows = rows.merge(cleaned_rows(rows.base_row,['timezone'],300000),on='base_row',validate='one_to_one')
        utc = timestamps(rows)
        write('queue_cohort.json', dict(before=len(rows), invalid_clock=int(utc.isna().sum()),
            after=int(utc.notna().sum())))
        rows = rows.loc[utc.notna()].copy()
        rows['utc'] = utc.loc[rows.index]
        # Local shifts 00-08, 08-16, 16-24. UTC arithmetic preserves DST elapsed time.
        rows['shift'] = rows.start_time.dt.floor('8h')
        scores, changes, counties = [], [], []
        for period, period_rows in rows.groupby('period', sort=True):
            period_rows = period_rows.reset_index(drop=True)
            arrivals = np.empty(len(period_rows))
            stops = np.empty(len(period_rows))
            completed = {(m,p): np.full(len(period_rows), np.nan) for m in [5,15,30] for p in ['fifo','historical','model']}
            for (state, county, zone, shift), group in period_rows.groupby(['state','county','timezone','shift']):
                start = pd.Timestamp(shift).tz_localize(zone, ambiguous='NaT', nonexistent='NaT')
                end = (pd.Timestamp(shift)+pd.Timedelta(hours=8)).tz_localize(zone, ambiguous='NaT', nonexistent='NaT')
                assert not pd.isna(start) and not pd.isna(end)
                arrival = (group.utc-start.tz_convert('UTC')).dt.total_seconds().to_numpy()/60
                stop = (end-start).total_seconds()/60
                assert (arrival >= 0).all() and (arrival < stop).all()
                positions = group.index.to_numpy()
                arrivals[positions] = arrival
                stops[positions] = stop
                for minutes in [5,15,30]:
                    counts = []
                    for policy in ['fifo','historical','model']:
                        priority = np.zeros(len(group)) if policy=='fifo' else group[policy].to_numpy()
                        completion, pending, contested = simulate(arrival, priority, group.base_row.to_numpy(), minutes, stop)
                        completed[minutes,policy][positions] = completion
                        counts.append(int(np.isfinite(completion).sum()))
                        counties.append(dict(period=period, state=state, county=county, timezone=zone, shift=shift,
                            service_minutes=minutes, policy=policy, contested=contested, peak_pending=pending,
                            n=len(group), completed=int(np.isfinite(completion).sum()),
                            verified_grade4=int((np.isfinite(completion) & group.severity.eq(4).to_numpy()).sum())))
                    assert len(set(counts))==1
            base = pd.DataFrame(dict(base_row=period_rows.base_row, grade=period_rows.severity, arrival=arrivals, stop=stops))
            record = pd.concat([base.assign(completion=value, service_minutes=m, policy=p)
                for (m,p),value in completed.items()], ignore_index=True)
            record.to_csv(OUT/f'{period}_queue.csv.gz', index=False)
            for (minutes, policy), group in record.groupby(['service_minutes','policy']):
                scores.append(dict(period=period, service_minutes=minutes, policy=policy, **queue_metric(group)))
            for minutes in [5,15,30]:
                selected = record[record.service_minutes.eq(minutes)]
                pivot = selected.pivot(index='base_row', columns='policy', values='completion')
                meta = selected[selected.policy.eq('fifo')].set_index('base_row').loc[pivot.index]
                four = meta.grade.eq(4)
                for policy in ['model','historical']:
                    changes.append(dict(period=period, service_minutes=minutes, policy=policy,
                        earlier=int((four & pivot[policy].lt(pivot.fifo)).sum()),
                        later=int((four & pivot[policy].gt(pivot.fifo)).sum()),
                        rescued=int((four & pivot.fifo.isna() & pivot[policy].notna()).sum()),
                        displaced=int((four & pivot.fifo.notna() & pivot[policy].isna()).sum())))
            print('Replayed',period,flush=True)
        pd.DataFrame(scores).to_csv(OUT/'queue_scores.csv',index=False)
        pd.DataFrame(changes).to_csv(OUT/'queue_changes.csv',index=False)
        pd.DataFrame(counties).to_csv(OUT/'shift_scores.csv.gz',index=False)
    def main():
        OUT.mkdir(exist_ok=True)
        if (OUT/'protocol.json').exists():
            raise FileExistsError('Preserve existing follow-up experiment')
        protected = [SOURCE/'predictions.npz', SOURCE/'model.joblib', SOURCE/'lock.json',
            ROOT/'Analysis/severity_binary/roles.csv.gz',source_path('severity_workflow.py')]
        hashes = {str(p.relative_to(ROOT)): sha256(p) for p in protected}
        write('protocol.json', dict(code_sha256=sha256(Path(__file__)), inputs=hashes,
            folds='Train expanding from 2020Oct, cutoff Apr/Jul/Oct2021; cutoff month threshold, next month evaluation',
            roles='Inherited train_A/calibration/threshold/selection IDs, future event purge retained; end before train/threshold cutoff; cross-role group purge',
            models='Logistic C1 standard numeric and onehot categorical, unweighted; current LGBM274/leaves31; shallow150/15; deeper400/63/minchild100. Tree weights2. No tuning or promotion.',
            preprocessing='Fresh training-only frozen weather and 28-feature vocabulary per fold; common to all models',
            metrics='AP, locked previous-month threshold; diagnostic optimal precision at recall60 on each role separately, in-sample values optimistic; weighted raw probabilities not comparable calibration claims',
            queue='Frozen Source1 model and historical scores, identical eligible arrivals; one virtual reviewer per state/county/timezone per local8h shift, empty queue each shift, unfinished discarded, fixed5/15/30min; start_time proxies arrival, no travel',
            limits='Exploratory already viewed historical data; incomplete weather/source subset; no actual report snapshots/personnel; no staffing recommendation'))
        roles = pd.read_csv(ROOT/'Analysis/severity_binary/roles.csv.gz', usecols=['base_row','role','event_group'])
        history = cached_history()
        history = history[history.source.str.upper().eq('SOURCE1') & history.severity.isin([2,4])]
        history = history.merge(roles[roles.role.isin(['train_A','calibration','threshold','selection'])],on='base_row',validate='one_to_one')
        diagnosis(history)
        del history
        gc.collect()
        replay()
        assert all(sha256(ROOT/path)==digest for path,digest in hashes.items())
        write('verification.json',dict(inputs_unchanged=True, code_hash_matches=sha256(Path(__file__))==json.loads((OUT/'protocol.json').read_text())['code_sha256'],
            event_roles_disjoint=True, capacity_equal=True, arrival_aware=True, independent_test=False))


    def command():
        main()

    _register('severity_followup',locals())

def _load_source1():
    __file__ = SOURCE_FILE
    __doc__ = 'One fixed Source1 grade2/4 comparison with existing binary and historical scores.'
    """One fixed Source1 grade2/4 comparison with existing binary and historical scores."""
    from severity import ROOT, source_path
    import gc
    import json
    import time
    from pathlib import Path
    import joblib
    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    from sklearn.metrics import precision_recall_curve
    from severity_binary import choose_threshold, calibrated, metrics, historical
    from severity_retrain import fit_inputs, encode, CACHE, DATA, HOLDOUT
    from severity_final_holdout import COLUMNS
    from severity_stage234 import ROOT, sha256
    from severity_workflow import cached_history, cleaned_rows, calibrated_bundle
    OUT = ROOT/'Analysis/severity_source1'
    PREVIOUS = ROOT/'Analysis/severity_binary'
    def write(name, value):
        (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,
            default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')
    def score_bundle(bundle, rows):
        p = bundle['model'].predict_proba(encode(rows,bundle['weather'],bundle['encoder']))[:,1]
        return calibrated(bundle['calibrator'],p) if bundle['probability_version']=='sigmoid' else p
    def matched_metrics(rows,p,n):
        order = np.lexsort((rows.base_row.to_numpy(),-p))[:n]
        four = rows.severity.eq(4).to_numpy()
        return dict(alerts=n,precision=float(four[order].mean()) if n else 0.,
            recall=float(four[order].sum()/four.sum()) if four.any() else None)
    def main():
        OUT.mkdir(exist_ok=True)
        old_lock = json.loads((PREVIOUS/'selection_lock.json').read_text())
        old_path = PREVIOUS/f"{old_lock['selected']}_model.joblib"
        index = json.loads((CACHE/'cache_index.json').read_text())
        inputs = [PREVIOUS/'roles.csv.gz',PREVIOUS/'label_audit.csv',old_path,
            HOLDOUT/'rows.csv.gz',HOLDOUT/'predictions.npz',DATA,source_path('severity_binary.py'),source_path('severity_retrain.py'),source_path('severity_workflow.py')]
        inputs += [CACHE/'raw_cache'/name for year in ['2020','2021'] for name in index[year]]
        params = json.loads((ROOT/'Analysis/severity_diagnostic12/protocol.json').read_text())['params']
        params.update(objective='binary',scale_pos_weight=2)
        protocol = dict(code_sha256=sha256(Path(__file__)),inputs={str(p.relative_to(ROOT)):sha256(p) for p in inputs},
            scope='Historical Source1 and grades2/4 only; source used for eligibility, not a feature',
            params=params,train='2020Oct-2021Sep using previous train_A IDs; previously purged against all future periods',
            calibration='2021Oct sigmoid on model logits; LogisticRegression C1e6 max_iter1000',
            threshold='2021Nov raw/sigmoid chosen if both probability losses improve; recall>=.6 then max precision then largest threshold',
            comparison='Source1-specific binary, existing A2, county/six-hour prior with100 pseudocounts. Each uses same November Source1 grade2/4 threshold rule. Existing original threshold also reported.',
            evaluation='2021Dec plus 2022Q1-Q4 and2023Q1, same Source1 grade2/4 IDs for all methods; no future tuning',
            additional='Matched alert count and fixed100 reviews per local day/quarter; latter are offline ranking diagnostics; optimistic threshold60 and500 week block intervals',
            decision='precision>=.3 and recall>=.6 in two consecutive2022 quarters plus outperform historical at equal alerts. Course target, not deployment acceptance.',
            status='Source-limited exploratory follow-up, all historical evaluation periods previously viewed; source mapping and label definitions unverified')
        if (OUT/'protocol.json').exists():
            assert json.loads((OUT/'protocol.json').read_text())==protocol,'Resume protocol mismatch'
        else:
            write('protocol.json',protocol)
        if (OUT/'verification.json').exists():
            raise FileExistsError('Completed comparison preserved')
        audit = pd.read_csv(PREVIOUS/'label_audit.csv')
        audit[audit.source.str.upper().eq('SOURCE1')].to_csv(OUT/'monthly_label_audit.csv',index=False)
        roles = pd.read_csv(PREVIOUS/'roles.csv.gz',usecols=['base_row','role','event_group'])
        history = cached_history()
        history['source'] = history.source.astype('string').str.strip().str.upper()
        history = history[history.source.eq('SOURCE1') & history.severity.isin([2,4])].copy()
        history = history.merge(roles,on='base_row',validate='one_to_one')
        for column in ['state','county']:
            history[column] = history[column].astype('string').str.strip().str.upper().fillna('UNKNOWN')
        stages = {role:history[history.role.eq(role)].reset_index(drop=True) for role in ['train_A','calibration','threshold','selection']}
        cohorts = [dict(role=role,n=len(g),grade2=int(g.severity.eq(2).sum()),grade4=int(g.severity.eq(4).sum())) for role,g in stages.items()]
        write('cohorts.json',cohorts)
        history[history.role.isin(stages)][['base_row','role','event_group','severity']].to_csv(OUT/'development_roles.csv.gz',index=False)
        print('Source1 cohorts',cohorts,flush=True)
        train = stages['train_A']
        path = OUT/'model.joblib'
        if path.exists():
            bundle = joblib.load(path)
            assert bundle['protocol_sha256']==sha256(OUT/'protocol.json')
        else:
            weather,encoder = fit_inputs(train)
            x = encode(train,weather,encoder)
            model = lgb.LGBMClassifier(**params)
            start = time.perf_counter()
            model.fit(x,train.severity.eq(4).astype(int),categorical_feature=encoder.categorical)
            bundle = calibrated_bundle(model,weather,encoder,stages['calibration'],stages['threshold'])
            bundle.update(protocol_sha256=sha256(OUT/'protocol.json'),fit_seconds=time.perf_counter()-start,
                status='source1_grade24_research')
            joblib.dump(bundle,path,compress=3)
            del x,model,weather,encoder
            gc.collect()
        old = joblib.load(old_path)
        nov = stages['threshold']
        thresholds = {name:choose_threshold(nov.severity.eq(4),p) for name,p in {
            'source1_specific':score_bundle(bundle,nov),'existing_A2':score_bundle(old,nov),'historical':historical(train,nov)}.items()}
        thresholds['existing_original_threshold'] = old['threshold']
        lock = dict(thresholds=thresholds,model_sha256=sha256(path),protocol_sha256=sha256(OUT/'protocol.json'),
            probability_version=bundle['probability_version'],train_source='SOURCE1',supported_grades=[2,4],research_only=True)
        if (OUT/'lock.json').exists():
            assert json.loads((OUT/'lock.json').read_text())==lock
        else:
            write('lock.json',lock)
        lock_hash = sha256(OUT/'lock.json')
        print('Model and all thresholds locked before later evaluation',thresholds,flush=True)
        held_meta = pd.read_csv(HOLDOUT/'rows.csv.gz')
        with np.load(HOLDOUT/'predictions.npz') as saved:
            np.testing.assert_array_equal(held_meta.base_row,saved['base_row'])
            held_meta['severity'] = saved['true']
        wanted = held_meta[held_meta.source.str.upper().eq('SOURCE1') & held_meta.severity.isin([2,4])].base_row
        evaluation = cleaned_rows(wanted,list(dict.fromkeys([*COLUMNS,'severity','source'])))
        evaluation = evaluation.set_index('base_row').loc[wanted].reset_index()
        evaluation['start_time'] = pd.to_datetime(evaluation.start_time,format='mixed')
        for column in ['state','county']:
            evaluation[column] = evaluation[column].astype('string').str.strip().str.upper().fillna('UNKNOWN')
        np.testing.assert_array_equal(evaluation.severity,held_meta.set_index('base_row').loc[wanted,'severity'])
        assert not set(train.event_group) & set(roles.set_index('base_row').loc[wanted,'event_group'])
        rows = pd.concat([stages['selection'],evaluation],ignore_index=True)
        rows['period'] = rows.start_time.dt.to_period('Q').astype(str)
        rows.loc[rows.start_time.lt('2022-01-01'),'period'] = '2021Dec'
        methods = {'source1_specific':score_bundle(bundle,rows),'existing_A2':score_bundle(old,rows),'historical':historical(train,rows)}
        methods['existing_original_threshold'] = methods['existing_A2']
        np.savez_compressed(OUT/'predictions.npz',base_row=rows.base_row.to_numpy(),true=rows.severity.to_numpy(),**methods)
        rows[['base_row','period','start_time','state','county']].to_csv(OUT/'evaluation_rows.csv.gz',index=False)
        scores,matched,fixed100,optimistic,intervals = [],[],[],[],[]
        for period,g in rows.groupby('period',sort=True):
            indices = g.index.to_numpy()
            count = int((methods['source1_specific'][indices]>=thresholds['source1_specific']).sum())
            for name,p in methods.items():
                prob = p[indices]
                scores.append(dict(period=period,method=name,scope='all',value='all',**metrics(g,prob,thresholds[name])))
                matched.append(dict(period=period,method=name,**matched_metrics(g,prob,count)))
                fixed100.append(dict(period=period,method=name,**matched_metrics(g,prob,min(100,len(g)))))
                for day,sub in g.groupby(g.start_time.dt.date):
                    fixed100.append(dict(period=period,day=str(day),method=name,**matched_metrics(sub,p[sub.index],min(100,len(sub)))))
                for state,positions in g.groupby('state').indices.items():
                    scores.append(dict(period=period,method=name,scope='state',value=state,**metrics(g.iloc[positions],prob[positions],thresholds[name])))
                precision,recall,t = precision_recall_curve(g.severity.eq(4),prob)
                eligible = np.flatnonzero(recall[:-1]>=.6)
                best = max(eligible,key=lambda i:(precision[i],t[i]))
                optimistic.append(dict(period=period,method=name,precision_at_recall60=precision[best],recall=recall[best],threshold=t[best]))
                positive = g.severity.eq(4).to_numpy()
                flag = prob>=thresholds[name]
                blocks = pd.DataFrame(dict(week=g.start_time.dt.to_period('W').astype(str),tp=(positive&flag).astype(int),
                    alerts=flag.astype(int),positive=positive.astype(int))).groupby('week').sum()
                samples = np.random.default_rng(20261208).integers(0,len(blocks),size=(500,len(blocks)))
                sums = blocks.to_numpy()[samples].sum(axis=1)
                for metric,denom in [('precision',1),('recall',2)]:
                    valid = sums[:,denom]>0
                    low,high = np.quantile(sums[valid,0]/sums[valid,denom],[.025,.975])
                    intervals.append(dict(period=period,method=name,metric=metric,low=low,high=high))
            print('Evaluated',period,flush=True)
        scores = pd.DataFrame(scores)
        scores.to_csv(OUT/'scores.csv',index=False)
        overall = scores[scores.scope.eq('all')]
        overall.to_csv(OUT/'overall_scores.csv',index=False)
        pd.DataFrame(matched).to_csv(OUT/'matched_alerts.csv',index=False)
        pd.DataFrame(fixed100).to_csv(OUT/'fixed100_reviews.csv',index=False)
        pd.DataFrame(optimistic).to_csv(OUT/'optimistic_thresholds.csv',index=False)
        pd.DataFrame(intervals).to_csv(OUT/'week_intervals.csv',index=False)
        selected = overall[overall.method.eq('source1_specific')]
        later = selected[selected.period.str.startswith('2022')].sort_values('period')
        passes = later.precision.ge(.3)&later.recall.ge(.6)
        two_pass = bool((passes.to_numpy()[:-1]&passes.to_numpy()[1:]).any())
        write('decision.json',dict(two_consecutive_quarters_pass=two_pass,course_targets=dict(precision=.3,recall=.6),
            research_only=True,source_scope='Source1 historical grades2/4',independent_confirmation=False))
        (OUT/'report.txt').write_text('\n'.join(['Source1二级与四级专用模型对照','',
            '单来源、仅二级/四级，训练窗口2020Oct–2021Sep，权重2、274轮、B28特征固定，10月校准、11月确定阈值。',
            '来源为样本资格限定；预测特征不包含Source。匿名来源的实际供应商与版本映射仍缺证据。',
            'existing_A2保留既有评分并在相同11月Source1样本重新确定60%召回阈值；existing_original_threshold另保留原阈值。',
            '所有阈值在评价12月与2022/2023之前锁定，各方法使用相同评价行。既有事件组清除与天气筛选边界沿用。',
            '月度原始/清洗/天气等级分布见monthly_label_audit.csv。训练/校准/阈值/评价样本见cohorts.json。',
            '所有年份均曾被查看，本次为探索性来源限定研究。训练范围和目标改变，不单独识别其各自因果贡献。','',
            overall.round(5).to_string(index=False),'','同提示量比较',pd.DataFrame(matched).round(5).to_string(index=False),'',
            f'2022两个连续季度同时达到精确率30%、召回60%目标={two_pass}。',
            '固定100条核实见fixed100_reviews.csv，其中day为空为季度前100，有day为各当地日的前100。离线排序未考虑接报时序与辖区能力。',
            'optimistic_thresholds.csv使用评价标签寻找召回60%时的最佳精确率，只作事后诊断，不用于运行阈值。',
            '分州与周重采样区间分别见scores.csv和week_intervals.csv。30%/60%为课程目标建议。',
            '若仍持续误报，应优先核查Source1等级含义、首报可得性，补充占道、封闭车道及车辆可移动字段，再评价增量。',
            '复现 python severity_source1.py，已完成运行保留。模型中保存天气/编码器/校准器，阈值与来源范围见lock.json。']),encoding='utf-8')
        reloaded = joblib.load(path)
        np.testing.assert_allclose(score_bundle(reloaded,rows.iloc[:25]),methods['source1_specific'][:25],atol=1e-12)
        assert sha256(OUT/'lock.json')==lock_hash
        assert sha256(Path(__file__))==protocol['code_sha256']
        assert all(sha256(ROOT/p)==digest for p,digest in protocol['inputs'].items())
        write('verification.json',dict(inputs_unchanged=True,model_and_thresholds_locked=True,source_not_feature=True,
            same_evaluation_ids=True,candidate_event_overlap=0,reload_probability_parity=True,exploratory=True))
        print(selected.to_string(index=False))


    def command():
        main()

    _register('severity_source1',locals())

def _load_operational():
    __file__ = SOURCE_FILE
    __doc__ = 'Continuous verification-queue sensitivity and timestamped first-report intake audit.'
    """Continuous verification-queue sensitivity and timestamped first-report intake audit."""
    from severity import ROOT, source_path
    import argparse
    import json
    from pathlib import Path
    import numpy as np
    import pandas as pd
    from severity_followup import queue_metric
    from severity_queue_replay import simulate, timestamps
    from severity_retrain import DATA
    from severity_stage234 import ROOT, sha256
    from severity_workflow import cleaned_rows
    OUT = ROOT/'Analysis/severity_operational'
    SOURCE = ROOT/'Analysis/severity_source1'
    SIMPLE = ROOT/'Analysis/severity_simplification'
    def write(name, value):
        (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,
            default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')
    def validate_first_report(record):
        """Return actionable issues while preserving explicit unknown incident states."""
        required = ['provider','schema_version','incident_id','snapshot_id','first_received_at',
            'snapshot_received_at','prediction_at','target_grade','target_published_at','label_definition_version',
            'blocked_lanes','total_lanes','road_closed','vehicle_movable']
        issues = [f'missing {key}' for key in required if key not in record or record[key] is None or record[key]=='']
        if issues:
            return issues
        times = {}
        for key in ['first_received_at','snapshot_received_at','prediction_at','target_published_at']:
            try:
                value = pd.Timestamp(record[key])
                if pd.isna(value) or value.tzinfo is None:
                    raise ValueError('UTC offset required')
                times[key] = value.tz_convert('UTC')
            except (ValueError,TypeError):
                issues.append(f'invalid timestamp or missing UTC offset {key}')
        if len(times)==4:
            if times['first_received_at']>times['snapshot_received_at']:
                issues.append('snapshot predates first receipt')
            if times['snapshot_received_at']>times['prediction_at']:
                issues.append('input snapshot received after prediction')
            if times['target_published_at']<times['first_received_at']:
                issues.append('target published before first receipt, verify target provenance')
        for key,minimum in [('blocked_lanes',0),('total_lanes',1)]:
            value = record[key]
            if value!='unknown' and (isinstance(value,bool) or not isinstance(value,int) or value<minimum):
                issues.append(f'invalid {key}, use integer or unknown')
        blocked,total = record['blocked_lanes'],record['total_lanes']
        if type(blocked) is int and type(total) is int and blocked>total:
            issues.append('blocked lanes exceed total lanes')
        if record['road_closed'] not in ['yes','no','unknown']:
            issues.append('invalid road_closed')
        if record['vehicle_movable'] not in ['all','some','none','unknown']:
            issues.append('invalid vehicle_movable')
        if type(record['target_grade']) is not int or record['target_grade'] not in [2,4]:
            issues.append('target_grade must be2 or4 for this comparison')
        return issues
    def audit_file(path):
        records = [json.loads(line) for line in Path(path).read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        results = []
        seen = set()
        for number,record in enumerate(records,1):
            issues = validate_first_report(record)
            identity = tuple(str(record.get(key,'')) for key in ['provider','schema_version','incident_id','snapshot_id'])
            if identity in seen:
                issues.append('duplicate provider/event/snapshot identity')
            seen.add(identity)
            results.append(dict(line=number,incident_id=record.get('incident_id'),issues=issues))
        print(json.dumps(dict(records=len(records),valid=sum(not r['issues'] for r in results),results=results),ensure_ascii=False,indent=2))
    def main():
        OUT.mkdir(exist_ok=True)
        if (OUT/'protocol.json').exists():
            raise FileExistsError('Preserve existing operational experiment')
        inputs = [SOURCE/'evaluation_rows.csv.gz',SOURCE/'predictions.npz',SIMPLE/'predictions.npz',DATA,source_path('severity_workflow.py')]
        hashes = {str(p.relative_to(ROOT)):sha256(p) for p in inputs}
        write('protocol.json',dict(code_sha256=sha256(Path(__file__)),inputs=hashes,
            period='2021Dec01 through2023Mar31, continuous across local shifts and quarter boundaries, December provides warmup',
            policies=['fifo','historical','current','simplified'],service_minutes=[5,15,30],
            assumptions='One hypothetical reviewer continuously available per state/county/timezone; nonpreemptive; no travel; empty initial queue; backlog persists; fixed capacity, local Apr01 endpoint',
            evaluation='Previously frozen scores and weather-eligible Source1 grade2/4 rows only; no retraining; no actual arrival/personnel data; start_time arrival proxy',
            metrics='Metrics grouped by arrival quarter, followup allowed until local Apr01; relative waits rounded1e-8min; paired earlier/later and unfinished',
            status='Exploratory sensitivity check, incomplete eligible subset, supports no actual staffing estimate'))
        rows = pd.read_csv(SOURCE/'evaluation_rows.csv.gz',parse_dates=['start_time'])
        with np.load(SOURCE/'predictions.npz') as old,np.load(SIMPLE/'predictions.npz') as new:
            np.testing.assert_array_equal(rows.base_row,old['base_row'])
            np.testing.assert_array_equal(rows.base_row,new['base_row'])
            rows['grade'] = old['true']
            rows['current'] = old['source1_specific']
            rows['historical'] = old['historical']
            rows['simplified'] = new['simplified']
        rows = rows.merge(cleaned_rows(rows.base_row,['timezone'],300000),on='base_row',validate='one_to_one')
        utc = timestamps(rows)
        invalid = int(utc.isna().sum())
        rows['utc'] = utc
        rows = rows[utc.notna()].reset_index(drop=True)
        epoch = pd.Timestamp('2021-12-01',tz='UTC')
        rows['arrival'] = (rows.utc-epoch).dt.total_seconds()/60
        completions = {(minutes,policy):np.full(len(rows),np.nan) for minutes in [5,15,30]
            for policy in ['fifo','historical','current','simplified']}
        stops = np.empty(len(rows))
        county_results = []
        for (state,county,zone),g in rows.groupby(['state','county','timezone']):
            stop = (pd.Timestamp('2023-04-01').tz_localize(zone).tz_convert('UTC')-epoch).total_seconds()/60
            stops[g.index] = stop
            for minutes in [5,15,30]:
                counts = []
                for policy in ['fifo','historical','current','simplified']:
                    priority = np.zeros(len(g)) if policy=='fifo' else g[policy].to_numpy()
                    completed,pending,contested = simulate(g.arrival.to_numpy(),priority,g.base_row.to_numpy(),minutes,stop)
                    assert (completed[np.isfinite(completed)]>=g.arrival.to_numpy()[np.isfinite(completed)]+minutes-1e-8).all()
                    completions[minutes,policy][g.index] = completed
                    counts.append(int(np.isfinite(completed).sum()))
                    county_results.append(dict(state=state,county=county,timezone=zone,service_minutes=minutes,
                        policy=policy,n=len(g),completed=counts[-1],peak_pending=pending,contested=contested))
                assert len(set(counts))==1
        rows['stop'] = stops
        scores,changes = [],[]
        for period,g in rows.groupby('period',sort=True):
            positions = g.index.to_numpy()
            saved = {'base_row':g.base_row.to_numpy(),'grade':g.grade.to_numpy(),'arrival':g.arrival.to_numpy(),'stop':g.stop.to_numpy()}
            for minutes in [5,15,30]:
                fifo = completions[minutes,'fifo'][positions]
                four = g.grade.eq(4).to_numpy()
                for policy in ['fifo','historical','current','simplified']:
                    completion = completions[minutes,policy][positions]
                    scores.append(dict(period=period,service_minutes=minutes,policy=policy,**queue_metric(g.assign(completion=completion))))
                    saved[f'{minutes}_{policy}'] = completion
                    if policy!='fifo':
                        changes.append(dict(period=period,service_minutes=minutes,policy=policy,
                            earlier=int((four&(completion<fifo)).sum()),later=int((four&(completion>fifo)).sum()),
                            rescued=int((four&~np.isfinite(fifo)&np.isfinite(completion)).sum()),
                            displaced=int((four&np.isfinite(fifo)&~np.isfinite(completion)).sum())))
            np.savez_compressed(OUT/f'{period}_completion.npz',**saved)
            print('Continuous replay',period,flush=True)
        pd.DataFrame(scores).to_csv(OUT/'scores.csv',index=False)
        pd.DataFrame(changes).to_csv(OUT/'paired_changes.csv',index=False)
        pd.DataFrame(county_results).to_csv(OUT/'county_capacity.csv',index=False)
        write('cohort.json',dict(n=len(rows),invalid_clock=invalid,jurisdictions=rows.groupby(['state','county','timezone']).ngroups))
        assert all(sha256(ROOT/k)==v for k,v in hashes.items())
        assert sha256(Path(__file__))==json.loads((OUT/'protocol.json').read_text())['code_sha256']
        write('verification.json',dict(inputs_unchanged=True,code_hash_matches=True,identical_arrivals=True,
            same_total_capacity=True,backlog_retained_across_shifts=True,backlog_retained_across_quarters=True,
            independent_evaluation=False,real_staffing=False))


    def command():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--audit-first-reports', metavar='JSONL')
        args = parser.parse_args()
        audit_file(args.audit_first_reports) if args.audit_first_reports else main()

    _register('severity_operational',locals())

def _load_simplification():
    __file__ = SOURCE_FILE
    __doc__ = 'Controlled weight comparison and one frozen simpler-model follow-up.'
    """Controlled weight comparison and one frozen simpler-model follow-up."""
    from severity import ROOT, source_path
    import gc
    import json
    import warnings
    from pathlib import Path
    import joblib
    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    from sklearn.exceptions import ConvergenceWarning
    from severity_binary import choose_threshold, metrics
    from severity_retrain import fit_inputs, encode
    from severity_final_holdout import COLUMNS
    from severity_source1 import score_bundle, matched_metrics
    from severity_followup import queue_metric
    from severity_queue_replay import simulate
    from severity_stage234 import ROOT, sha256
    from severity_workflow import cached_history, cleaned_rows, rolling_roles, linear_model, calibrated_bundle
    OUT = ROOT/'Analysis/severity_simplification'
    SOURCE = ROOT/'Analysis/severity_source1'
    FOLLOWUP = ROOT/'Analysis/severity_followup'
    def write(name, value):
        (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False,
            default=lambda x: x.item() if isinstance(x,np.generic) else str(x)), encoding='utf-8')
    def make_model(family, weight, encoder):
        if family=='logistic':
            return linear_model(encoder,class_weight={0:1,1:weight})
        params = json.loads((SOURCE/'protocol.json').read_text())['params']
        params['scale_pos_weight'] = weight
        if family=='shallow':
            params.update(num_leaves=15,n_estimators=150)
        return lgb.LGBMClassifier(**params)
    def fit_model(model, x, rows, family, encoder):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',ConvergenceWarning)
            if family=='logistic':
                model.fit(x,rows.severity.eq(4).astype(int))
            else:
                model.fit(x,rows.severity.eq(4).astype(int),categorical_feature=encoder.categorical)
        assert not any(isinstance(w.message,ConvergenceWarning) for w in caught)
    def rolling(history):
        saved = pd.read_csv(FOLLOWUP/'model_scores.csv')
        saved = saved[saved.model.isin(['logistic','shallow','current'])].copy()
        saved['weight'] = saved.model.map({'logistic':1,'shallow':2,'current':2})
        saved['family'] = saved.model
        saved['candidate'] = saved.family+'_w'+saved.weight.astype(str)
        saved['reused'] = True
        results = saved.to_dict('records')
        for month in ['2021-04','2021-07','2021-10']:
            roles = rolling_roles(history,month)
            train,threshold_rows,evaluation = (roles[name] for name in ['train','threshold','evaluation'])
            weather,encoder = fit_inputs(train)
            xs = {role:encode(rows,weather,encoder) for role,rows in roles.items()}
            for family,weight in [('logistic',2),('shallow',1),('current',1)]:
                model = make_model(family,weight,encoder)
                fit_model(model,xs['train'],train,family,encoder)
                probabilities = {role:model.predict_proba(x)[:,1] for role,x in xs.items()}
                threshold = choose_threshold(threshold_rows.severity.eq(4),probabilities['threshold'])
                for role,rows in roles.items():
                    p = probabilities[role]
                    oracle = choose_threshold(rows.severity.eq(4),p)
                    results.append(dict(fold=month,family=family,weight=weight,candidate=f'{family}_w{weight}',
                        role=role,threshold=threshold,reused=False,
                        diagnostic_precision60=metrics(rows,p,oracle)['precision'],**metrics(rows,p,threshold)))
                print('Controlled comparison',month,family,weight,flush=True)
            del xs,model,weather,encoder
            gc.collect()
        table = pd.DataFrame(results)
        table.to_csv(OUT/'rolling_scores.csv',index=False)
        selection = table[table.role.eq('evaluation')].groupby(['candidate','family','weight'],as_index=False).agg(
            mean_ap=('ap','mean'),mean_precision=('precision','mean'),mean_recall=('recall','mean'),
            mean_precision60=('diagnostic_precision60','mean'))
        selection = selection.sort_values(['mean_ap','mean_precision60','candidate'],ascending=[False,False,True])
        selection.to_csv(OUT/'development_selection.csv',index=False)
        return selection.iloc[0]
    def queue_check(rows, probabilities):
        old = pd.read_csv(FOLLOWUP/'2023Q1_queue.csv.gz')
        fifo = old[old.service_minutes.eq(15)&old.policy.eq('fifo')].copy()
        meta = rows.set_index('base_row').loc[fifo.base_row]
        fifo['state'] = meta.state.to_numpy()
        fifo['county'] = meta.county.to_numpy()
        fifo['timezone'] = meta.timezone.to_numpy()
        fifo['shift'] = meta.start_time.dt.floor('8h').to_numpy()
        mapping = pd.Series(probabilities,index=rows.base_row)
        fifo['priority'] = mapping.loc[fifo.base_row].to_numpy()
        completion = np.full(len(fifo),np.nan)
        fifo = fifo.reset_index(drop=True)
        for _,g in fifo.groupby(['state','county','timezone','shift']):
            assert g.stop.nunique()==1
            result,_,_ = simulate(g.arrival.to_numpy(),g.priority.to_numpy(),g.base_row.to_numpy(),15,float(g.stop.iloc[0]))
            assert np.isfinite(result).sum()==g.completion.notna().sum()
            completion[g.index] = result
        selected = fifo.assign(completion=completion)
        selected[['base_row','arrival','stop','completion','grade']].to_csv(OUT/'2023Q1_queue.csv.gz',index=False)
        baselines = pd.read_csv(FOLLOWUP/'queue_scores.csv')
        baselines = baselines[baselines.period.eq('2023Q1')&baselines.service_minutes.eq(15)]
        pd.concat([baselines,pd.DataFrame([dict(period='2023Q1',service_minutes=15,policy='simplified',**queue_metric(selected))])]).to_csv(OUT/'queue_scores.csv',index=False)
        four = fifo.grade.eq(4).to_numpy()
        write('queue_changes.json',dict(earlier=int((four&(completion<fifo.completion)).sum()),
            later=int((four&(completion>fifo.completion)).sum()),
            rescued=int((four&fifo.completion.isna()&np.isfinite(completion)).sum()),
            displaced=int((four&fifo.completion.notna()&~np.isfinite(completion)).sum())))
    def main():
        OUT.mkdir(exist_ok=True)
        if (OUT/'protocol.json').exists():
            raise FileExistsError('Preserve completed or interrupted experiment')
        source_protocol = json.loads((SOURCE/'protocol.json').read_text())
        inputs = {**source_protocol['inputs'],str((FOLLOWUP/'model_scores.csv').relative_to(ROOT)):sha256(FOLLOWUP/'model_scores.csv'),
            str((SOURCE/'model.joblib').relative_to(ROOT)):sha256(SOURCE/'model.joblib'),
            'severity_workflow.py':sha256(source_path('severity_workflow.py'))}
        write('protocol.json',dict(code_sha256=sha256(Path(__file__)),inputs=inputs,
            comparison='Same Source1 grade2/4 rows, frozen B28 and Apr/Jul/Oct threshold folds; logistic/shallow/current each weight1 and2',
            reuse='Reuse previous identical logistic weight1 and tree weight2 scores; train missing3 per fold, nine new fits',
            selection='Highest unweighted mean AP across three next-month evaluation folds, tie mean diagnostic precision60 then candidate name; exploratory, previously viewed labels',
            final='Fresh train_A model and preprocessing, October sigmoid calibration, November raw/sigmoid choose both LL/Brier improved then threshold recall60 rule; lock before December and2022/2023 evaluation',
            queue='2023Q1 only, same saved county/local8h shifts, arrivals and15min capacity as prior replay, start-time arrival proxy and incomplete source/weather subset',
            status='No independent untouched test; source mapping and first snapshots unavailable; research only'))
        roles = pd.read_csv(ROOT/'Analysis/severity_binary/roles.csv.gz',usecols=['base_row','role','event_group'])
        history = cached_history()
        history = history[history.source.str.upper().eq('SOURCE1')&history.severity.isin([2,4])]
        history = history.merge(roles[roles.role.isin(['train_A','calibration','threshold','selection'])],on='base_row',validate='one_to_one')
        chosen = rolling(history)
        train = history[history.role.eq('train_A')].copy()
        october = history[history.role.eq('calibration')].copy()
        november = history[history.role.eq('threshold')].copy()
        weather,encoder = fit_inputs(train)
        model = make_model(chosen.family,int(chosen.weight),encoder)
        fit_model(model,encode(train,weather,encoder),train,chosen.family,encoder)
        bundle = calibrated_bundle(model,weather,encoder,october,november)
        version = bundle['probability_version']
        threshold = choose_threshold(november.severity.eq(4),score_bundle(bundle,november))
        bundle['threshold'] = threshold
        joblib.dump(bundle,OUT/'model.joblib',compress=3)
        bundle = joblib.load(OUT/'model.joblib')
        lock = dict(candidate=chosen.candidate,threshold=threshold,probability_version=version,
            model_sha256=sha256(OUT/'model.joblib'),protocol_sha256=sha256(OUT/'protocol.json'),research_only=True)
        write('selection_lock.json',lock)
        lock_hash = sha256(OUT/'selection_lock.json')
        print('Locked candidate',lock,flush=True)
        ids = pd.read_csv(SOURCE/'evaluation_rows.csv.gz')
        wanted = set(ids.loc[~ids.period.eq('2021Dec'),'base_row'])
        later = cleaned_rows(wanted,list(dict.fromkeys([*COLUMNS,'severity','source'])))
        later['start_time'] = pd.to_datetime(later.start_time,format='mixed')
        rows = pd.concat([history[history.role.eq('selection')],later],ignore_index=True).set_index('base_row').loc[ids.base_row].reset_index()
        rows['period'] = ids.period.to_numpy()
        for column in ['state','county']:
            rows[column] = rows[column].astype('string').str.strip().str.upper().fillna('UNKNOWN')
        with np.load(SOURCE/'predictions.npz') as previous:
            np.testing.assert_array_equal(rows.base_row,previous['base_row'])
            np.testing.assert_array_equal(rows.severity,previous['true'])
            old_p = previous['source1_specific']
            historical_p = previous['historical']
        p = score_bundle(bundle,rows)
        np.testing.assert_allclose(p[:5],score_bundle(bundle,rows.iloc[:5]),rtol=0,atol=1e-12)
        np.savez_compressed(OUT/'predictions.npz',base_row=rows.base_row.to_numpy(),true=rows.severity.to_numpy(),simplified=p)
        old_threshold = json.loads((SOURCE/'lock.json').read_text())['thresholds']['source1_specific']
        scores,matched = [],[]
        for period,g in rows.groupby('period',sort=True):
            positions = g.index.to_numpy()
            count = int((p[positions]>=threshold).sum())
            for name,prob,t in [('simplified',p[positions],threshold),('current',old_p[positions],old_threshold)]:
                scores.append(dict(period=period,method=name,**metrics(g,prob,t)))
                matched.append(dict(period=period,method=name,**matched_metrics(g,prob,count)))
            matched.append(dict(period=period,method='historical',**matched_metrics(g,historical_p[positions],count)))
        pd.DataFrame(scores).to_csv(OUT/'scores.csv',index=False)
        pd.DataFrame(matched).to_csv(OUT/'matched_alerts.csv',index=False)
        queue_check(rows,p)
        assert sha256(OUT/'selection_lock.json')==lock_hash
        assert all(sha256(ROOT/k)==v for k,v in inputs.items())
        assert sha256(Path(__file__))==json.loads((OUT/'protocol.json').read_text())['code_sha256']
        write('verification.json',dict(inputs_unchanged=True,code_hash_matches=True,selection_locked=True,
            same_evaluation_rows=True,batch_independent=True,queue_capacity_equal=True,reloaded_model_used=True))
        print(pd.DataFrame(scores).to_string(index=False),flush=True)


    def command():
        main()

    _register('severity_simplification',locals())

SOURCE_FILE = str(Path(__file__).resolve())

_load_probability()
_load_stage234()
_load_calibration()
_load_class1()
_load_facilities()
_load_geo_ablation()
_load_queue_replay()
_load_rolling()
_load_runtime()
_load_local_service()
_load_priority123()
_load_queue_choice_audit()
_load_research_b()
_load_conflict_probability()
_load_diagnostic12()
_load_source_audit()
_load_feature_comparison()
_load_source_probability()
_load_drift_audit()
_load_protected_decision()
_load_separated_evaluation()
_load_final_holdout()
_load_gated_decision()
_load_region_audit()
_load_retrain()
_load_binary()
_load_workflow()
_load_followup()
_load_source1()
_load_operational()
_load_simplification()
