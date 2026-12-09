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


if __name__ == "__main__":
    raise SystemExit('Run: python -c "import severity_stage234 as s; s.main()"')
