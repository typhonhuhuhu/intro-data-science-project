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


if __name__ == "__main__":
    raise SystemExit('Run: python -u -c "import severity_class1 as s; s.main()"')
