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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze","evaluate"])
    {"freeze": freeze, "evaluate": evaluate}[parser.parse_args().action]()
