"""Describe severity/duration association using the current preparation rules.

Reads the common cleaned table rather than joining task exports by row number.
Does not fit models or change the existing data files.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr

from prepare_model import WEATHER_COLUMNS, filter_weather_missing, weather_lag
from weather_processing import cross_boundary_to_train

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Analysis" / "severity_duration"


def summarize(frame, keys):
    grouped = frame.groupby(keys, observed=True)["duration_min"]
    result = grouped.agg(n="size", mean_min="mean", median_min="median")
    result["q25_min"] = grouped.quantile(.25)
    result["q75_min"] = grouped.quantile(.75)
    result["p90_min"] = grouped.quantile(.90)
    result["over_180min_pct"] = frame.assign(long=frame.duration_min.gt(180)).groupby(
        keys, observed=True)["long"].mean() * 100
    return result.reset_index()


def correlation(frame):
    if len(frame) < 2 or frame.severity.nunique() < 2 or frame.duration_min.nunique() < 2:
        return None
    return float(spearmanr(frame.severity, frame.duration_min).statistic)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    columns = ["source", "severity", "duration_min", "split", "start_time", "end_time",
               "weather_timestamp", *WEATHER_COLUMNS]
    parts = []
    severity_counts = pd.Series(dtype="int64")
    retained = 0
    invalid_duration = 0
    for index, chunk in enumerate(pd.read_csv(ROOT / "Data_Preparation/03_Cleaned_Data.csv",
                                              usecols=columns, chunksize=300_000)):
        chunk, _ = cross_boundary_to_train(chunk)
        chunk = chunk.loc[weather_lag(chunk).between(0, 30)].copy()
        chunk, _ = filter_weather_missing(chunk)
        chunk = chunk.loc[chunk.severity.isin([1, 2, 3, 4])].copy()
        retained += len(chunk)
        severity_counts = severity_counts.add(chunk.severity.value_counts(), fill_value=0)
        valid = chunk.duration_min.between(0, 1440)
        invalid_duration += int((~valid).sum())
        data = chunk.loc[valid, ["source", "severity", "duration_min", "split"]].copy()
        data["year"] = chunk.loc[valid, "start_time"].str[:4].astype("int16")
        data["severity"] = data.severity.astype("int8")
        for col in ["source", "split"]:
            data[col] = data[col].astype("category")
        parts.append(data)
        if index % 5 == 0:
            print(f"Read {(index + 1) * 300_000:,} rows (last chunk may be shorter)", flush=True)
    frame = pd.concat(parts, ignore_index=True)
    train = frame.loc[frame.split.eq("train")]
    summary = summarize(frame, ["severity"])
    train_summary = summarize(train, ["severity"])
    summary.to_csv(OUT / "overall_by_severity.csv", index=False)
    train_summary.to_csv(OUT / "train_by_severity.csv", index=False)
    summarize(frame, ["split", "severity"]).to_csv(OUT / "by_split_severity.csv", index=False)
    summarize(frame, ["source", "year", "severity"]).to_csv(
        OUT / "by_source_year_severity.csv", index=False)
    strata = []
    for (source, year), group in train.groupby(["source", "year"], observed=True):
        strata.append({"source": source, "year": int(year), "n": len(group),
                       "spearman_rho": correlation(group)})
    pd.DataFrame(strata).to_csv(OUT / "train_correlations_by_source_year.csv", index=False)
    # Exact export counts guard against silently describing a different retained cohort.
    actual_counts = pd.Series(dtype="int64")
    for chunk in pd.read_csv(ROOT / "Data_Preparation/08_Severity_Data.csv",
                             usecols=["severity"], chunksize=300_000):
        actual_counts = actual_counts.add(chunk.severity.value_counts(), fill_value=0)
    matches = severity_counts.sort_index().equals(actual_counts.sort_index())
    if not matches:
        raise RuntimeError("Reconstructed severity counts differ from the current task export")
    metrics = {
        "scope": "Current model cohort: prior weather 0-30 min; at most one missing weather field",
        "duration_scope": "Existing cleaning rule retains durations from 0 to 1440 minutes; not raw full data",
        "severity_export_count_matches": matches,
        "severity_rows": retained, "paired_rows": len(frame),
        "invalid_duration_excluded": invalid_duration,
        "paired_train_rows": len(train),
        "spearman_train": correlation(train),
        "spearman_all_descriptive_only": correlation(frame),
        "split_correlations_descriptive_only": {
            str(k): correlation(g) for k, g in frame.groupby("split", observed=True)},
        "note": "Association is descriptive, not causal; held-out summaries must not guide tuning."
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, table, title in zip(axes, [train_summary, summary], ["Training data", "All splits (descriptive)"]):
        stats = [{"label": str(int(row.severity)), "med": row.median_min,
                  "q1": row.q25_min, "q3": row.q75_min,
                  "whislo": row.q25_min, "whishi": row.q75_min, "fliers": []}
                 for row in table.itertuples()]
        ax.bxp(stats, showfliers=False, showcaps=False, patch_artist=True,
               boxprops={"facecolor": "#9ccce5"}, medianprops={"color": "#143d59", "linewidth": 2})
        ax.set(title=title, xlabel="Traffic impact severity")
        ax.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("Duration (minutes)")
    fig.suptitle("Duration by severity: median and middle 50%")
    fig.tight_layout()
    fig.savefig(OUT / "severity_duration.png", dpi=160)
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    print("TRAIN\n" + train_summary.round(3).to_string(index=False), flush=True)
    print("ALL\n" + summary.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
