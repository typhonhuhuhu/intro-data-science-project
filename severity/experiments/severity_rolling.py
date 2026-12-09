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


if __name__ == "__main__":
    raise SystemExit('Run: python -u -c "import severity_rolling as s; s.main()"')
