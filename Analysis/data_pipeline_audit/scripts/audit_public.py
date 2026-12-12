"""Stream the public tables and reconstruct their identities and selection denominators."""
from collections import Counter, defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "tables"
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
from prepare_model import WEATHER_COLUMNS, WINDOW_CANDIDATES, normalize_zipcode, weather_lag
from weather_processing import NUMERIC_WEATHER

DATA = ROOT / "Data_Preparation"
ANALYSIS = ROOT / "Analysis"
SPLITS = ("train", "val", "test")
CUTOFFS = ("2021-01-01", "2022-01-01")
COHORTS = ("A_clean", "B_weather", "C_severity", "D_duration", "E_logistic_actual", "F_utc_proxy")
NUMERIC = set(NUMERIC_WEATHER) | {"duration_min", "severity", "start_lat", "start_lng"}
MISSING = "(缺失)"
HIST_BINS = [-np.inf, 0, 15, 30, 60, 75, 90, 105, 119, 120, 121, 135, 180, 360, 720,
             1440, 2880, 4320, 10080, 43200, np.inf]


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def count(frame, keys, target):
    target.update(frame.groupby(keys, dropna=False, observed=True).size().to_dict())


def equal(left, right, numerical=False):
    if numerical:
        return np.isclose(pd.to_numeric(left, errors="coerce"), pd.to_numeric(right, errors="coerce"),
                          atol=1e-11, rtol=1e-13, equal_nan=True)
    return left.astype("string").fillna(MISSING).to_numpy() == right.astype("string").fillna(MISSING).to_numpy()


def to_utc(series, zones):
    """Sensitivity only: IANA localization with ambiguous/nonexistent timestamps removed."""
    result = pd.Series(pd.NaT, index=series.index, dtype="datetime64[us, UTC]")
    for zone, indices in zones.dropna().groupby(zones.dropna()).groups.items():
        try:
            local = series.loc[indices].dt.tz_localize(zone, ambiguous="NaT", nonexistent="NaT")
        except (KeyError, ValueError):
            continue
        result.loc[indices] = local.dt.tz_convert("UTC").dt.as_unit("us")
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    binary = pd.read_csv(ANALYSIS / "severity_binary/roles.csv.gz", usecols=["base_row", "role", "source", "severity"])
    fit_ids = binary.loc[binary.role.isin(["train_A", "calibration", "threshold"])
                         & binary.source.str.upper().eq("SOURCE1") & binary.severity.isin([2, 4]), "base_row"]
    with np.load(ANALYSIS / "severity_simplification/predictions.npz") as artifact:
        score_ids = artifact["base_row"]
    assert fit_ids.is_unique and len(np.unique(score_ids)) == len(score_ids)
    assert not np.intersect1d(fit_ids, score_ids).size
    logistic_ids = np.union1d(fit_ids, score_ids)
    paths = {"severity": DATA / "08_Severity_Data.csv", "duration_min": DATA / "08_Duration_Data.csv"}
    cols = {task: list(pd.read_csv(path, nrows=0)) for task, path in paths.items()}
    assert cols["severity"][:-1] == cols["duration_min"][:-1]
    readers = {task: pd.read_csv(path, dtype=str, iterator=True) for task, path in paths.items()}
    stats, nulls, overlap, independent, crossings = Counter(), Counter(), Counter(), Counter(), Counter()
    fills, windows, split_counts, bias = Counter(), Counter(), Counter(), Counter()
    hist, anomalies, anomaly_exact, caps, proxy_splits = Counter(), Counter(), Counter(), Counter(), Counter()
    moments = defaultdict(lambda: [0, 0., 0.])
    diffs = defaultdict(Counter)
    maps = defaultdict(list)
    grouping = []
    sensitivity = Counter()
    with ExitStack() as stack:
        cross_file = stack.enter_context((OUT / "boundary_rows.csv").open("w", encoding="utf-8-sig", newline=""))
        duration_file = stack.enter_context((OUT / "severity_only_rows.csv").open("w", encoding="utf-8-sig", newline=""))
        utc_file = stack.enter_context((OUT / "utc_proxy_test_delta.csv").open("w", encoding="utf-8-sig", newline=""))
        headers = {}
        for batch, f in enumerate(pd.read_csv(DATA / "03_Cleaned_Data.csv", dtype={"zipcode": "string"},
                                              usecols=lambda name: name != "description",
                                              chunksize=300_000, low_memory=False), 1):
            start = pd.to_datetime(f.start_time, format="mixed")
            end = pd.to_datetime(f.end_time, format="mixed")
            weather = pd.to_datetime(f.weather_timestamp, format="mixed")
            year = start.dt.year
            duration = (end - start).dt.total_seconds() / 60
            lag = weather_lag(f)
            n_missing = f[list(WEATHER_COLUMNS)].isna().sum(axis=1)
            m = {"lag_missing": lag.isna(), "lag_future": lag.lt(0), "lag_stale": lag.gt(30),
                 "weather_multimissing": n_missing.ge(2), "severity_invalid": ~f.severity.isin([1, 2, 3, 4]),
                 "duration_invalid": ~f.duration_min.between(0, 1440)}
            for label, flag in m.items():
                independent[label] += int(flag.sum())
            bits = np.zeros(len(f), dtype="uint8")
            for bit, flag in enumerate(m.values()):
                bits |= flag.to_numpy(dtype="uint8") << bit
            for key, value in enumerate(np.bincount(bits, minlength=64)):
                if value:
                    overlap[key] += int(value)
            s0 = f.split.copy()
            assert np.array_equal(np.select([year.le(2020), year.eq(2021), year.ge(2022)], SPLITS, default="unknown"), s0)
            a, b = [start.lt(cut) & end.ge(cut) for cut in CUTOFFS]
            cross = a | b
            f.loc[cross, "split"] = "train"
            for original, idx in f.groupby(s0).groups.items():
                lag1 = lag.loc[idx]
                windows[original, "total"] += len(idx)
                windows[original, "past"] += int(lag1.ge(0).sum())
                for w in WINDOW_CANDIDATES:
                    windows[original, str(w)] += int(lag1.between(0, w).sum())
            common = lag.between(0, 30)
            usable = common & ~m["weather_multimissing"]
            c = usable & ~m["severity_invalid"]
            d = usable & ~m["duration_invalid"]
            e = pd.Series(np.isin(f.index, logistic_ids), index=f.index)
            assert not (e & (~c | f.source.ne("Source1") | ~f.severity.isin([2, 4]))).any()
            original_zip = f.zipcode
            f["zipcode"] = normalize_zipcode(original_zip)
            stats["zipcode_invalid"] += int((usable & original_zip.notna() & f.zipcode.isna()).sum())
            stats["zipcode_changed"] += int((usable & original_zip.notna() & f.zipcode.notna() & original_zip.ne(f.zipcode)).sum())
            stats["A_clean"] += len(f)
            stats["B_weather"] += int(common.sum())
            stats["shared_weather_complete_enough"] += int(usable.sum())
            stats["C_severity"] += int(c.sum())
            stats["D_duration"] += int(d.sum())
            stats["E_logistic_actual"] += int(e.sum())
            stats["severity_only"] += int((c & ~d).sum())
            stats["duration_only"] += int((d & ~c).sum())
            stats["both"] += int((c & d).sum())
            stats["weather_multimissing_net"] += int((common & m["weather_multimissing"]).sum())
            stats["duration_invalid_net"] += int((usable & m["duration_invalid"]).sum())
            stats["severity_invalid_net"] += int((usable & m["severity_invalid"]).sum())
            stats["duration_missing_end"] += int(end.isna().sum())
            stats["zero_duration"] += int(duration.eq(0).sum())
            stats["negative_duration"] += int(duration.lt(0).sum())
            stats["kept_missing_any_pre_imputation"] += int((usable & n_missing.eq(1)).sum())

            for role, mask in {"before": pd.Series(True,index=f.index), "B_weather": common, "eligible": usable,
                               "severity": c, "duration": d}.items():
                count(f.loc[mask, ["split"]].assign(stage=role, original_split=s0.loc[mask]),
                      ["stage", "original_split", "split"], split_counts)
            for name, x in {"2021_only": a & ~b, "2022_only": b & ~a, "both": a & b}.items():
                for cohort, mask in {"clean": cross, "severity": c, "duration": d}.items():
                    count(f.loc[x & mask, ["split"]].assign(original_split=s0.loc[x & mask], cutoff=name, cohort=cohort),
                          ["cutoff", "cohort", "original_split", "split"], crossings)
            extra = f[["accident_id", "start_time", "end_time", "source", "severity", "state", "duration_min"]].copy()
            extra.insert(0, "base_row", f.index)
            extra = extra.assign(split_original=s0, split_public=f.split, weather_lag_min=lag, missing_weather=n_missing,
                                 cross_2021=a, cross_2022=b, public_severity=c, public_duration=d)
            for name, stream, mask in [("cross", cross_file, cross), ("duration_only", duration_file, c & ~d)]:
                extra.loc[mask].assign(unrounded_local_duration=duration.loc[mask]).to_csv(
                    stream, index=False, header=not headers.get(name))
                headers[name] = True

            for task, mask in [("severity", c), ("duration_min", d)]:
                expected = f.loc[mask]
                other = readers[task].get_chunk(len(expected)) if len(expected) else None
                if other is None:
                    continue
                if len(other) != len(expected):
                    raise ValueError(f"Unexpected public row count in {task} batch={batch}")
                for col in expected.columns.intersection(cols[task]):
                    check = equal(expected[col], other[col], col in NUMERIC)
                    if col in WEATHER_COLUMNS:
                        check |= expected[col].isna().to_numpy()
                    diffs[task][col] += int((~check).sum())
                diffs[task]["weather_missing_n"] += int((pd.to_numeric(other.weather_missing_n).to_numpy()
                                                        != n_missing.loc[mask].to_numpy()).sum())
                for field in WEATHER_COLUMNS:
                    marker = other[field + "_was_missing"].eq("1").to_numpy()
                    orig = expected[field].isna().to_numpy()
                    diffs[task][field + "_was_missing"] += int((orig != marker).sum())
                    diffs[task][field + "_fill_source_compatible"] += int((other[field + "_fill_source"].eq("observed").to_numpy() == orig).sum())
                    for method, value in other[field + "_fill_source"].value_counts(dropna=False).items():
                        fills[task, field, str(method)] += int(value)
                nulls.update({(task, field): int(n) for field, n in other.isna().sum().items()})
                maps[task].append(expected.index.to_numpy(dtype="int32"))
            grouping.append(f.loc[c, ["start_lat", "start_lng"]].assign(
                base_row=pd.Series(f.index, index=f.index), start_time=start, source=f.source, state=f.state, severity=f.severity))

            # F is an explicit sensitivity cohort on the public clean base, not final model membership.
            # Its test condition uses a UTC start without a right boundary inside the raw extract.
            eligible = f.start_lat.between(24, 50) & f.start_lng.between(-125, -66)
            utc_s, utc_e, utc_w = (to_utc(t, f.timezone) for t in (start, end, weather))
            utc_lag = (utc_s - utc_w).dt.total_seconds() / 60
            utc_duration = (utc_e - utc_s).dt.total_seconds() / 60
            strict_utc = eligible & utc_lag.between(0, 30) & n_missing.le(1) & utc_duration.between(0, 1440)
            utc_split = pd.Series("unused", index=f.index)
            for name, lo, hi in [("train_pool", "2016-01-01", "2021-01-01"),
                                 ("early_stop", "2021-01-01", "2021-07-01"),
                                 ("selection", "2021-07-01", "2022-01-01"),
                                 ("test", "2022-01-01", "2024-01-01")]:
                flag = strict_utc & utc_s.ge(pd.Timestamp(lo, tz="UTC")) & utc_s.lt(pd.Timestamp(hi, tz="UTC"))
                utc_split.loc[flag & utc_e.lt(pd.Timestamp(hi, tz="UTC"))] = name
                proxy_splits[name] += int((utc_split == name).sum())
                proxy_splits[name + "_cross_right"] += int((flag & utc_e.ge(pd.Timestamp(hi, tz="UTC"))).sum())
            ftp = utc_split.eq("test")
            pub_test = d & f.split.eq("test")
            utest = utc_s.ge(pd.Timestamp("2022-01-01", tz="UTC"))
            for label, flag in {
                "pub_test_missing_or_unlocalizable": pub_test & (utc_s.isna() | utc_e.isna() | utc_w.isna()),
                "pub_test_outside_bbox": pub_test & ~eligible,
                "pub_test_utc_duration_invalid": pub_test & ~utc_duration.between(0, 1440),
                "pub_test_utc_weather_invalid": pub_test & ~utc_lag.between(0, 30),
                "public_rules_local_to_utc_cutoff_only_add": d & ~pub_test & utest,
                "public_rules_local_to_utc_cutoff_only_remove": pub_test & utc_s.notna() & ~utest,
                "proxy_Aonly_public": pub_test & ~ftp, "proxy_Bonly_utc": ftp & ~pub_test,
                "proxy_intersect": pub_test & ftp, "proxy_union": pub_test | ftp,
            }.items():
                sensitivity[label] += int(flag.sum())
            delta = pub_test ^ ftp
            extra.assign(test_public=pub_test, test_utc_proxy=ftp, start_utc=utc_s,
                         end_utc=utc_e, duration_utc=utc_duration, weather_lag_utc=utc_lag,
                         coord_in_sensitivity_bbox=eligible).loc[delta].to_csv(
                             utc_file, index=False, header=not headers.get("utc"))
            headers["utc"] = True
            masks = dict(zip(COHORTS, [s0.notna(), common, c, d, e, utc_split.ne("unused")]))
            attributes = {"year": year, "month": start.dt.month, "hour": start.dt.hour, "source": f.source,
                          "state": f.state, "daylight": f.sunrise_sunset, "severity": f.severity,
                          "weather_condition": f.weather_condition, "weather_missing_n": n_missing,
                          "duration_bin": pd.cut(duration, HIST_BINS, right=True, include_lowest=True)}
            attributes.update({"missing_" + col: f[col].isna() for col in WEATHER_COLUMNS})
            data = pd.DataFrame({label: mask.to_numpy() for label, mask in masks.items()})
            for attr, values in attributes.items():
                data["level"] = values.astype("string").fillna(MISSING).to_numpy()
                for level, row in data.groupby("level", sort=False)[list(COHORTS)].sum().iterrows():
                    for label, n in row.items():
                        bias[attr, level, label] += int(n)
            for label, mask in masks.items():
                values = duration[mask & duration.between(0, 1440)].to_numpy()
                row = moments[label]
                row[0] += len(values)
                row[1] += float(values.sum())
                row[2] += float(np.square(values).sum())
                bins = np.r_[np.arange(0, 1440, 5), 1440., 1440.00001]
                for i, n in enumerate(np.histogram(values, bins=bins)[0]):
                    hist[label, float(bins[i]), float(bins[i+1])] += int(n)
            for limit in (360, 720, 1440, 2880, 4320, 10080, 43200):
                for label, mask in (("clean", s0.notna()), ("public_weather_eligible", usable)):
                    caps[label, limit, "valid"] += int((mask & duration.between(0, limit)).sum())
                    caps[label, limit, "above"] += int((mask & duration.gt(limit)).sum())
            tail = duration.gt(1440)
            dist = f.loc[tail, ["source", "severity"]].assign(year=year.loc[tail], public_weather=usable.loc[tail])
            count(dist, ["year", "source", "severity", "public_weather"], anomalies)
            count(pd.DataFrame({"minutes": duration[tail], "source": f.source[tail]}), ["minutes", "source"], anomaly_exact)
            print("public batch", batch, stats["A_clean"], stats["C_severity"], stats["D_duration"], flush=True)

    for task, reader in readers.items():
        residual = next(reader, None)
        if residual is not None and len(residual):
            raise ValueError(f"Unexpected trailing rows: {task}")
    def export(name, counter, columns):
        pd.DataFrame([(*key, value) for key, value in sorted(counter.items())],
                     columns=[*columns, "n"]).to_csv(OUT / name, index=False, encoding="utf-8-sig")
    export("crossing_summary.csv", crossings, ["cutoff", "cohort", "original_split", "public_split"])
    export("split_flow.csv", split_counts, ["stage", "original_split", "public_split"])
    export("weather_windows.csv", windows, ["split", "window"])
    export("weather_fill_methods.csv", fills, ["task", "field", "method"])
    export("public_file_nulls.csv", nulls, ["task", "field"])
    export("cohort_counts.csv", bias, ["dimension", "level", "cohort"])
    export("duration_histogram.csv", hist, ["cohort", "lo", "hi"])
    export("duration_upper_limits.csv", caps, ["cohort", "limit_minutes", "status"])
    export("long_duration_by_group.csv", anomalies, ["year", "source", "severity", "public_weather_eligible"])
    top = anomaly_exact.most_common(100)
    pd.DataFrame([(*k, v) for k, v in top], columns=["minutes", "source", "n"]).to_csv(OUT / "long_duration_top_exact.csv", index=False)
    pd.DataFrame([[key, n, *[bool(key & (1 << bit)) for bit in range(len(m))]] for key, n in sorted(overlap.items())],
                 columns=["mask", "n", *m]).to_csv(OUT / "condition_overlap.csv", index=False)
    assert next(w for w in WINDOW_CANDIDATES if windows["train", str(w)] / windows["train", "past"] >= .95) == 30
    summary = {"counts": dict(stats), "independent_conditions": dict(independent),
               "public_projection_mismatches": dict(diffs), "duration_0_1440_moments_n_sum_sumsq": moments,
               "utc_sensitivity_on_public_clean_base": dict(sensitivity), "utc_proxy_splits": dict(proxy_splits),
               "logistic_ids_fit_cal_threshold": len(fit_ids), "logistic_ids_scored": len(score_ids)}
    write_json(OUT / "public_replay.json", summary)
    assert all(value == 0 for counter in diffs.values() for value in counter.values()), diffs
    np.savez_compressed(OUT / "public_task_base_rows.npz", **{key: np.concatenate(value) for key, value in maps.items()})

    # Replay exact historical 24-hour single-linkage policy and compare with saved scored IDs.
    g = pd.concat(grouping, ignore_index=True)
    g = g.assign(lat=g.start_lat.round(3), lng=g.start_lng.round(3)).sort_values(["lat", "lng", "start_time", "base_row"])
    new = g.lat.ne(g.lat.shift()) | g.lng.ne(g.lng.shift()) | g.start_time.diff().gt(pd.Timedelta(hours=24))
    g["event_group"] = new.cumsum()
    assert not g[["start_time", "start_lat", "start_lng"]].duplicated().any()
    saved = pd.read_csv(ANALYSIS / "severity_final_holdout/rows.csv.gz", dtype={"state": "string", "source": "string"})
    h = g[g.start_time.ge("2022-01-01")].copy()
    h["linked_to_history"] = h.event_group.isin(g.loc[g.start_time.lt("2022-01-01"), "event_group"])
    prediction = np.load(ANALYSIS / "severity_final_holdout/predictions.npz")
    assert saved.base_row.is_unique and np.array_equal(saved.base_row, prediction["base_row"])
    assert np.array_equal(np.sort(h.loc[~h.linked_to_history, "base_row"]), np.sort(saved.base_row))
    linked = h.loc[h.linked_to_history].copy()
    witnesses = g[g.start_time.lt("2022-01-01") & g.event_group.isin(linked.event_group)]
    witnesses = witnesses.sort_values("start_time").groupby("event_group").tail(1)
    joined = linked.merge(witnesses[["event_group", "base_row", "start_time", "source"]], on="event_group",
                          suffixes=("", "_historical_witness"), validate="many_to_one")
    joined.to_csv(OUT / "holdout_12_rows.csv", index=False, encoding="utf-8-sig")
    write_json(OUT / "holdout_join.json", {"eligible": len(h), "scored": len(saved), "history_linked": len(linked),
                                           "scored_ids_match": True, "duplicate_event_keys_after_clean": 0})
    print("public tables and exact early holdout audited", flush=True)


if __name__ == "__main__":
    main()
