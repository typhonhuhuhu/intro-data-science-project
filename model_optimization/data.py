from collections import Counter
import csv
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from .common import (CLEAN, CONFIG, DATA, OLD_AUDIT, OUT, RAW, ROOT, TABLES, digest,
                     elapsed, event, read, resource_snapshot, timer, write)


FACILITIES = ("amenity", "bump", "crossing", "give_way", "junction", "no_exit", "railway",
              "roundabout", "station", "stop", "traffic_calming", "traffic_signal")
WEATHER_NUMERIC = ("temperature_c", "humidity_pct", "pressure_hpa", "visibility_km", "wind_speed_kmh")
WEATHER_CATEGORICAL = ("wind_direction", "weather_condition")
COLS = ["accident_id", "source", "severity", "start_time", "end_time", "start_lat", "start_lng",
        "street", "state", "county", "timezone", "weather_timestamp", "sunrise_sunset", "split",
        *FACILITIES, *WEATHER_NUMERIC, *WEATHER_CATEGORICAL]
LEVELS = ("state", "county", "road", "wind_direction", "weather_condition")
DTYPE = np.dtype([
    ("id", "i4"), ("s", "i8"), ("e", "i8"), ("local", "i8"), ("src", "i1"), ("y", "i1"),
    ("dur", "f4"), ("lat", "f4"), ("lng", "f4"), ("hour", "i1"), ("dow", "i1"), ("month", "i1"),
    ("night", "i1"), ("weather_timing", "i1"), ("weather_missing", "i1"),
    *[(col, "i4") for col in LEVELS], *[(col, "i1") for col in FACILITIES],
    *[(col, "f4") for col in WEATHER_NUMERIC]
])
NAT = np.iinfo(np.int64).min
COHORT_FILES = ("cohort.npy", "utc_order.npy", "levels.json")
LEGACY = ROOT / "Analysis" / "data_pipeline_audit"


def utc_epoch(local, zones):
    result = np.full(len(local), NAT, dtype=np.int64)
    for name, indexes in zones.groupby(zones).indices.items():
        try:
            values = local.iloc[indexes].dt.tz_localize(name, ambiguous="NaT", nonexistent="NaT")
        except (ValueError, KeyError):
            continue
        result[indexes] = values.dt.as_unit("s").astype("int64")
    return result


def epoch(text):
    return int(pd.Timestamp(text, tz="UTC").timestamp())


def road_class(street):
    text = street.astype("string").str.upper().str.strip()
    result = pd.Series("local_or_unclassified", index=street.index, dtype="string")
    result[text.str.contains(r"\b(?:AVE|AVENUE|BLVD|BOULEVARD|PKWY|PARKWAY)\b", na=False, regex=True)] = "avenue"
    result[text.str.match(r"^(?:US)[ -]?\d+", na=False)] = "us_route"
    result[text.str.match(r"^(?:SR|SH|CA|TX|NY|FL|WA|OH|PA|NJ|VA|MD|NC|GA|CO|IL|IN|WI)[ -]?\d+", na=False)] = "state_route"
    result[text.str.match(r"^(?:I|INTERSTATE)[ -]?\d+", na=False)] = "interstate"
    return result.mask(text.isna())


def codes(values, vocab):
    unique, inverse = pd.factorize(values, sort=False)
    # Pandas factorize returns (codes, uniques).
    encoded = np.array([vocab.setdefault(str(v), len(vocab)) for v in inverse] + [-1], dtype=np.int32)
    return encoded[unique]


def build_data(protocol, expected_rows, source_hash, config_hash):
    DATA.mkdir(exist_ok=True, parents=True)
    ready_path = DATA / "cohort.json"
    if ready_path.exists():
        ready = read(ready_path)
        if ready["clean_sha256"] != source_hash or ready["protocol_sha256"] != config_hash:
            raise RuntimeError("Existing cohort is bound to a different input or protocol")
        if all((DATA / name).is_file() for name in COHORT_FILES):
            return ready
    target = DATA / "cohort.partial.npy"
    table = np.lib.format.open_memmap(target, mode="w+", dtype=DTYPE, shape=(expected_rows,))
    levels = {name: {} for name in LEVELS}
    counts = Counter()
    composition = Counter()
    heaps = Counter()
    offset = 0
    start_timer = timer()
    for frame in pd.read_csv(CLEAN, usecols=COLS, chunksize=protocol["chunk_rows"]):
        local = pd.to_datetime(frame.start_time, errors="coerce", format="mixed")
        local_end = pd.to_datetime(frame.end_time, errors="coerce", format="mixed")
        wx = pd.to_datetime(frame.weather_timestamp, errors="coerce", format="mixed")
        lag = (local - wx).dt.total_seconds().to_numpy() / 60
        weather_ok = (lag >= 0) & (lag <= protocol["weather_max_lag_minutes"])
        num = len(frame)
        output = table[offset:offset + num]
        output["s"] = utc_epoch(local, frame.timezone)
        output["e"] = utc_epoch(local_end, frame.timezone)
        output["local"] = local.dt.as_unit("s").astype("int64")
        output["id"] = frame.accident_id.str.removeprefix("A-").astype(np.int32)
        output["src"] = frame.source.map({v: i + 1 for i, v in enumerate(protocol["source_levels"])}).fillna(0)
        output["y"] = frame.severity.fillna(0)
        usable_end = (output["s"] != NAT) & (output["e"] != NAT) & (output["e"] >= output["s"])
        duration = np.full(num, np.nan)
        duration[usable_end] = (output["e"][usable_end] - output["s"][usable_end]) / 60
        valid_duration = (duration >= 0) & (duration <= 1440)
        output["dur"] = np.where(valid_duration, duration, np.nan)
        for dest, name in (("lat", "start_lat"), ("lng", "start_lng")):
            output[dest] = frame[name]
        output["hour"] = local.dt.hour.fillna(-1)
        output["dow"] = local.dt.dayofweek.fillna(-1)
        output["month"] = local.dt.month.fillna(-1)
        output["night"] = frame.sunrise_sunset.map({"Day": 0, "Night": 1}).fillna(-1)
        output["weather_timing"] = np.select([weather_ok, lag < 0, lag > 30], [1, 2, 3], default=0)
        output["weather_missing"] = frame[[*WEATHER_NUMERIC, *WEATHER_CATEGORICAL]].isna().sum(axis=1)
        output["weather_missing"][~weather_ok] = len(WEATHER_NUMERIC) + len(WEATHER_CATEGORICAL)
        values = {"state": frame.state, "county": (frame.state + "_" + frame.county).where(frame.county.notna()),
                  "road": road_class(frame.street)}
        values.update({name: frame[name].where(weather_ok) for name in WEATHER_CATEGORICAL})
        for name, series in values.items():
            output[name] = codes(series, levels[name])
        for name in FACILITIES:
            output[name] = frame[name].where(frame[name].isin([0, 1]), -1)
        for name in WEATHER_NUMERIC:
            output[name] = frame[name].where(weather_ok)
        offset += num
        counts.update({"clean_rows": num, "utc_invalid_start": int((output["s"] == NAT).sum()),
                       "end_proxy_invalid": int((~usable_end).sum()),
                       "weather_future": int((lag < 0).sum()), "weather_missing_time": int(np.isnan(lag).sum()),
                       "weather_stale": int((lag > 30).sum()), "weather_eligible": int(weather_ok.sum()),
                       "weather_eligible_max1_missing": int((weather_ok & (output["weather_missing"] <= 1)).sum()),
                       "interval_valid": int(valid_duration.sum()),
                       "interval_over_1440": int((duration > 1440).sum()),
                       "invalid_coordinates": int((~np.isfinite(output["lat"]) | ~np.isfinite(output["lng"])).sum())})
        cross = np.zeros(num, dtype=bool)
        for cut in ("2021-01-01", "2022-01-01"):
            cross |= (local.lt(cut) & local_end.ge(cut)).to_numpy()
        counts["all_clean_crossing_legacy_boundaries"] += int(cross.sum())
        counts["legacy_public_weather_candidates_crossing"] += int((cross & weather_ok & (output["weather_missing"] <= 1)).sum())
        summary = pd.DataFrame({"year": local.dt.year, "source": frame.source, "state": frame.state,
                                "severity": frame.severity, "weather": output["weather_timing"],
                                "missing_weather": output["weather_missing"], "duration_valid": valid_duration})
        composition.update(summary.groupby(list(summary), dropna=False).size().to_dict())
        if valid_duration.any():
            d = duration[valid_duration]
            duration_stats = pd.DataFrame({"source": frame.source.to_numpy()[valid_duration],
                                           "year": local.dt.year.to_numpy()[valid_duration],
                                           "rounded_0_1_min": np.round(d, 1)})
            heaps.update(duration_stats.groupby(list(duration_stats)).size().to_dict())
        if offset % (10 * protocol["chunk_rows"]) == 0:
            print(f"cohort rows {offset:,}", flush=True)
        del output
    if offset != expected_rows:
        raise RuntimeError(f"Audited clean row count {expected_rows} differs from actual {offset}")
    table.flush()
    del table
    target.replace(DATA / "cohort.npy")
    table = np.load(DATA / "cohort.npy", mmap_mode="r")
    order = np.argsort(table["s"], kind="stable").astype(np.int32)
    np.save(DATA / "utc_order.npy", order)
    del order, table
    write(DATA / "levels.json", levels)
    TABLES.mkdir(exist_ok=True)
    for name, data, keys in [
        ("cohort_quality_by_group", composition, list(summary)),
        ("duration_heaping", heaps, list(duration_stats))
    ]:
        path = TABLES / f"{name}.csv"
        pd.DataFrame([(*k, n) for k, n in data.items()], columns=[*keys, "n"]).to_csv(
            path, index=False, encoding="utf-8-sig")
    ready = {"clean_sha256": source_hash, "protocol_sha256": config_hash, "rows": offset,
             "feature_matrix_sha256": digest(DATA / "cohort.npy"), "counts": dict(counts), **elapsed(start_timer)}
    write(ready_path, ready)
    return ready


def public_counts(path):
    count = Counter()
    for frame in pd.read_csv(path, usecols=["split"], chunksize=200000):
        count.update(frame.split.value_counts().to_dict())
    return dict(count)


def audit(protocol):
    result = OUT / "diagnostics" / "data_audit.json"
    cache_files = ("cohort.json", *COHORT_FILES)
    if result.exists() and all((DATA / name).is_file() for name in cache_files):
        existing = read(result)
        for name, entry in existing["inputs"].items():
            path = ROOT / name
            current = path.stat()
            if current.st_size != entry["bytes"] or (
                current.st_mtime_ns != entry["mtime_ns"] and digest(path) != entry["sha256"]
            ):
                raise RuntimeError(f"Audit input changed: {name}")
        if read(DATA / "cohort.json")["protocol_sha256"] != digest(CONFIG / "protocol.json"):
            raise RuntimeError("Audit no longer matches frozen protocol")
        return existing
    start_timer = timer()
    environment = resource_snapshot()
    write(OUT / "logs" / "machine.json", environment)
    old = pd.read_csv(OLD_AUDIT / "input_code_fingerprints.csv").set_index("file")
    files = [RAW, CLEAN, *(CLEAN.parent / f"08_{name}_Data.csv" for name in ("Severity", "Duration"))]
    inputs = {}
    for path in files:
        name = path.relative_to(ROOT).as_posix()
        print("Hashing", name, flush=True)
        fingerprint = digest(path)
        st = path.stat()
        inputs[name] = {"sha256": fingerprint, "bytes": st.st_size, "mtime_ns": st.st_mtime_ns,
                        "same_as_previous_audit": bool(fingerprint == old.loc[name, "sha256"])}
    if not all(x["same_as_previous_audit"] for x in inputs.values()):
        raise RuntimeError("Legacy audit source fingerprints changed; duplicate and row maps require a fresh audit")
    duplicate = read(OLD_AUDIT / "duplicate_summary.json")
    archived_duration = read(OLD_AUDIT / "catboost_artifact_check.json")
    audit_checks = {path.name: digest(path) == old.loc[path.relative_to(ROOT).as_posix(), "sha256"]
                    for path in OLD_AUDIT.glob("*") if path.relative_to(ROOT).as_posix() in old.index}
    if not all(audit_checks.values()):
        raise RuntimeError("One or more archived audit result fingerprint comparisons failed")
    raw_meta = read(CLEAN.parent / "_stats.json")
    independent = build_data(protocol, raw_meta["rows_clean"], inputs[files[1].relative_to(ROOT).as_posix()]["sha256"],
                             digest(CONFIG / "protocol.json"))
    public = {name: public_counts(path) for name, path in zip(("severity", "duration"), files[2:], strict=True)}
    archive = ROOT / "best_duration_model"
    assets = []
    for item in read(archive / "manifest.json"):
        path = archive / item["path"]
        state = "missing" if not path.exists() else ("verified" if digest(path) == item["sha256"] else "different")
        assets.append({"file": item["path"], "state": state})
    duration_model = {"native_load": False}
    try:
        from catboost import CatBoostClassifier
        estimator = CatBoostClassifier().load_model(str(archive / "artifacts" / "model.cbm"))
        duration_model.update(native_load=True, tree_count=estimator.tree_count_, feature_count=len(estimator.feature_names_))
    except (ImportError, ValueError, OSError, RuntimeError) as error:
        duration_model["error"] = str(error)
    if duration_model["native_load"]:
        del estimator
    test_n = next(r["n"] for r in archived_duration["sets"] if r["role"] == "test")
    results = {"inputs": inputs, "archived_result_hash_checks": audit_checks,
               "raw_rows_via_same_fingerprint_replay": raw_meta["rows_raw"], "clean_rows": independent["rows"],
               "public": public, "archived_duration": archived_duration, "catboost_test_net_delta": test_n - public["duration"]["test"],
               "legacy_cross_handled": len(pd.read_csv(OLD_AUDIT / "boundary_rows.csv")),
               "duplicate": duplicate, "archived_duration_assets": assets, "duration_native_model": duration_model,
               "history_database_present": (archive / "data" / "history.sqlite").exists(),
               "original_duration_directory_present": Path(r"E:\模型yvce\Duration_Binary_Boundaries_20261210").is_dir(),
               "independent": independent, **elapsed(start_timer)}
    write(result, results)
    event("audit_complete", clean_rows=independent["rows"], archived_duration_net_delta=results["catboost_test_net_delta"])
    return results
