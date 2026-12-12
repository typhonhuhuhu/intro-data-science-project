"""Test named candidate rules on the original extract. None defines the historical CatBoost cohort."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from audit_public import ROOT, OUT, to_utc

RAW = ROOT / "US_Accidents_March23.csv"
START, END, WX = "Start_Time", "End_Time", "Weather_Timestamp"
WEATHER = ["Temperature(F)", "Humidity(%)", "Pressure(in)", "Visibility(mi)", "Wind_Speed(mph)",
           "Wind_Direction", "Weather_Condition"]
VARIANTS = ["utc_base", "utc_and_location_box", "utc_location_box_weather_ranges", "utc_public_step_rounding",
            "utc_local_weather", "utc_weather_before_dedup", "local_exact_time"]


def distinct(seen, data, start, mask):
    """First raw record by exact tuple. Check equality after hashing via Python dict/set."""
    # Local/UTC time units are set explicitly so that no implicit pandas version assumption enters the key.
    sec = start.dt.as_unit("ns").astype("int64")
    lat = data.Start_Lat.round(6)
    lng = data.Start_Lng.round(6)
    keep = np.zeros(len(data), dtype=bool)
    for i in np.flatnonzero(mask.to_numpy()):
        key = (sec.iat[i], lat.iat[i], lng.iat[i])
        if key not in seen:
            seen.add(key)
            keep[i] = True
    return keep


def main():
    cutoff = pd.Timestamp("2022-01-01", tz="UTC")
    local_cutoff = cutoff.tz_localize(None)
    local_seen, utc_seen, utc_filtered_seen = set(), set(), set()
    by_year, membership, incremental = Counter(), {key: [] for key in VARIANTS}, Counter()
    ids = []
    for batch, source in enumerate(pd.read_csv(
            RAW, usecols=["ID", START, END, WX, "Timezone", "Start_Lat", "Start_Lng", *WEATHER],
            chunksize=300_000, low_memory=False), 1):
        numeric = pd.to_numeric(source.ID.str.extract(r"^A-(\d+)$", expand=False), errors="raise")
        if numeric.isna().any():
            raise ValueError("Unexpected non-numeric accident ID suffix")
        ids.append(numeric.to_numpy(dtype="int32"))
        data = source.loc[source[START].str.slice(0, 10).ge("2021-12-30")].copy()
        if data.empty:
            continue
        s, e, w = (pd.to_datetime(data[col], format="mixed", errors="coerce") for col in (START, END, WX))
        timezone = data.Timezone.where(data.Timezone.isin(["US/Eastern", "US/Central", "US/Mountain", "US/Pacific"]))
        us, ue, uw = (to_utc(t, timezone) for t in (s, e, w))
        d, ud = (e - s).dt.total_seconds() / 60, (ue - us).dt.total_seconds() / 60
        lag, ulag = (s - w).dt.total_seconds() / 60, (us - uw).dt.total_seconds() / 60
        inside = data.Start_Lat.between(24, 50) & data.Start_Lng.between(-125, -66)
        nmissing = data[WEATHER].isna().sum(axis=1)
        extra = np.zeros(len(data), dtype="int8")
        for col, vals, lo, hi in [
            ("Humidity(%)", data["Humidity(%)"], 0, 100),
            ("Temperature(F)", ((data["Temperature(F)"] - 32) * 5 / 9).round(1), -60, 60),
            ("Pressure(in)", (data["Pressure(in)"] * 33.8639).round(1), 800, 1100),
            ("Visibility(mi)", (data["Visibility(mi)"] * 1.609344).round(2), 0, 160),
            ("Wind_Speed(mph)", (data["Wind_Speed(mph)"] * 1.609344).round(1), 0, 400)
        ]:
            extra += ((vals < lo) | (vals > hi)).fillna(False).to_numpy(dtype="int8")
        utc_first = distinct(utc_seen, data, us, us.notna())
        local_first = distinct(local_seen, data, s, s.notna())
        utc_test = us.ge(cutoff)
        utc_common = utc_test & ud.between(0, 1440)
        utc_wx = ulag.between(0, 30)
        preceding = utc_common & utc_wx & nmissing.le(1)
        utc_filter_first = distinct(utc_filtered_seen, data, us, preceding)
        masks = [
            (utc_first & preceding, ud, us),
            (utc_first & preceding & inside, ud, us),
            (utc_first & preceding & inside & (nmissing + extra).le(1), ud, us),
            (utc_first & preceding & inside & (nmissing + extra).le(1), ud.round(1), us),
            (utc_first & utc_common & lag.between(0, 30) & nmissing.le(1), ud, us),
            (utc_filter_first, ud, us),
            (local_first & s.ge(local_cutoff) & d.between(0, 1440) & lag.between(0, 30) & nmissing.le(1), d, s),
        ]
        for name, (mask, dur, clock) in zip(VARIANTS, masks):
            membership[name].append(data.index.to_numpy(dtype="int32")[mask])
            classes = np.searchsorted([60., 120.], dur[mask], side="left")
            result = pd.DataFrame({"year": clock[mask].dt.year.to_numpy(), "label": classes})
            for (year, label), n in result.value_counts().items():
                by_year[name, int(year), int(label)] += int(n)
        for feature, mask in {
            "test_date_UTC_valid_start": utc_test,
            "test_date_local_valid_local": s.ge(local_cutoff),
            "test_raw_utc_window_add_to_local": utc_test & s.lt(local_cutoff),
            "test_raw_local_no_utc_start": s.ge(local_cutoff) & us.isna(),
            "test_valid_utc_end": utc_test & ue.notna(),
            "test_valid_utc_duration": utc_common,
            "test_utc_window_weather_pass_before_dedup": preceding,
        }.items():
            incremental[feature] += int(mask.sum())
        print("raw UTC sensitivity", batch, len(source), len(data), flush=True)
    global_ids = np.concatenate(ids)
    unique_ids = len(np.unique(global_ids))
    arrays = {key: np.concatenate(vals) for key, vals in membership.items()}
    np.savez_compressed(OUT / "duration_rule_sensitivity_raw_rows.npz", **arrays)
    pd.DataFrame([(*key, n) for key, n in sorted(by_year.items())],
                 columns=["scenario", "year", "duration_class_index", "n"]).to_csv(OUT / "duration_rule_sensitivity_by_year.csv", index=False)
    summary = {"raw_rows": len(global_ids), "raw_ids_distinct": unique_ids,
               "raw_id_duplicates": len(global_ids) - unique_ids, "stages": dict(incremental),
               "scenarios": {key: len(array) for key, array in arrays.items()}}
    (OUT / "duration_rule_sensitivity.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("raw duration sensitivity finished", flush=True)


if __name__ == "__main__":
    main()
