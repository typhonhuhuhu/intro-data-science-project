"""Replay base cleaning without calling its file-writing entry point."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "tables"
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
import clean_data as clean


def save(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def add(counter, frame, keys):
    counter.update(frame.groupby(keys, dropna=False, observed=True).size().to_dict())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stats, seen = clean.new_stats(), set()
    raw_path = ROOT / "US_Accidents_March23.csv"
    clean_path = ROOT / "Data_Preparation/03_Cleaned_Data.csv"
    published = pd.read_csv(clean_path, dtype={"accident_id": "str"}, iterator=True, usecols=["accident_id"])
    index, keys = [], []
    regenerated = hashlib.sha256()
    invalid = Counter()
    raw_composition, kept_composition = Counter(), Counter()
    mismatched_ids = 0
    for batch, raw in enumerate(pd.read_csv(raw_path, chunksize=clean.CHUNK_ROWS, dtype=str, low_memory=False), 1):
        stats["chunks"] = batch
        stats["rows_raw"] += len(raw)
        out = clean.clean_chunk(raw, stats, seen)
        actual = published.get_chunk(len(out))
        mismatched_ids += int(np.count_nonzero(out.accident_id.to_numpy() != actual.accident_id.to_numpy()))
        index.append(out.index.to_numpy(dtype="int32"))
        regenerated.update(out.to_csv(index=False, header=batch == 1).encode("utf-8-sig" if batch == 1 else "utf-8"))
        times = {}
        original_times = {}
        for key in ("Start_Time", "End_Time", "Weather_Timestamp"):
            values = raw[key]
            times[key] = clean._epoch_seconds(pd.to_datetime(values.str.replace(r"\.\d+$", "", regex=True),
                                                             format="%Y-%m-%d %H:%M:%S", errors="coerce"))
            original_times[key] = pd.to_datetime(values, format="mixed", errors="coerce")
            invalid[key + "_missing_input"] += int(values.isna().sum())
            invalid[key + "_invalid_nonmissing"] += int((values.notna() & (times[key] == np.iinfo(np.int64).min)).sum())
            invalid[key + "_nonzero_fraction"] += int(values.str.contains(r"\.\d*[1-9]\d*$", na=False, regex=True).sum())
        lat = pd.to_numeric(raw.Start_Lat, errors="coerce").round(6)
        lng = pd.to_numeric(raw.Start_Lng, errors="coerce").round(6)
        ok = lat.between(17, 72) & lng.between(-180, -60) & (times["Start_Time"] != np.iinfo(np.int64).min)
        source = raw.Source.str.extract(r"Source(\d+)", expand=False).fillna("0").astype("uint8")
        severity = pd.to_numeric(raw.Severity, errors="coerce").fillna(0).astype("uint8")
        add(raw_composition, pd.DataFrame({"source": source, "severity": severity}), ["source", "severity"])
        add(kept_composition, pd.DataFrame({"source": source.loc[out.index], "severity": severity.loc[out.index]}), ["source", "severity"])
        packs = np.empty(int(ok.sum()), dtype=[("start", "i4"), ("lat", "i4"), ("lng", "i4"), ("row", "i4"),
                                              ("end", "i8"), ("source", "u1"), ("severity", "u1")])
        for name, arr in dict(start=times["Start_Time"], lat=(lat * 1e6).round(), lng=(lng * 1e6).round(),
                              row=raw.index, end=times["End_Time"], source=source, severity=severity).items():
            packs[name] = np.asarray(arr)[ok.to_numpy()]
        keys.append(packs)
        exact_dur = (original_times["End_Time"] - original_times["Start_Time"]).dt.total_seconds().to_numpy()
        second_dur = times["End_Time"] - times["Start_Time"]
        retained = raw.index.isin(out.index)
        for name, limit in (("valid24h", 86400), ("class60", 3600), ("class120", 7200)):
            invalid[name + "_exact_vs_seconds_retained"] += int((retained & ((exact_dur <= limit) != (second_dur <= limit))).sum())
            invalid[name + "_exact_vs_rounded_min_retained"] += int((retained & ((exact_dur <= limit) != (np.round(second_dur / 60, 1) <= limit / 60))).sum())
        mask_n = np.zeros(len(raw), dtype="uint8")
        measures = [
            ("humidity_pct", "Humidity(%)", 1, 0, None, 0, 100),
            ("pressure_hpa", "Pressure(in)", 33.8639, 0, 1, 800, 1100),
            ("wind_speed_kmh", "Wind_Speed(mph)", 1.609344, 0, 1, 0, 400),
            ("precipitation_mm", "Precipitation(in)", 25.4, 0, 2, 0, 500),
            ("visibility_km", "Visibility(mi)", 1.609344, 0, 2, 0, 160),
            ("distance_km", "Distance(mi)", 1.609344, 0, 3, 0, 200),
            ("temperature_c", "Temperature(F)", 5 / 9, 32, 1, -60, 60),
            ("wind_chill_c", "Wind_Chill(F)", 5 / 9, 32, 1, -80, 60),
        ]
        for name, col, factor, shift, digits, lo, hi in measures:
            values = pd.to_numeric(raw[col], errors="coerce") - shift
            values = values * factor if shift == 0 else values * 5 / 9
            if digits is not None:
                values = values.round(digits)
            flag = values.lt(lo) | values.gt(hi)
            mask_n += flag.to_numpy(dtype="uint8")
            invalid[name + "_range_retained"] += int((retained & flag).sum())
        invalid["range_any_before_dedup"] += int((mask_n > 0).sum())
        invalid["range_overlap_before_dedup"] += int((mask_n > 1).sum())
        invalid["range_any_retained"] += int((retained & (mask_n > 0)).sum())
        invalid["range_overlap_retained"] += int((retained & (mask_n > 1)).sum())
        print("raw batch", batch, stats["rows_raw"], stats["rows_clean"], flush=True)
    extra = next(published, None)
    if extra is not None or mismatched_ids:
        raise ValueError(f"Published cleaned ID sequence differs: mismatches={mismatched_ids}, extra={extra is not None}")
    np.save(OUT / "clean_to_raw_row.npy", np.concatenate(index))
    del index, seen, raw, out
    with clean_path.open("rb") as clean_stream, raw_path.open("rb") as raw_stream:
        stats.update(invalid_audit=dict(invalid), cleaned_replay_sha256=regenerated.hexdigest(),
                     published_cleaned_sha256=hashlib.file_digest(clean_stream, "sha256").hexdigest(),
                     raw_sha256=hashlib.file_digest(raw_stream, "sha256").hexdigest(),
                     published_clean_id_order_mismatches=mismatched_ids)
    save("raw_replay.json", stats)

    events = np.concatenate(keys)
    del keys
    order = np.lexsort((events["row"], events["lng"], events["lat"], events["start"]))
    events = events[order]
    del order
    boundary = np.r_[True, (events["start"][1:] != events["start"][:-1])
                          | (events["lat"][1:] != events["lat"][:-1])
                          | (events["lng"][1:] != events["lng"][:-1])]
    starts = np.flatnonzero(boundary)
    sizes = np.diff(np.r_[starts, len(events)])
    duplicate = np.repeat(sizes > 1, sizes)
    repeated = events[duplicate]
    starts = np.cumsum(np.r_[0, sizes[sizes > 1][:-1]])
    group_sizes = sizes[sizes > 1]
    pair_ids = np.repeat(np.arange(len(starts)), group_sizes)
    first, last = repeated[starts], repeated[starts + group_sizes - 1]
    members = np.ones(len(repeated), dtype=bool)
    members[starts] = False
    paired_first = first[pair_ids[members]]
    removed = repeated[members]
    differences = pd.DataFrame({
        "retained_source": paired_first["source"], "removed_source": removed["source"],
        "retained_severity": paired_first["severity"], "removed_severity": removed["severity"],
        "different_end": paired_first["end"] != removed["end"],
    })
    differences.value_counts().rename("rows").reset_index().to_csv(OUT / "duplicate_pair_changes.csv", index=False)
    exact_removed = int(len(removed))
    exact_kept = np.sort(events["row"][boundary])
    replay_kept = np.load(OUT / "clean_to_raw_row.npy")
    unmatched = np.setdiff1d(exact_kept, replay_kept, assume_unique=True)
    hash_only = np.setdiff1d(replay_kept, exact_kept, assume_unique=True)
    if len(unmatched) or len(hash_only) != int(stats["rows_clean"] - len(exact_kept)):
        raise AssertionError("Exact tuple grouping does not reproduce hash grouping")
    spread = (np.maximum.reduceat(repeated["end"], starts) - np.minimum.reduceat(repeated["end"], starts)) / 60
    result = {
        "groups": len(starts), "group_members": len(repeated), "removed_exact": exact_removed,
        "exact_first_missing_from_published": len(unmatched), "published_missing_unkeyed": len(hash_only),
        "distinct_key_hash_collisions_causing_deletion": stats["duplicates"] - exact_removed,
        "group_size_counts": {str(k): int(v) for k, v in zip(*np.unique(group_sizes, return_counts=True))},
        "mixed_source_groups": int((np.minimum.reduceat(repeated["source"], starts) != np.maximum.reduceat(repeated["source"], starts)).sum()),
        "mixed_severity_groups": int((np.minimum.reduceat(repeated["severity"], starts) != np.maximum.reduceat(repeated["severity"], starts)).sum()),
        "mixed_end_groups": int((spread != 0).sum()),
        "end_spread_minutes_quantiles_all_groups": dict(zip(["0", ".5", ".9", ".99", "1"], np.quantile(spread, [0, .5, .9, .99, 1]).tolist())),
        "end_spread_minutes_quantiles_discordant_groups": dict(zip(["0", ".5", ".9", ".99", "1"], np.quantile(spread[spread > 0], [0, .5, .9, .99, 1]).tolist())),
        "source_first": dict(Counter(map(int, first["source"]))),
        "source_last": dict(Counter(map(int, last["source"]))),
        "source_group_weighted_random": pd.DataFrame({"source": repeated["source"], "weight": 1 / group_sizes[pair_ids]}).groupby("source").weight.sum().to_dict(),
    }
    save("duplicate_summary.json", result)
    pd.DataFrame([{"source": s, "severity": y, "raw": n, "clean": kept_composition[s, y]}
                  for (s, y), n in sorted(raw_composition.items())]).to_csv(OUT / "raw_clean_composition.csv", index=False)
    print("raw and exact dedup audit finished", flush=True)


if __name__ == "__main__":
    main()
