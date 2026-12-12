"""Recover actual set differences once the original split metadata and raw fingerprint arrive."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit_public import ROOT, OUT

EXPECTED = {"train": 500_000, "early_stop": 308_853, "selection": 357_188, "test": 834_416}
ARCHIVED_SUPPORT = {"train": [318365, 86421, 95214], "selection": [141887, 113196, 102105],
                    "test": [223479, 353040, 257897]}


def read_split(path, offset, raw_n, role):
    count = EXPECTED[role]
    with np.load(path, allow_pickle=False) as metadata:
        ids = metadata["source_row"]
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or len(ids) != count:
            raise ValueError(f"{path.name}: expected {count} integer source_row values")
        ids = ids.astype("int64") - offset
        if len(np.unique(ids)) != count or np.any((ids < 0) | (ids >= raw_n)):
            raise ValueError(f"{path.name}: duplicate or out-of-range rows")
        if "duration_min" in metadata:
            d = metadata["duration_min"]
            if len(d) != count or not np.isfinite(d).all() or ((d < 0) | (d > 1440)).any():
                raise ValueError(f"{path.name}: invalid duration metadata")
            if role in ARCHIVED_SUPPORT:
                supports = np.bincount(np.searchsorted([60., 120.], d, side="left"), minlength=3)
                if not np.array_equal(supports, ARCHIVED_SUPPORT[role]):
                    raise ValueError(f"{path.name}: archived label supports do not agree with this file")
    return ids.astype("int32")


def set_stats(a, b):
    inter = np.intersect1d(a, b, assume_unique=True)
    aa = np.setdiff1d(a, b, assume_unique=True)
    bb = np.setdiff1d(b, a, assume_unique=True)
    return dict(A=len(a), B=len(b), A_only=len(aa), B_only=len(bb), intersection=len(inter),
                union=len(aa) + len(bb) + len(inter), B_minus_A=len(b) - len(a)), aa, bb


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metadata-dir", type=Path, required=True)
    p.add_argument("--raw-sha256", required=True, help="SHA-256 recorded for the raw CSV used by the original training run")
    p.add_argument("--row-origin", type=int, choices=(0, 1), required=True, help="Index origin confirmed by original script")
    p.add_argument("--train-ids-sha256", help="Optional original digest of sorted source_row int64 bytes")
    args = p.parse_args()
    manifest = json.loads((OUT / "raw_replay.json").read_text(encoding="utf-8"))
    with (ROOT / "US_Accidents_March23.csv").open("rb") as stream:
        current = hashlib.file_digest(stream, "sha256").hexdigest()
    if args.raw_sha256.lower() != current or manifest["raw_sha256"] != current:
        p.error("Training raw hash, audited raw hash and current raw hash must agree before comparing row numbers")
    needed = {split: args.metadata_dir / f"{split}_metadata.npz" for split in EXPECTED}
    if not needed["test"].is_file():
        p.error(f"Missing {needed['test']}. Test-only verification is supported with that file.")
    splits = {split: read_split(path, args.row_origin, manifest["rows_raw"], split)
              for split, path in needed.items() if path.is_file()}
    train_hash = None
    if "train" in splits:
        train_hash = hashlib.sha256(np.sort(splits["train"].astype("int64") + args.row_origin).tobytes()).hexdigest()
        if args.train_ids_sha256 and train_hash != args.train_ids_sha256:
            p.error("Training membership hash differs from the archived preparation contract")
    map_clean = np.load(OUT / "clean_to_raw_row.npy", mmap_mode="r")
    map_public = np.load(OUT / "public_task_base_rows.npz", allow_pickle=False)["duration_min"]
    parts, i = [], 0
    for f in pd.read_csv(ROOT / "Data_Preparation/08_Duration_Data.csv", usecols=["split"], chunksize=300_000):
        parts.append(map_clean[map_public[i:i + len(f)][f.split.eq("test").to_numpy()]])
        i += len(f)
    assert i == len(map_public)
    a = np.concatenate(parts)
    b = splits["test"]
    summary, a_only, b_only = set_stats(a, b)
    summary.update({"unmappable_to_verified_raw_A": 0, "unmappable_to_verified_raw_B": 0,
                    "B_test_raw_rows_absent_from_public_clean_base": len(np.setdiff1d(b, map_clean, assume_unique=True)),
                    "train_ids_sha256_observed": train_hash,
                    "roles_missing": [split for split in EXPECTED if split not in splits],
                    "raw_sha256": current,
                    "model_role_exact_raw_overlaps": {
                        f"{a},{b}": len(np.intersect1d(splits[a], splits[b], assume_unique=True))
                        for i, a in enumerate(splits) for b in list(splits)[i + 1:]}})
    manifest = []
    for role, f in needed.items():
        if role in splits:
            with f.open("rb") as stream:
                manifest.append({"role": role, "file": str(f), "sha256": hashlib.file_digest(stream, "sha256").hexdigest()})
    summary["metadata_inputs"] = manifest
    keys = ["ID", "Start_Time", "End_Time", "Weather_Timestamp", "Timezone", "Start_Lat", "Start_Lng", "Source", "Severity", "State"]
    np.testing.assert_array_equal(a, np.load(OUT / "public_duration_test_raw_rows.npy"))
    chunks = []
    for f in pd.read_csv(ROOT / "US_Accidents_March23.csv", usecols=keys, chunksize=300_000):
        f["raw_row"] = f.index
        f["set"] = np.select([np.isin(f.index, a_only), np.isin(f.index, b_only)], ["public_only", "catboost_only"], default="")
        chunks.append(f.loc[f["set"].ne("")])
    path = OUT / "recovered_catboost_comparison"
    path.mkdir(exist_ok=True)
    pd.concat(chunks).to_csv(path / "test_member_differences.csv", index=False, encoding="utf-8-sig")
    (path / "test_comparison.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
