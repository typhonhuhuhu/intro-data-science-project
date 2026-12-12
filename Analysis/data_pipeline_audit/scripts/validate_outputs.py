"""Validate audit outputs and report links against the independent real-data checks."""
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from summarize import OUT, REPORT, csv, load


def main():
    base = load("raw_replay.json")
    public = load("public_replay.json")["counts"]
    weather = load("weather_value_replay.json")
    raw_ids = np.load(OUT / "clean_to_raw_row.npy")
    ids = np.load(OUT / "clean_accident_id_suffix.npy")
    keys = np.load(OUT / "public_task_base_rows.npz")
    severity, duration = keys["severity"], keys["duration_min"]
    assert len(raw_ids) == len(ids) == public["A_clean"] == base["rows_clean"]
    assert np.all(np.diff(raw_ids) > 0) and raw_ids[-1] < base["rows_raw"]
    assert base["cleaned_replay_sha256"] == base["published_cleaned_sha256"]
    assert csv("condition_overlap.csv").n.sum() == public["A_clean"]
    assert not any(weather["value_and_marker_mismatches"].values())
    assert len(severity) == public["C_severity"] and len(duration) == public["D_duration"]
    assert len(np.setdiff1d(duration, severity, assume_unique=True)) == 0
    diff = csv("severity_only_rows.csv")
    np.testing.assert_array_equal(np.setdiff1d(severity, duration, assume_unique=True), diff.base_row)
    assert diff.unrounded_local_duration.gt(1440).all()
    cross = csv("boundary_rows.csv")
    holdout = csv("holdout_12_rows.csv")
    for table, n in [(cross, 3988), (holdout, 12), (diff, 12862)]:
        assert len(table) == n and table.base_row.is_unique and table.raw_row.is_unique and table.accident_id.is_unique
        np.testing.assert_array_equal(raw_ids[table.base_row], table.raw_row)
        np.testing.assert_array_equal(ids[table.base_row], table.accident_id.str.replace("A-", "").astype(int))
    assert cross.split_original.ne(cross.split_public).sum() == 2298
    assert len(np.load(OUT / "public_duration_test_raw_rows.npy")) == 833908
    assert int(csv("catboost_verified_aggregates.csv").set_index("role").loc["test","n"]) == 834416
    assert load("holdout_join.json")["scored_ids_match"]
    assert csv("early_severity_role_flow.csv").archive_id_match.all()
    assert load("severity_artifact_check.json")["model_sha256_matches_lock"]
    assert csv("logistic_role_flow.csv").iloc[0].actual_role_source1_grade24 == 430863
    assert not load("catboost_artifact_check.json")["manifest_different"]
    images = sorted((REPORT / "figures").glob("*.png"))
    assert len(images) == 9
    assert all(img.read_bytes().startswith(b"\x89PNG") and img.stat().st_size > 4096 for img in images)
    links = []
    for doc in REPORT.glob("*.md"):
        for path in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
            if not path.startswith(("http://", "https://", "#")):
                link = (doc.parent / path.split("#")[0]).resolve()
                assert link.is_file(), f"Broken link: {doc.name} -> {path}"
                links.append(str(link.relative_to(REPORT.parents[1])))
    status = {"verified": True, "links_checked": len(links), "figures": len(images),
              "public_tasks_rows": len(severity) + len(duration), "cross_border_members": len(cross),
              "holdout_early_removed_members": len(holdout), "catboost_real_test_members_status": "original cohort metadata absent"}
    (OUT / "deliverable_validation.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2), flush=True)


if __name__ == "__main__":
    main()
