"""Verify saved severity memberships and read duration package evidence independently."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from openpyxl import load_workbook

OUT = Path(__file__).resolve().parents[1] / "tables"
ROOT = OUT.parents[2]
A = ROOT / "Analysis"
D = ROOT / "best_duration_model"


def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def severity():
    saved = pd.read_csv(A / "severity_binary/roles.csv.gz", parse_dates=["start_time", "end_time"])
    assert saved.base_row.is_unique
    source_dev = pd.read_csv(A / "severity_source1/development_roles.csv.gz")
    source_evaluation = pd.read_csv(A / "severity_source1/evaluation_rows.csv.gz")
    early = pd.read_csv(A / "severity_final_holdout/rows.csv.gz")
    with np.load(A / "severity_final_holdout/predictions.npz") as original:
        np.testing.assert_array_equal(early.base_row, original["base_row"])
        early["severity"] = original["true"]
    early_eligible = early.source.str.upper().eq("SOURCE1") & early.severity.isin([2, 4])
    with np.load(A / "severity_simplification/predictions.npz") as newest:
        np.testing.assert_array_equal(source_evaluation.base_row, newest["base_row"])
        np.testing.assert_array_equal(saved.set_index("base_row").loc[newest["base_row"], "severity"], newest["true"])
    held_new = source_evaluation.loc[source_evaluation.period.ne("2021Dec"), "base_row"].to_numpy()
    np.testing.assert_array_equal(np.sort(early.loc[early_eligible, "base_row"]), np.sort(held_new))
    train_stages = []
    set_ids = {}
    for role, lo, hi in [
        ("train_A", "2020-10-01", "2021-10-01"),
        ("calibration", "2021-10-01", "2021-11-01"),
        ("threshold", "2021-11-01", "2021-12-01"),
        ("selection", "2021-12-01", "2022-01-01"),
    ]:
        nominal = saved.start_time.ge(lo) & saved.start_time.lt(hi)
        ended = saved.end_time.lt(hi)
        future = saved.event_group.isin(saved.loc[saved.start_time.ge(hi), "event_group"])
        calculated = nominal & ended & ~future
        np.testing.assert_array_equal(calculated, saved.role.eq(role))
        source = saved.source.eq("SOURCE1")
        grades = saved.severity.isin([2, 4])
        subset = source & grades
        ids = saved.loc[calculated & subset, "base_row"].to_numpy()
        np.testing.assert_array_equal(np.sort(ids), np.sort(source_dev.loc[source_dev.role.eq(role), "base_row"]))
        set_ids[role] = ids
        train_stages.append({
            "role": role, "start_inclusive": lo, "end_exclusive": hi,
            "weather_eligible_all": int(nominal.sum()), "after_source1": int((nominal & source).sum()),
            "after_grade24": int((nominal & subset).sum()),
            "end_after_cutoff_or_missing_independent": int((nominal & subset & ~ended).sum()),
            "future_event_group_independent": int((nominal & subset & future).sum()),
            "end_and_future_overlap": int((nominal & subset & ~ended & future).sum()),
            "after_end_gate": int((nominal & subset & ended).sum()),
            "future_event_group_net_removed": int((nominal & subset & ended & future).sum()),
            "actual_role_source1_grade24": len(ids), "actual_role_all": int(calculated.sum()),
            "actual_grade4": int((calculated & source & saved.severity.eq(4)).sum()),
        })
    roles = list(set_ids)
    np.testing.assert_array_equal(np.sort(set_ids["selection"]),
                                  np.sort(source_evaluation.loc[source_evaluation.period.eq("2021Dec"), "base_row"]))
    later_groups = saved.set_index("base_row").loc[held_new, "event_group"].to_numpy()
    for i, left in enumerate(roles):
        lg = saved.set_index("base_row").loc[set_ids[left], "event_group"].to_numpy()
        assert not np.intersect1d(lg, later_groups).size
        for right in roles[i + 1:]:
            assert not np.intersect1d(set_ids[left], set_ids[right]).size
    np.savez_compressed(OUT / "logistic_base_rows.npz", **set_ids, evaluation_2022_23=held_new)
    pd.DataFrame(train_stages).to_csv(OUT / "logistic_role_flow.csv", index=False, encoding="utf-8-sig")
    ops = []
    for path in sorted((A / "severity_operational").glob("*_completion.npz")):
        with np.load(path) as z:
            scored = source_evaluation.loc[source_evaluation.period.eq(path.name.split("_")[0]), "base_row"].to_numpy()
            assert len(np.setdiff1d(z["base_row"], scored)) == 0
            ops.append({"period": path.name.split("_")[0], "scored": len(scored), "queue_clock_valid": len(z["base_row"]),
                        "invalid_clock_removed": len(scored) - len(z["base_row"])})
    pd.DataFrame(ops).to_csv(OUT / "severity_queue_flow.csv", index=False, encoding="utf-8-sig")
    replay = delivery_replay(source_evaluation)
    return {"full_binary_role_rows": len(saved), "held_new": len(held_new), "early": len(early),
            "latest_scores_including_december": len(source_evaluation), "role_ids_rechecked": True,
            "later_overlap_by_candidate_group": 0, "queue_rows": sum(row["queue_clock_valid"] for row in ops),
            "delivery_replay": replay,
            "model_sha256_matches_lock": digest(A / "severity_simplification/model.joblib") ==
                json.loads((A / "severity_simplification/selection_lock.json").read_text())["model_sha256"]}


def delivery_replay(scored):
    """A presentation catalog is a subset of the previously scored historical cohort."""
    directory = A / "severity_delivery"
    catalog = directory / "replay_catalog.json"
    verification = directory / "模型评价统计表/replay_verification.csv"
    if not catalog.is_file() or not verification.is_file():
        return {"available": False}
    payload = json.loads(catalog.read_text(encoding="utf-8"))
    manifest = pd.read_csv(verification)
    assert manifest.replay_id.is_unique and manifest.base_row.is_unique
    assert payload["model_sha256"] == digest(A / "severity_simplification/model.joblib")
    assert set(payload["cases"]) == set(manifest.replay_id)
    for row in manifest.itertuples():
        assert row.replay_id == f"us23-{row.base_row}"
        assert not {"severity", "end_time", "duration_min", "distance_km", "description"} & set(payload["cases"][row.replay_id])
    np.testing.assert_array_equal(scored.set_index("base_row").loc[manifest.base_row, "period"], manifest.period)
    with np.load(A / "severity_simplification/predictions.npz") as z:
        preds = pd.DataFrame({"base_row": z["base_row"], "true": z["true"], "score": z["simplified"]}).set_index("base_row")
    np.testing.assert_array_equal(preds.loc[manifest.base_row, "true"], manifest.historical_grade)
    np.testing.assert_allclose(preds.loc[manifest.base_row, "score"], manifest.replay_score, atol=1e-12, rtol=0)
    return {"available": True, "member_count": len(manifest),
            "by_period": manifest.period.value_counts().to_dict(), "model_and_saved_scores_match": True}


def duration():
    fit = json.loads((D / "evaluation/direct_CatBoost_fit.json").read_text(encoding="utf-8"))
    metrics = json.loads((D / "evaluation/selected_metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((D / "manifest.json").read_text(encoding="utf-8"))
    files = []
    for row in manifest:
        path = D / row["path"]
        files.append({**row, "available": path.is_file(), "observed_sha256": digest(path) if path.is_file() else None})
    for row in files:
        row["match"] = row["sha256"] == row["observed_sha256"]
    pd.DataFrame(files).to_csv(OUT / "duration_manifest_check.csv", index=False, encoding="utf-8-sig")
    rows = []
    for role, n, supports, evidence in [
        ("train", fit["train_rows"], fit["counts"], "direct_CatBoost_fit.json; class counts"),
        ("early_stop", fit["early_rows"], [None] * 3, "direct_CatBoost_fit.json; count only"),
        *[(role, sum(metrics[role]["selected"]["support"]), metrics[role]["selected"]["support"],
           "selected_metrics.json; support and confusion matrix") for role in ["selection", "test"]],
    ]:
        if role in metrics:
            mat = np.asarray(metrics[role]["selected"]["confusion_matrix"])
            np.testing.assert_array_equal(mat.sum(axis=1), supports)
        rows.append({"role": role, "n": n, **dict(zip(["short_le60", "middle_gt60_le120", "long_gt120_le1440"], supports)),
                     "evidence": evidence, "membership_available": False})
    pd.DataFrame(rows).to_csv(OUT / "catboost_verified_aggregates.csv", index=False, encoding="utf-8-sig")
    return {"sets": rows, "seed_estimator": fit["parameters"]["random_seed"], "best_iteration": fit["best_iteration"],
            "local_historical_db_present": (D / "data/history.sqlite").exists(),
            "original_provenance_dir_present": Path(r"E:\模型yvce\Duration_AB_Strict_20261209").exists(),
            "manifest_missing": [r["path"] for r in files if not r["available"]],
            "manifest_different": [r["path"] for r in files if r["available"] and not r["match"]]}


def legacy_and_documents():
    old = ROOT / "Data_Preparation/08_Final_Data.csv"
    counts, label = Counter(), Counter()
    for f in pd.read_csv(old, usecols=["split", "severity", "duration_min", "weather_missing_n", "precip_isna"],
                         chunksize=300_000):
        counts.update(f.split.value_counts().to_dict())
        label.update({"invalid_severity": int((~f.severity.isin([1,2,3,4])).sum()),
                      "invalid_duration": int((~f.duration_min.between(0,1440)).sum()),
                      "precip_marked_missing": int(f.precip_isna.eq(1).sum())})
    book = load_workbook(ROOT / "Data_Preparation/04_Data_Dictionary.xlsx", read_only=True, data_only=True)
    doc = Document(ROOT / "Data_Preparation/05_Data_Splitting_Report.docx")
    content = {"dictionary_sheets": {s.title: s.max_row for s in book},
               "dictionary_task_rows": {s.title: dict((r[0], r[1]) for r in list(s.values)[-4:]) for s in book if s.title.startswith(("9_", "10_"))},
               "splitting_report_paragraphs": [p.text for p in doc.paragraphs if p.text],
               "splitting_report_tables": [[[c.text for c in row.cells] for row in table.rows] for table in doc.tables]}
    save("office_extract.json", content)
    return {"legacy_split_counts": counts, "legacy_schema": list(pd.read_csv(old, nrows=0)), "legacy_labels": label}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    save("severity_artifact_check.json", severity())
    save("catboost_artifact_check.json", duration())
    save("legacy_artifact_check.json", legacy_and_documents())
    print("model membership, duration package and legacy evidence audited", flush=True)


if __name__ == "__main__":
    main()
