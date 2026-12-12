from collections import Counter
import importlib.util

import numpy as np
import pandas as pd

from .common import OLD_AUDIT, OUT, ROOT, TABLES, digest, read, write, write_csv as csv
from .metrics import cm_metrics, probabilities_metrics


def audit_archives():
    inventory = OUT / "inventory"
    archive = ROOT / "Analysis"
    required = ("data_pipeline_audit", "duration_target_audit", "severity_feature_comparison",
                "severity_final_holdout", "severity_followup", "severity_simplification",
                "severity_operational", "severity_delivery", "severity_queue_replay",
                "severity_queue_choice_audit", "severity_separated_evaluation")
    folders = [archive / name for name in required]
    folders += [archive / name for name in ("severity_stage234", "severity_rolling", "severity_source_audit",
                 "severity_source1", "severity_binary", "severity_retrain", "severity_geo_ablation",
                 "severity_calibration", "severity_class1", "severity_facilities", "severity_priority123",
                 "severity_runtime", "severity_drift_audit", "severity_protected_decision",
                 "severity_conflict_probability", "severity_diagnostic12", "severity_source_probability")]
    folders += [ROOT / name for name in ("best_duration_model", "Data_Preparation", "severity", "spatial_analysis",
                                        "weather_association", "可视化输出/空间分析输出", "可视化输出/气象关联分析输出")]
    rows, files = [], []
    roles = {".npz": "逐行数组", ".gz": "压缩数据或明细", ".csv": "汇总或明细", ".joblib": "可加载模型或预处理器",
             ".cbm": "CatBoost权重", ".py": "代码", ".png": "图表", ".json": "配置或核验",
             ".md": "说明", ".txt": "说明或日志"}
    for folder in folders:
        members = sorted(path for path in folder.rglob("*") if path.is_file() and "__pycache__" not in path.parts)
        suffixes = Counter(p.suffix for p in members)
        rows.append({"folder": folder.relative_to(ROOT).as_posix(), "file_n": len(members),
                     "tables": suffixes[".csv"] + suffixes[".gz"], "array_files": suffixes[".npz"] + suffixes[".npy"],
                     "model_files": suffixes[".joblib"] + suffixes[".cbm"], "python": suffixes[".py"]})
        for p in members:
            files.append({"file": p.relative_to(ROOT).as_posix(), "bytes": p.stat().st_size,
                          "role": roles.get(p.suffix, "其他")})
    csv(inventory / "inventory.csv", rows)
    csv(inventory / "archive_files.csv", files)
    sev = archive / "severity_simplification"
    s1 = archive / "severity_source1"
    svc = archive / "severity_delivery"
    metadata = pd.read_csv(s1 / "evaluation_rows.csv.gz", usecols=["base_row", "period"])
    simplified_lock = read(sev / "selection_lock.json")
    threshold = simplified_lock["threshold"]
    model_hash = digest(sev / "model.joblib")
    tree_threshold = read(s1 / "lock.json")["thresholds"]["source1_specific"]
    recs = []
    with np.load(sev / "predictions.npz") as logit, np.load(s1 / "predictions.npz") as tree:
        np.testing.assert_array_equal(logit["base_row"], metadata.base_row)
        np.testing.assert_array_equal(tree["base_row"], metadata.base_row)
        t = logit["true"] == 4
        for name, preds, cut in (("archive_logistic", logit["simplified"], threshold),
                                 ("archive_tree", tree["source1_specific"], tree_threshold)):
            for period, indexes in metadata.groupby("period", sort=False).indices.items():
                p = preds[indexes]
                m = probabilities_metrics(t[indexes].astype(int), np.column_stack([1-p, p]), p >= cut, "severity")
                recs.append({"period": period, "method": name, **m})
    write(inventory / "severity_archive_recomputed.json", recs)
    holdout = archive / "severity_final_holdout"
    with np.load(holdout / "predictions.npz") as data:
        arrays = {name: list(data[name].shape) for name in data.files}
    duration = read(ROOT / "best_duration_model" / "evaluation" / "selected_metrics.json")
    confusion = np.asarray(duration["test"]["selected"]["confusion_matrix"])
    reconstructed = cm_metrics(confusion)
    np.testing.assert_allclose(reconstructed["macro_f1"], duration["test"]["selected"]["macro_F1"])
    np.testing.assert_allclose(reconstructed["accuracy"], duration["test"]["selected"]["accuracy"])
    np.testing.assert_allclose(reconstructed["precision"], duration["test"]["selected"]["precision"])
    np.testing.assert_allclose(reconstructed["recall"], duration["test"]["selected"]["recall"])
    gate = read(OUT / "diagnostics" / "data_audit.json")
    report = {"archived_severity": {"frozen_threshold": threshold, "model_sha256": model_hash,
                                   "rows_verified": len(metadata), "model_replay_cases": len(read(svc / "replay_catalog.json")["cases"]),
                                   "final_holdout_arrays": arrays}, "archived_duration": duration,
              "archived_duration_reconstructed_from_confusion": reconstructed,
              "duration_membership_reconciled": False, "net_difference": gate["catboost_test_net_delta"]}
    write(inventory / "archive_model_checks.json", report)
    return report
