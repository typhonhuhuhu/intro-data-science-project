"""One fixed-parameter full-training facility increment over retained F-B baseline.

Run: python -u -c "import severity_facilities as s; s.main()"
"""
from severity import ROOT, source_path
import hashlib
import json
from pathlib import Path
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, log_loss, average_precision_score

from severity_stage234 import FACILITIES, sha256


BASE = ROOT / "Analysis/severity_class1"
OUT = ROOT / "Analysis/severity_facilities"
DATA = ROOT / "Data_Preparation/08_Severity_Data.csv"


class FacilityInputs:
    """Reuse every baseline feature/encoding unchanged, append 12 observed flags."""
    def __init__(self, baseline_inputs):
        self.baseline = baseline_inputs
        self.columns = baseline_inputs.columns + FACILITIES
        self.categorical = baseline_inputs.categorical

    def encode(self, raw):
        flags = raw[FACILITIES].to_numpy(dtype=float)
        if not np.isfinite(flags).all() or not np.isin(flags, [0, 1]).all():
            raise ValueError("Facility values must be observed 0/1; unknown is not automatically zero")
        return np.column_stack([self.baseline.encode(raw), flags])

    def predict_proba(self, model, raw):
        return model.predict_proba(pd.DataFrame(self.encode(raw), columns=self.columns))


def dump(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2,
        default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item() if isinstance(x, np.generic) else str(x)), encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    registry = json.loads((BASE / "baseline_registry.json").read_text())
    entry = next(m for m in registry["models"] if m["version"] == "lightgbm_full_none")
    assert sha256(ROOT / entry["artifact"]) == entry["sha256"]
    original_protocol = json.loads((BASE / "protocol.json").read_text())
    assert sha256(DATA) == original_protocol["data_sha256"]
    baseline = joblib.load(ROOT / entry["artifact"])
    encoder = FacilityInputs(baseline["inputs"])
    old, x, y, rowids, offsets = {}, {}, {}, {}, {"train":0, "val":0}
    counts = []
    for split in ["train", "val"]:
        old[split] = np.load(BASE / f"{split}_features.npy", mmap_mode="r")
        y[split] = np.load(BASE / f"{split}_labels.npy", mmap_mode="r")
        rowids[split] = np.load(BASE / f"{split}_rowids.npy", mmap_mode="r")
        x[split] = np.lib.format.open_memmap(OUT / f"{split}_features.npy", mode="w+", dtype="float64",
                                             shape=(len(y[split]), len(encoder.columns)))
    # Validate same rows, labels, all 28 old features, and observed binary facilities.
    for chunk in pd.read_csv(DATA, chunksize=50_000, dtype={"zipcode": "string"}):
        for split in ["train", "val"]:
            raw = chunk.loc[chunk.split.eq(split)]
            if raw.empty:
                continue
            begin, end = offsets[split], offsets[split] + len(raw)
            assert np.array_equal(raw.index, rowids[split][begin:end])
            assert np.array_equal(raw.severity, y[split][begin:end])
            encoded = encoder.encode(raw)
            np.testing.assert_array_equal(encoded[:, :28], old[split][begin:end])
            x[split][begin:end] = encoded
            for col in FACILITIES:
                counts.append({"split": split, "feature": col, "n":len(raw), "ones": int(raw[col].sum())})
            offsets[split] = end
    for split in x:
        assert offsets[split] == len(y[split])
        x[split].flush()
    pd.DataFrame(counts).groupby(["split", "feature"])[["n", "ones"]].sum().to_csv(OUT / "facility_coverage.csv")
    params = baseline["model"].get_params()
    protocol = {"date":"2026-12-07", "experiment":"F-B -> F-D, one facility increment",
        "baseline":entry, "data_sha256":original_protocol["data_sha256"],
        "code_sha256":sha256(Path(__file__)), "training_rows":len(y["train"]), "validation_rows":len(y["val"]),
        "previous_features":encoder.baseline.columns, "added_features":FACILITIES,
        "total_feature_count":len(encoder.columns), "params":params,
        "controls":"same rows, labels, weather values, geographical fields and baseline encoding; same parameters and seed; no weighting/search/early stopping/calibration",
        "test":"not predicted", "scope":"single-seed retrospective validation; no geographical ablation, no street feature, baseline retained",
        "platform_limit":"unknown facilities must not be silently mapped to zero; research bundle depends on upstream weather preparation"}
    dump("protocol.json", protocol)
    print("Protocol frozen; training one full unweighted 40-feature model", flush=True)
    model = lgb.LGBMClassifier(**params)
    begin = time.perf_counter()
    model.fit(pd.DataFrame(x["train"], columns=encoder.columns, copy=False), y["train"], categorical_feature=encoder.categorical)
    fit_seconds = time.perf_counter() - begin
    probability = np.concatenate([model.predict_proba(pd.DataFrame(x["val"][i:i+30_000], columns=encoder.columns, copy=False))
        for i in range(0,len(y["val"]),30_000)])
    assert model.classes_.tolist() == [1,2,3,4]
    assert np.isfinite(probability).all() and np.allclose(probability.sum(axis=1), 1)
    predicted = model.classes_[probability.argmax(axis=1)]
    truth = y["val"]
    report = classification_report(truth,predicted,labels=[1,2,3,4],output_dict=True,zero_division=0)
    pd.DataFrame(report).T.to_csv(OUT / "classification.csv")
    pd.DataFrame(confusion_matrix(truth,predicted,labels=[1,2,3,4]),index=[1,2,3,4],columns=[1,2,3,4]).to_csv(OUT / "confusion.csv")
    np.savez_compressed(OUT / "validation.npz",task_row=rowids["val"],true=truth,predicted=predicted,probabilities=probability)
    artifact = OUT / "lightgbm_full_none_facilities.joblib"
    joblib.dump({"model":model,"inputs":encoder,"labels":[1,2,3,4],"status":"research candidate; upstream weather required"},artifact,compress=3)
    loaded = joblib.load(artifact)
    np.testing.assert_allclose(loaded["model"].predict_proba(pd.DataFrame(x["val"][:20],columns=encoder.columns)),probability[:20])
    record = {"version":"lightgbm_full_none_facilities", "macro_f1":report["macro avg"]["f1-score"],
        "accuracy":float((truth==predicted).mean()),"log_loss":log_loss(truth,probability,labels=[1,2,3,4]),
        "class1_precision":report["1"]["precision"],"class1_recall":report["1"]["recall"],
        "class1_tp":int(((truth==1)&(predicted==1)).sum()),"class1_fp":int(((truth!=1)&(predicted==1)).sum()),
        "class1_ap":average_precision_score(truth==1,probability[:,0]),"fit_seconds":fit_seconds,"model_MB":artifact.stat().st_size/1e6}
    dump("metrics.json",record)
    pd.DataFrame({"feature":encoder.columns,"split_count":model.feature_importances_,
        "gain":model.booster_.feature_importance(importance_type="gain")}).sort_values("gain",ascending=False).to_csv(OUT / "importance.csv",index=False)
    with np.load(BASE / "lightgbm_full_none_validation.npz") as b:
        assert np.array_equal(b["task_row"],rowids["val"]) and np.array_equal(b["true"],truth)
        # Recompute baseline sample predictions to verify cached prefix remains faithful.
        with __import__('warnings').catch_warnings():
            __import__('warnings').simplefilter('ignore', UserWarning)
            np.testing.assert_allclose(baseline["model"].predict_proba(old["val"][:20]),b["probabilities"][:20])
        prior_pred = b["predicted"].copy()
    paired = {"class1_recovered":int(((truth==1)&(prior_pred!=1)&(predicted==1)).sum()),
        "class1_lost":int(((truth==1)&(prior_pred==1)&(predicted!=1)).sum()),
        "new_false_class1":int(((truth!=1)&(prior_pred!=1)&(predicted==1)).sum()),
        "removed_false_class1":int(((truth!=1)&(prior_pred==1)&(predicted!=1)).sum())}
    dump("paired_class1_effect.json",paired)
    prior = pd.read_csv(BASE / "lightgbm_full_none_classification.csv",index_col=0)
    comparison = []
    for label in ["1","2","3","4"]:
        for metric in ["precision","recall","f1-score"]:
            comparison.append({"label":label,"metric":metric,"baseline":prior.loc[label,metric],
                "facilities":report[label][metric],"delta":report[label][metric]-prior.loc[label,metric]})
    pd.DataFrame(comparison).to_csv(OUT / "per_class_comparison.csv",index=False)
    original = pd.read_csv(BASE / "results.csv").set_index("version").loc["lightgbm_full_none"]
    lines = ["道路设施增量单轮训练报告", "",
        "同样1907547条训练、669802条验证，天气和地理输入逐条保持一致；原28列编码与保存基线数组完全一致。",
        "增加12项设施及周边POI布尔字段："+", ".join(FACILITIES),
        "共40个编码前特征，未删除或改变地理字段，未加入街道；使用保留基线的同一套LightGBM参数和种子，不加权、不调参、不早停。",
        "基线Macro-F1："+str(original.macro_f1), "增量结果："+json.dumps(record,ensure_ascii=False,indent=2),
        "Macro-F1变化："+str(record["macro_f1"]-original.macro_f1),
        "Log loss变化（负为改善）："+str(record["log_loss"]-original.log_loss),
        "逐类比较：",pd.DataFrame(comparison).round(6).to_string(index=False),
        "同一记录上的1级收益/代价："+json.dumps(paired,ensure_ascii=False),
        "限制：单轮单种子，只能判断固定配置下的增量；feature_fraction保持0.9，新增字段也会改变每棵树的抽样特征组合。",
        "设施特征重要性只表示模型使用情况，不等于因果作用；可能存在设施/位置/来源代理关系。",
        "平台需要实际获取设施标记，未知不等于0；现模型包仍依赖上游天气处理。",
        "原全量基线文件校验值保持一致，未计算测试集预测，尚未将新版本替换为正式基线。",
        "协议protocol.json、研究模型joblib、validation.npz、逐类指标/混淆矩阵及设施覆盖率均已保存。",
        '复现：python -u -c "import severity_facilities as s; s.main()"；会覆盖本目录同名输出。']
    (OUT / "report.txt").write_text("\n".join(lines),encoding="utf-8")
    assert sha256(ROOT / entry["artifact"]) == entry["sha256"]
    dump("verification.json", {"all_previous_28_features_identical_rowwise":True,
        "same_train_val_rows_and_targets":True,"facility_values_observed_binary":True,
        "baseline_artifact_hash_unchanged":True,"reloaded_predictions_match":True,"test_not_predicted":True})
    print(json.dumps(record),flush=True)


if __name__ == "__main__":
    raise SystemExit('Run: python -u -c "import severity_facilities as s; s.main()"')
