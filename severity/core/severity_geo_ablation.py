"""One full unweighted ablation: remove county/city/ZIP, retain state/coordinates.

Run: python -u -c "import severity_geo_ablation as s; s.main()"
Reference is the 40-feature facility model, not the older 28-feature baseline.
"""
from severity import ROOT, source_path
import json
from pathlib import Path
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, log_loss, average_precision_score

from severity_stage234 import sha256


REF = ROOT / "Analysis/severity_facilities"
BASE = ROOT / "Analysis/severity_class1"
OUT = ROOT / "Analysis/severity_geo_ablation"
REMOVED = ["county", "city", "zipcode"]


class ReducedGeographyInputs:
    def __init__(self, original):
        self.original = original
        self.columns = [c for c in original.columns if c not in REMOVED]
        self.keep = [original.columns.index(c) for c in self.columns]
        self.categorical = [self.columns.index(c) for c in original.baseline.levels if c not in REMOVED]

    def encode(self, raw):
        # Removed inputs need not be supplied and cannot influence retained features.
        data = raw.copy()
        for name in REMOVED:
            data[name] = "unknown"
        return self.original.encode(data)[:, self.keep]

    def predict_proba(self, model, raw):
        return model.predict_proba(pd.DataFrame(self.encode(raw), columns=self.columns))


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
        default=lambda x: x.item() if isinstance(x, np.generic) else str(x)), encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source_model = REF / "lightgbm_full_none_facilities.joblib"
    original_hash = sha256(source_model)
    source_protocol = json.loads((REF / "protocol.json").read_text(encoding="utf-8"))
    assert sha256(ROOT / "Data_Preparation/08_Severity_Data.csv") == source_protocol["data_sha256"]
    reference = joblib.load(source_model)
    encoder = ReducedGeographyInputs(reference["inputs"])
    assert len(encoder.columns) == 37 and set(REMOVED).isdisjoint(encoder.columns)
    assert {"state", "start_lat", "start_lng"}.issubset(encoder.columns)
    x, truth, rowids = {}, {}, {}
    for split in ["train", "val"]:
        old = np.load(REF / f"{split}_features.npy", mmap_mode="r")
        x[split] = np.lib.format.open_memmap(OUT / f"{split}_features.npy", mode="w+", dtype="float64", shape=(len(old),37))
        for i in range(0,len(old),50_000):
            x[split][i:i+50_000] = old[i:i+50_000][:,encoder.keep]
        x[split].flush()
        truth[split] = np.load(BASE / f"{split}_labels.npy", mmap_mode="r")
        rowids[split] = np.load(BASE / f"{split}_rowids.npy", mmap_mode="r")
        assert len(x[split]) == len(truth[split]) == len(rowids[split])
    protocol = {"date":"2026-12-07", "experiment":"explicit geography ablation from 40-feature facility reference",
        "reference_artifact":source_model.relative_to(ROOT).as_posix(),"reference_sha256":original_hash,
        "data_sha256":source_protocol["data_sha256"],"code_sha256":sha256(Path(__file__)),
        "removed_features":REMOVED,"retained_features":encoder.columns,
        "training_rows":len(truth["train"]),"validation_rows":len(truth["val"]),
        "params":reference["model"].get_params(),
        "controls":"same rows, labels, every retained encoded feature, weather preparation, facilities, parameters, seed and argmax; no weighting/tuning/early stopping",
        "scope_limit":"single seed; retained weather may carry indirect geography, including prior county-month imputation. Only explicit county/city/ZIP columns removed; no weather refit.",
        "test":"not predicted","platform":"upstream weather preparation still required"}
    dump("protocol.json",protocol)
    print("Protocol frozen; training 37 features with state and coordinates retained",flush=True)
    model = lgb.LGBMClassifier(**reference["model"].get_params())
    begin = time.perf_counter()
    model.fit(pd.DataFrame(x["train"],columns=encoder.columns,copy=False),truth["train"],categorical_feature=encoder.categorical)
    fit_seconds = time.perf_counter()-begin
    probability = np.concatenate([model.predict_proba(pd.DataFrame(x["val"][i:i+30_000],columns=encoder.columns,copy=False))
        for i in range(0,len(truth["val"]),30_000)])
    assert model.classes_.tolist() == [1,2,3,4]
    assert np.isfinite(probability).all() and np.allclose(probability.sum(axis=1),1)
    predicted = model.classes_[probability.argmax(axis=1)]
    y = truth["val"]
    report = classification_report(y,predicted,labels=[1,2,3,4],output_dict=True,zero_division=0)
    pd.DataFrame(report).T.to_csv(OUT / "classification.csv")
    pd.DataFrame(confusion_matrix(y,predicted,labels=[1,2,3,4]),index=[1,2,3,4],columns=[1,2,3,4]).to_csv(OUT / "confusion.csv")
    np.savez_compressed(OUT / "validation.npz",task_row=rowids["val"],true=y,predicted=predicted,probabilities=probability)
    artifact = OUT / "lightgbm_full_none_facilities_state_coords.joblib"
    joblib.dump({"model":model,"inputs":encoder,"labels":[1,2,3,4],"status":"research candidate; upstream weather required"},artifact,compress=3)
    loaded = joblib.load(artifact)
    np.testing.assert_allclose(loaded["model"].predict_proba(pd.DataFrame(x["val"][:20],columns=encoder.columns)),probability[:20])
    raw = pd.read_csv(ROOT / "Data_Preparation/08_Severity_Data.csv",nrows=20,dtype={"zipcode":"string"})
    assert raw.split.eq("train").all()
    np.testing.assert_array_equal(loaded["inputs"].encode(raw),x["train"][:20])
    dropped = raw.drop(columns=REMOVED)
    changed = raw.assign(county="arbitrary_county",city="arbitrary_city",zipcode="99999")
    np.testing.assert_array_equal(loaded["inputs"].encode(dropped),loaded["inputs"].encode(changed))
    np.testing.assert_allclose(loaded["inputs"].predict_proba(loaded["model"],dropped),loaded["inputs"].predict_proba(loaded["model"],changed))
    metrics = {"version":"lightgbm_full_none_facilities_state_coords","macro_f1":report["macro avg"]["f1-score"],
        "accuracy":float((predicted==y).mean()),"log_loss":log_loss(y,probability,labels=[1,2,3,4]),
        "class1_tp":int(((y==1)&(predicted==1)).sum()),"class1_fp":int(((y!=1)&(predicted==1)).sum()),
        "class1_precision":report["1"]["precision"],"class1_recall":report["1"]["recall"],
        "class1_ap":average_precision_score(y==1,probability[:,0]),"fit_seconds":fit_seconds,"model_MB":artifact.stat().st_size/1e6}
    dump("metrics.json",metrics)
    prior = pd.read_csv(REF / "classification.csv",index_col=0)
    comparisons=[]
    for label in ["1","2","3","4"]:
        for metric in ["precision","recall","f1-score"]:
            comparisons.append({"label":label,"metric":metric,"facilities_full_geo":prior.loc[label,metric],
                "state_coords_only":report[label][metric],"delta":report[label][metric]-prior.loc[label,metric]})
    pd.DataFrame(comparisons).to_csv(OUT / "per_class_comparison.csv",index=False)
    with np.load(REF / "validation.npz") as before:
        assert np.array_equal(before["task_row"],rowids["val"]) and np.array_equal(before["true"],y)
        a=before["predicted"]
        paired={"class1_recovered":int(((y==1)&(a!=1)&(predicted==1)).sum()),
            "class1_lost":int(((y==1)&(a==1)&(predicted!=1)).sum()),
            "new_false_class1":int(((y!=1)&(a!=1)&(predicted==1)).sum()),
            "removed_false_class1":int(((y!=1)&(a==1)&(predicted!=1)).sum())}
    dump("paired_class1_effect.json",paired)
    old_metrics=json.loads((REF / "metrics.json").read_text())
    pd.DataFrame([{ "metric":m,"full_geography":old_metrics[m],"state_coords_only":metrics[m],"delta":metrics[m]-old_metrics[m]}
        for m in ["macro_f1","accuracy","log_loss","class1_tp","class1_fp","class1_ap","model_MB"]]).to_csv(OUT / "comparison.csv",index=False)
    pd.DataFrame({"feature":encoder.columns,"gain":model.booster_.feature_importance(importance_type="gain")}).sort_values("gain",ascending=False).to_csv(OUT / "importance.csv",index=False)
    assert sha256(source_model)==original_hash
    dump("verification.json",{"removed_county_city_zip":True,"retained_state_and_coordinates":True,
        "same_cohort_and_retained_features":True,"same_validation_rows_and_labels":True,
        "raw_inputs_and_reloaded_encoder_match_cached_features":True,
        "removing_or_mutating_removed_fields_does_not_change_prediction":True,
        "reference_model_hash_unchanged":True,"test_not_predicted":True})
    lines=["地理字段消融：仅保留州与经纬度", "",
        "直接对照为上一轮40特征道路设施模型；本轮同时移除county/city/zipcode，保留state/start_lat/start_lng，其他37列与上一轮逐列一致。",
        "训练1907547条，验证669802条，固定原LightGBM参数与随机种子，不加权，不调参，不改变设施、天气或原划分。",
        "本轮指标："+json.dumps(metrics,ensure_ascii=False,indent=2),
        "相对道路设施完整版：",pd.read_csv(OUT / "comparison.csv").round(6).to_string(index=False),
        "逐类比较：",pd.DataFrame(comparisons).round(6).to_string(index=False),
        "1级成对收益/代价："+json.dumps(paired,ensure_ascii=False),
        "限制：一次同时移除三个字段，只能判断整体增量，不能确定其中哪个字段有益或有害；单种子固定参数未充分调优。",
        "既有天气县/月填补保持一致，仍可能保留间接地理信息；本轮仅消融显式模型输入。colsample_bytree=0.9保持不变，但列数变化也会改变每棵树抽样的特征组合。",
        "现模型不要求提供被移除的三个原始字段；但原始天气填补仍是独立上游依赖，不能据此称为完整平台部署包。",
        "一致性核验：相同记录/标签，保留特征相同，移除或任意改变县/城市/邮编不影响新模型预测，模型重载一致，原对照文件未变。",
        "未预测测试集，未替换既有基线；成果作为独立研究版本保存。",
        '复现：python -u -c "import severity_geo_ablation as s; s.main()"；覆盖本实验目录同名输出。']
    (OUT / "report.txt").write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps(metrics),flush=True)


if __name__ == "__main__":
    raise SystemExit('Run: python -u -c "import severity_geo_ablation as s; s.main()"')
