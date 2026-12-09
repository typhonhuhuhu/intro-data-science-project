"""Sequential tuning -> single-geography ablations -> CatBoost challenge.

Run: python -u -c "import severity_priority123 as s; s.main()"
Models are selected on a training-period 2020Q4 fold. Test is never predicted.
"""
from severity import ROOT, source_path
import gc
import itertools
import json
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, log_loss, average_precision_score

from severity_stage234 import FACILITIES, NativeCategories, frame_base, sha256, SEED
from severity_class1 import CompactInputs
from severity_facilities import FacilityInputs
from severity_rolling import load_period, refit_weather


OUT = ROOT / "Analysis/severity_priority123"
REF = ROOT / "Analysis/severity_facilities"
BASE = ROOT / "Analysis/severity_class1"
ROLL = ROOT / "Analysis/severity_rolling"
sys.path.insert(0, str(ROOT / "Analysis/model123_vendor"))


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2,
        default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x)),encoding="utf-8")


def full_frame(raw):
    return pd.concat([frame_base(raw),raw[FACILITIES]],axis=1)


class SubsetInputs:
    def __init__(self, original, removed=()):
        self.original=original
        self.removed=list(removed)
        self.columns=[c for c in original.columns if c not in removed]
        self.keep=[original.columns.index(c) for c in self.columns]
        self.categorical=[self.columns.index(c) for c in original.baseline.levels if c not in removed]

    def encode(self,raw):
        raw=raw.copy()
        for name in self.removed:
            raw[name]="unknown"
        return self.original.encode(raw)[:,self.keep]

    def predict_proba(self,model,raw):
        return model.predict_proba(pd.DataFrame(self.encode(raw),columns=self.columns))


class CatInputs:
    def __init__(self, original):
        self.original=original
        self.columns=original.columns
        self.categories=list(original.baseline.levels)

    def decode(self,array):
        frame=pd.DataFrame(array,columns=self.columns,copy=True)
        for col in self.categories:
            values=np.array(self.original.baseline.levels[col],dtype=object)
            frame[col]=values[array[:,self.columns.index(col)].astype(int)]
        return frame

    def predict_proba(self,model,raw):
        return model.predict_proba(self.decode(self.original.encode(raw)))


def metric_values(truth, probability):
    prediction=np.array([1,2,3,4])[probability.argmax(axis=1)]
    report=classification_report(truth,prediction,labels=[1,2,3,4],zero_division=0,output_dict=True)
    item={"macro_f1":report["macro avg"]["f1-score"],"accuracy":float(np.mean(truth==prediction)),
        "log_loss":log_loss(truth,probability,labels=[1,2,3,4]),
        "class1_tp":int(((truth==1)&(prediction==1)).sum()),"class1_fp":int(((truth!=1)&(prediction==1)).sum()),
        "class1_ap":average_precision_score(truth==1,probability[:,0]) if (truth==1).any() else None}
    for label in [1,2,3,4]:
        for m in ["precision","recall","f1-score"]:
            item[f"class{label}_{m}"]=report[str(label)][m]
    return item,report,prediction


def prepare_inner():
    print("Preparing inner fold: train before2020-10, validate2020Q4; refit weather",flush=True)
    index=json.loads((ROLL/"cache_index.json").read_text())
    train=load_period(index,"2016-01-01","2020-10-01",training=True)
    val=load_period(index,"2020-10-01","2021-01-01")
    # Facility flags were not needed by F-B rolling cache; recover them through
    # audited base-row -> task-row -> retained full-training row mappings.
    trace=[]
    for chunk in pd.read_csv(BASE.parent/"severity_stage234/trace.csv.gz",usecols=["base_row","task_row","split"],chunksize=200_000):
        trace.append(chunk.loc[chunk.split.eq("train"),["base_row","task_row"]])
    mapping=pd.concat(trace).set_index("base_row").task_row
    train_rows=np.load(BASE/"train_rowids.npy",mmap_mode="r")
    feature_data=np.load(REF/"train_features.npy",mmap_mode="r")
    labels=np.load(BASE/"train_labels.npy",mmap_mode="r")
    positions=pd.Index(train_rows)
    flags=[]
    for raw in [train,val]:
        pos=positions.get_indexer(mapping.reindex(raw.base_row).to_numpy())
        assert (pos>=0).all() and np.array_equal(raw.severity,labels[pos])
        flags.append(feature_data[pos,28:].copy())
    assert train.end_time.lt("2020-10-01").all()
    assert train.start_time.lt("2020-10-01").all()
    assert val.start_time.ge("2020-10-01").all() and val.start_time.lt("2021-01-01").all()
    a,b,fills=refit_weather(train,val)
    del train,val,trace,mapping,feature_data,positions
    gc.collect()
    for raw,values in zip([a,b],flags):
        for i,col in enumerate(FACILITIES):
            raw[col]=values[:,i].astype("int8")
    assert np.isin(flags[0],[0,1]).all() and np.isin(flags[1],[0,1]).all()
    small=CompactInputs()
    frame=frame_base(a)
    native=NativeCategories().fit(frame)
    small.columns=frame.columns.tolist()
    small.levels=native.levels
    small.categorical=[small.columns.index(c) for c in small.levels]
    encoder=FacilityInputs(small)
    del frame,native,flags
    for split,raw in [("inner_train",a),("inner_val",b)]:
        data=np.lib.format.open_memmap(OUT/f"{split}_features.npy",mode="w+",dtype="float64",shape=(len(raw),40))
        for i in range(0,len(raw),40_000):
            data[i:i+40_000]=encoder.encode(raw.iloc[i:i+40_000])
        data.flush()
        np.save(OUT/f"{split}_labels.npy",raw.severity.to_numpy())
        np.save(OUT/f"{split}_base_rows.npy",raw.base_row.to_numpy())
    b.head(20).to_csv(OUT/"inner_validation_examples.csv",index=False)
    joblib.dump(encoder,OUT/"inner_inputs.joblib",compress=3)
    pd.DataFrame(fills).to_csv(OUT/"inner_weather_fills.csv",index=False)
    dump("inner_cohort.json",{"n_train":len(a),"n_val":len(b),"train_class1":int(a.severity.eq(1).sum()),
        "val_class1":int(b.severity.eq(1).sum()),"train_max_end":str(a.end_time.max()),
        "facilities_restored_from_verified_original_values":True,
        "weather":"refit per training fold; frozen training-only station reference; no validation observations used"})
    del a,b,encoder
    gc.collect()


def inner_arrays():
    return (np.load(OUT/"inner_train_features.npy",mmap_mode="r"),np.load(OUT/"inner_val_features.npy",mmap_mode="r"),
            np.load(OUT/"inner_train_labels.npy",mmap_mode="r"),np.load(OUT/"inner_val_labels.npy",mmap_mode="r"),
            joblib.load(OUT/"inner_inputs.joblib"))


def predict_lgb(model,array,columns):
    return np.concatenate([model.predict_proba(pd.DataFrame(array[i:i+30_000],columns=columns,copy=False))
        for i in range(0,len(array),30_000)])


def tune_lgb(params):
    x,v,y,z,encoder=inner_arrays()
    results=[]
    configs=[("control_200",31,100,200,False)]+[
        (f"leaves{leaf}_min{minimum}",leaf,minimum,600,True)
        for leaf,minimum in itertools.product([31,63,127],[100,300,1000])]
    for name,leaf,minimum,rounds,stopping in configs:
        print("STEP1 inner candidate "+name,flush=True)
        config={**params,"num_leaves":leaf,"min_child_samples":minimum,"n_estimators":rounds}
        model=lgb.LGBMClassifier(**config)
        begin=time.perf_counter()
        kwargs={}
        if stopping:
            kwargs={"eval_set":[(pd.DataFrame(v,columns=encoder.columns,copy=False),z)],"eval_metric":"multi_logloss",
                "callbacks":[lgb.early_stopping(40,first_metric_only=True,verbose=False)]}
        model.fit(pd.DataFrame(x,columns=encoder.columns,copy=False),y,categorical_feature=encoder.categorical,**kwargs)
        probability=predict_lgb(model,v,encoder.columns)
        metrics,_,_=metric_values(z,probability)
        result={"candidate":name,"num_leaves":leaf,"min_child_samples":minimum,
            "selected_rounds":int(model.best_iteration_ or rounds),"fit_eval_seconds":time.perf_counter()-begin,**metrics}
        results.append(result)
        pd.DataFrame(results).to_csv(OUT/"step1_inner_search.csv",index=False)
        print(json.dumps(result),flush=True)
        del model,probability
        gc.collect()
    # Include the untouched control: optimization is not forced to choose a worse configuration.
    table=pd.DataFrame(results).sort_values(["macro_f1","log_loss","selected_rounds"],ascending=[False,True,True])
    selected=table.iloc[0]
    chosen={**params,"num_leaves":int(selected.num_leaves),"min_child_samples":int(selected.min_child_samples),
        "n_estimators":int(selected.selected_rounds)}
    dump("step1_selected.json",{"candidate":selected.candidate,"params":chosen,"inner_metrics":selected.to_dict()})
    return chosen


def evaluate_full(name,model,inputs,probability,fit_seconds,extra=None):
    truth=np.load(BASE/"val_labels.npy",mmap_mode="r")
    rowids=np.load(BASE/"val_rowids.npy",mmap_mode="r")
    assert model.classes_.tolist()==[1,2,3,4]
    assert np.isfinite(probability).all() and np.allclose(probability.sum(axis=1),1)
    metrics,report,predicted=metric_values(truth,probability)
    pd.DataFrame(report).T.to_csv(OUT/f"{name}_classification.csv")
    pd.DataFrame(confusion_matrix(truth,predicted,labels=[1,2,3,4]),index=[1,2,3,4],columns=[1,2,3,4]).to_csv(OUT/f"{name}_confusion.csv")
    np.savez_compressed(OUT/f"{name}_validation.npz",task_row=rowids,true=truth,predicted=predicted,probabilities=probability)
    artifact=OUT/f"{name}.joblib"
    joblib.dump({"model":model,"inputs":inputs,"status":"research; weather preparation upstream"},artifact,compress=3)
    loaded=joblib.load(artifact)
    raw=pd.read_csv(ROOT/"Data_Preparation/08_Severity_Data.csv",nrows=20,dtype={"zipcode":"string"})
    np.testing.assert_allclose(loaded["inputs"].predict_proba(loaded["model"],raw),inputs.predict_proba(model,raw),rtol=1e-10,atol=1e-12)
    record={"version":name,"fit_seconds":fit_seconds,"model_MB":artifact.stat().st_size/1e6,**metrics,**(extra or {})}
    existing=pd.read_csv(OUT/"full_results.csv").to_dict("records") if (OUT/"full_results.csv").exists() else []
    existing=[r for r in existing if r["version"]!=name]+[record]
    pd.DataFrame(existing).to_csv(OUT/"full_results.csv",index=False)
    print("FULL "+json.dumps(record),flush=True)
    return record


def full_lgb(name,params,original,removed=()):
    print("Full training "+name,flush=True)
    inputs=SubsetInputs(original,removed)
    x=np.load(REF/"train_features.npy",mmap_mode="r")
    v=np.load(REF/"val_features.npy",mmap_mode="r")
    y=np.load(BASE/"train_labels.npy",mmap_mode="r")
    data=x if not removed else x[:,inputs.keep]
    model=lgb.LGBMClassifier(**params)
    begin=time.perf_counter()
    model.fit(pd.DataFrame(data,columns=inputs.columns,copy=False),y,categorical_feature=inputs.categorical)
    elapsed=time.perf_counter()-begin
    del data
    probability=np.concatenate([model.predict_proba(pd.DataFrame(v[i:i+30_000][:,inputs.keep],columns=inputs.columns))
        for i in range(0,len(v),30_000)])
    record=evaluate_full(name,model,inputs,probability,elapsed,{"removed":",".join(removed),"seed":params["random_state"]})
    # Explicitly verify the removed raw column cannot affect an ablated model.
    if removed:
        raw=pd.read_csv(ROOT/"Data_Preparation/08_Severity_Data.csv",nrows=20,dtype={"zipcode":"string"})
        altered=raw.assign(**{c:"arbitrary_value" for c in removed})
        np.testing.assert_array_equal(inputs.encode(raw.drop(columns=list(removed))),inputs.encode(altered))
    del model,probability
    gc.collect()
    return record


def catboost_challenge(original):
    from catboost import CatBoostClassifier, Pool
    x,v,y,z,fold_encoder=inner_arrays()
    decoded=CatInputs(fold_encoder)
    print("STEP3 constructing CatBoost training pool",flush=True)
    training=Pool(decoded.decode(x),label=y,cat_features=decoded.categories)
    validation=Pool(decoded.decode(v),label=z,cat_features=decoded.categories)
    candidates=[]
    for depth in [6,8]:
        print(f"STEP3 CatBoost inner depth{depth}",flush=True)
        begin=time.perf_counter()
        config={"iterations":400,"depth":depth,"learning_rate":.05,"l2_leaf_reg":3,
            "loss_function":"MultiClass","eval_metric":"MultiClass","random_seed":SEED,
            "thread_count":6,"max_ctr_complexity":1,"counter_calc_method":"SkipTest",
            "used_ram_limit":"3gb","allow_writing_files":False,
            "task_type":"GPU","devices":"0","gpu_ram_part":.75,"border_count":254}
        model=CatBoostClassifier(**config)
        model.fit(training,eval_set=validation,early_stopping_rounds=40,use_best_model=True,verbose=100)
        metrics,_,_=metric_values(z,model.predict_proba(validation))
        row={"depth":depth,"selected_rounds":model.tree_count_,"fit_eval_seconds":time.perf_counter()-begin,**metrics}
        candidates.append(row)
        pd.DataFrame(candidates).to_csv(OUT/"step3_catboost_inner.csv",index=False)
        print(json.dumps(row),flush=True)
        del model
        gc.collect()
    selected=pd.DataFrame(candidates).sort_values(["macro_f1","log_loss"],ascending=[False,True]).iloc[0]
    config.update(depth=int(selected.depth),iterations=int(selected.selected_rounds))
    dump("step3_selected.json",{"params":config,"inner_metrics":selected.to_dict()})
    del training,validation,x,v
    gc.collect()
    inputs=CatInputs(original)
    x=np.load(REF/"train_features.npy",mmap_mode="r")
    y=np.load(BASE/"train_labels.npy",mmap_mode="r")
    v=np.load(REF/"val_features.npy",mmap_mode="r")
    print("STEP3 full CatBoost training",flush=True)
    pool=Pool(inputs.decode(x),label=y,cat_features=inputs.categories)
    model=CatBoostClassifier(**config)
    begin=time.perf_counter()
    model.fit(pool,verbose=100)
    elapsed=time.perf_counter()-begin
    del pool
    gc.collect()
    probability=np.concatenate([model.predict_proba(inputs.decode(v[i:i+30_000])) for i in range(0,len(v),30_000)])
    evaluate_full("step3_catboost_full",model,inputs,probability,elapsed,{"depth":int(selected.depth)})


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    reference=joblib.load(REF/"lightgbm_full_none_facilities.joblib")
    source=json.loads((REF/"protocol.json").read_text())
    assert sha256(ROOT/"Data_Preparation/08_Severity_Data.csv")==source["data_sha256"]
    model_hash=sha256(REF/"lightgbm_full_none_facilities.joblib")
    protocol={"date":"2026-12-07","order":["step1_tune","step2_one_field_ablation","step3_catboost"],
        "code_sha256":sha256(Path(__file__)),"reference_sha256":model_hash,"data_sha256":source["data_sha256"],
        "inner_fold":"2016-before2020Q4 training with end<2020-10-01; validate2020Q4; refit weather and vocabulary",
        "weather":"conservative frozen training station bank; existing2021 formal validation reuses original prepared weather; this difference limits transfer of inner choices",
        "step1":"9 configs leaves31/63/127 x min_child100/300/1000; max600 rounds, logloss early-stop40. Original200-round control also eligible. Select inner Macro-F1, then logloss, then fewer rounds.",
        "step1_stability":"Full selected config also rerun with seed+1; main selection stays frozen by inner fold",
        "step2":"3 additional full models; independently remove county/city/zipcode from selected40-feature LightGBM, same parameters and seed. No tune per ablation.",
        "step3":"CatBoost1.2.8 depth6/8 max400 rounds, MultiClass earlystop40; choose innerMacro-F1 thenlogloss, refit fulltrain; same original40 fields and low-frequency pooling, categorical strings no onehot; max_ctr_complexity1 CPU6",
        "full_cohort":"1907547 train;669802 validation. Full validation not used to select parameter search winner. No test predictions.",
        "limitations":"Exploratory single inner period, 31 class1 cases; source/time composition drift; algorithm-specific limited budgets not exhaustive optimization; all candidates retained, no automatic baseline replacement"}
    dump("protocol.json",protocol)
    prepare_inner()
    chosen=tune_lgb(reference["model"].get_params())
    full_lgb("step1_tuned_full",chosen,reference["inputs"])
    full_lgb("step1_tuned_seed2",{**chosen,"random_state":SEED+1},reference["inputs"])
    print("STEP1 complete; beginning STEP2",flush=True)
    for field in ["county","city","zipcode"]:
        full_lgb("step2_drop_"+field,chosen,reference["inputs"],[field])
    print("STEP2 complete; beginning STEP3",flush=True)
    catboost_challenge(reference["inputs"])
    assert sha256(REF/"lightgbm_full_none_facilities.joblib")==model_hash
    dump("verification.json",{"reference_model_unchanged":True,"same_full_cohort":True,
        "raw_reloaded_pipeline_checked_each_model":True,"removed_column_invariance_checked":True,
        "no_test_predictions":True,"step_order_123_completed":True})
    print("STEPS1/2/3 complete",flush=True)


if __name__=="__main__":
    raise SystemExit('Run: python -u -c "import severity_priority123 as s; s.main()"')
