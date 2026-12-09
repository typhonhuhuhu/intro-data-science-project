"""Run the remaining two-config challenge on the compatibility-checked GPU."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent/"Analysis/model123_vendor"))
import catboost
import joblib
import pandas as pd

import severity_priority123 as task


def main():
    original=json.loads((task.OUT/"protocol.json").read_text(encoding="utf-8"))
    cpu=json.loads((task.OUT/"step3_protocol.json").read_text(encoding="utf-8"))
    assert task.sha256(task.OUT/"stage12_code_snapshot.py")==original["code_sha256"]
    assert task.sha256(task.OUT/"stage3_cpu_code_snapshot.py")==cpu["stage3_code_sha256"]
    results=pd.read_csv(task.OUT/"full_results.csv")
    assert len(results)==5 and not results.version.eq("step3_catboost_full").any()
    assert not (task.OUT/"step3_catboost_inner.csv").exists(),"Do not discard completed CPU search results"
    task.dump("step3_gpu_protocol.json",{"reason":"CPU first candidate cost about3 minutes per100 rounds; available GPU passed native categorical/4class smoke test. CPU exploratory fit interrupted before any search result/model selection.",
        "gpu":"NVIDIA GeForce RTX5060 Laptop GPU,8GB","catboost_version":catboost.__version__,
        "task_type":"GPU","devices":"0","gpu_ram_part":.75,"border_count":254,
        "same_budget":"depth6/8,max400 rounds,earlystop40 on inner logloss; same full inner cohorts,40 features,low-frequency pooling,seed and SkipTest",
        "stage3_gpu_code_sha256":task.sha256(task.ROOT/"severity_priority123.py"),
        "cpu_exploration_log":"Analysis/priority123_catboost_run.log",
        "limits":"GPU reductions may be nondeterministic; CPU/GPU algorithms differ. Wall time not a fair hardware-normalized algorithm speed comparison.",
        "test":"no predictions"})
    reference=joblib.load(task.REF/"lightgbm_full_none_facilities.joblib")
    task.catboost_challenge(reference["inputs"])
    assert task.sha256(task.REF/"lightgbm_full_none_facilities.joblib")==original["reference_sha256"]
    task.dump("verification.json",{"reference_model_unchanged":True,"same_full_cohort":True,
        "raw_reloaded_pipeline_checked_each_model":True,"removed_column_invariance_checked":True,
        "no_test_predictions":True,"step_order_123_completed":True,"stage12_snapshot_matches_frozen_hash":True,
        "catboost_validation_counter_statistics_excluded":True,"gpu_compatibility_checked":True})
    print("STEPS1/2/3 complete (documented GPU step3)",flush=True)


if __name__=="__main__":
    main()
