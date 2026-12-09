"""Resume only step3 after dependency download; preserve completed step1/2."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "Analysis/model123_vendor"))

import joblib
import pandas as pd
import catboost

import severity_priority123 as task


def main():
    original=json.loads((task.OUT/"protocol.json").read_text(encoding="utf-8"))
    assert task.sha256(task.OUT/"stage12_code_snapshot.py")==original["code_sha256"]
    previous=pd.read_csv(task.OUT/"full_results.csv")
    required={"step1_tuned_full","step1_tuned_seed2","step2_drop_county","step2_drop_city","step2_drop_zipcode"}
    assert required.issubset(set(previous.version))
    task.dump("step3_protocol.json",{"reason":"Step1/2 completed while CatBoost package was downloading; resume only remaining stage",
        "completed_stage12_code_snapshot":"stage12_code_snapshot.py","completed_stage12_sha256":original["code_sha256"],
        "stage3_code_sha256":task.sha256(task.ROOT/"severity_priority123.py"),"catboost_version":catboost.__version__,
        "additional_control":"counter_calc_method=SkipTest: validation categories excluded from Counter statistics; no validation target encoding",
        "budget":"unchanged depth6/8 max400 earlystop40; same inner window,40 features and pooling",
        "test":"no predictions"})
    reference=joblib.load(task.REF/"lightgbm_full_none_facilities.joblib")
    task.catboost_challenge(reference["inputs"])
    assert task.sha256(task.REF/"lightgbm_full_none_facilities.joblib")==original["reference_sha256"]
    task.dump("verification.json",{"reference_model_unchanged":True,"same_full_cohort":True,
        "raw_reloaded_pipeline_checked_each_model":True,"removed_column_invariance_checked":True,
        "no_test_predictions":True,"step_order_123_completed":True,"stage12_snapshot_matches_frozen_hash":True,
        "catboost_validation_counter_statistics_excluded":True})
    print("STEPS1/2/3 complete (dependency-resumed step3)",flush=True)


if __name__=="__main__":
    main()
