"""End-to-end validation-row parity and frozen-stage provenance checks."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import severity_priority123 as task
import catboost


def main():
    out=task.OUT
    plan=json.loads((out/"protocol.json").read_text(encoding="utf-8"))
    cpu=json.loads((out/"step3_protocol.json").read_text(encoding="utf-8"))
    gpu=json.loads((out/"step3_gpu_protocol.json").read_text(encoding="utf-8"))
    assert task.sha256(out/"stage12_code_snapshot.py")==plan["code_sha256"]
    assert task.sha256(out/"stage3_cpu_code_snapshot.py")==cpu["stage3_code_sha256"]
    assert task.sha256(task.ROOT/"severity_priority123.py")==gpu["stage3_gpu_code_sha256"]
    assert task.sha256(task.REF/"lightgbm_full_none_facilities.joblib")==plan["reference_sha256"]
    with np.load(task.REF/"validation.npz") as data:
        selected=data["task_row"][:20].copy()
    parts=[]
    for chunk in pd.read_csv(task.ROOT/"Data_Preparation/08_Severity_Data.csv",chunksize=100_000,dtype={"zipcode":"string"}):
        take=chunk.index.isin(selected)
        if take.any():
            parts.append(chunk.loc[take])
        if chunk.index.max()>=selected.max():
            break
    raw=pd.concat(parts).sort_index()
    assert np.array_equal(raw.index,selected) and raw.split.eq("val").all()
    checked=[]
    for name in pd.read_csv(out/"full_results.csv").version:
        bundle=joblib.load(out/f"{name}.joblib")
        actual=bundle["inputs"].predict_proba(bundle["model"],raw)
        with np.load(out/f"{name}_validation.npz") as saved:
            assert np.array_equal(saved["task_row"][:20],selected)
            np.testing.assert_allclose(actual,saved["probabilities"][:20],rtol=1e-9,atol=1e-12)
        removed=getattr(bundle["inputs"],"removed",[])
        if removed:
            altered=raw.assign(**{col:"arbitrary" for col in removed})
            np.testing.assert_allclose(bundle["inputs"].predict_proba(bundle["model"],raw.drop(columns=removed)),
                                       bundle["inputs"].predict_proba(bundle["model"],altered),atol=1e-12)
        checked.append(name)
    verification=json.loads((out/"verification.json").read_text())
    verification.update({"stage_frozen_source_hashes_match":True,
        "saved_validation_probabilities_match_20_raw_rows_after_reload":checked,
        "validation_raw_removed_field_invariance":True})
    (out/"verification.json").write_text(json.dumps(verification,indent=2),encoding="utf-8")
    (out/"environment.json").write_text(json.dumps({"python":__import__('platform').python_version(),
        "numpy":np.__version__,"pandas":pd.__version__,"lightgbm":task.lgb.__version__,
        "catboost":catboost.__version__,"compute":{"LightGBM":"CPU6 threads","CatBoost":"RTX5060 Laptop GPU8GB"}},indent=2),encoding="utf-8")
    # Portable classifier export; input vocabulary/preprocessing remain in the joblib bundle.
    model=joblib.load(out/"step3_catboost_full.joblib")["model"]
    model.save_model(str(out/"step3_catboost_full.cbm"))
    print("PASS frozen-stage hashes and raw-validation-row probability parity for",len(checked),"models")


if __name__=="__main__":
    main()
