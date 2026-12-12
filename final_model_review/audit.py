import hashlib

import numpy as np
import pandas as pd

from model_optimization.features import duration_class
from model_optimization.metrics import probabilities_metrics
from .common import CONFIG, DATA, EXP, OUT, PREV, ROOT, Evidence, load, quarter, sha, table, write


def run(e=None):
    e = e or Evidence()
    freeze = load(CONFIG / "freeze.json")
    assert all(sha(CONFIG / path) == value for path,value in freeze["sha256"].items())
    budget = load(PREV / "training_budget.json")
    existing = pd.read_csv(PREV / "experiment_registry.csv")
    assert len(existing) == 80 and set(existing.status) == {"complete"}
    members = {}
    fits = []
    checks = set()
    for f in budget["fits"]:
        exp = f["experiment_id"]
        case = EXP / exp
        assert (case / (f["component"]+".joblib")).is_file()
        assert f["status"] == "complete"
        plan = load(case / "plan.json")
        assert sha(case / "predictions.npz") == load(case / "result.json")["predictions_sha256"] if exp not in checks else True
        checks.add(exp)
        scope, fold = plan["scope"], plan["fold"]
        key = (scope, fold)
        if key not in members:
            with np.load(DATA / "roles" / f"{scope}_{fold}.npz") as role:
                members[key] = {k:role[k] for k in role.files}
        sample = members[key]
        n = plan["roles"]["train"]
        expected = sample["train"][:n]
        assert hashlib.sha256(expected.tobytes()).hexdigest() == plan["inputs"]["training_indices"]
        assert len(expected) == n
        calibration = f["component"] == "platt"
        bucket = "calibration" if calibration else "model"
        use_n = len(sample["calibration"]) if calibration else n
        eligible = len(sample["calibration"]) if calibration else plan["roles"]["train_eligible"]
        fits.append({"experiment_id":exp,"budget_task":f["task"],"target_scope":scope,"type":bucket,
                     "component":f["component"],"samples_used":use_n,"role_eligible":eligible,
                     "sampled":use_n<eligible,"development":fold!="confirmation",
                     "evaluation_n":len(sample["evaluation"]),"start_utc":f["start_utc"],
                     "end_utc":f["end_utc"],"seconds":f["resources"]["seconds"],"artifact_bytes":(case/(f["component"]+".joblib")).stat().st_size})
    assert len(fits) == 87 and len(checks) == 80
    assert (pd.DataFrame(fits).groupby("budget_task").size().to_dict() == {"duration":43,"severity":44})
    table("fit_by_component.csv",fits)
    fit_counts = pd.DataFrame(fits).groupby(["budget_task","target_scope","type","component"]).agg(
        fits=("experiment_id","count"), min_rows=("samples_used","min"), max_rows=("samples_used","max")).reset_index()
    table("fit_counts.csv",fit_counts)
    all_audits = []
    for exp in existing.experiment_id:
        expected = load(EXP / exp / "result.json")
        with np.load(EXP / exp / "predictions.npz") as d:
            p = d["p"]
            pp = quarter(e.t["s"][d["idx"]])
            y = d["truth"]
            rows = e.t[d["idx"]]
            calculated = duration_class(rows["dur"]) if expected["scope"] == "duration" else (
                (rows["y"] == 4).astype(np.int8) if expected["scope"] == "severity" else rows["y"]-1)
            np.testing.assert_array_equal(y,calculated)
            np.testing.assert_array_equal(d["idx"],members[(expected["scope"],expected["fold"])]["evaluation"])
            for q in np.unique(pp):
                m = pp == q
                actual = probabilities_metrics(y[m], p[m], d["pred"][m], expected["scope"])
                ref = expected["periods"][q]["model"]
                assert actual["confusion"] == ref["confusion"]
                assert actual["n"] == ref["n"]
                assert abs(actual["macro_f1"]-ref["macro_f1"]) < 1e-10
                assert abs(actual["top10"]["coverage"]-ref["top10"]["coverage"]) <= 0.002
                all_audits.append({"id":exp,"quarter":q,"n":actual["n"],"macro_f1_diff":actual["macro_f1"]-ref["macro_f1"],
                                   "ap_saved_float_diff":actual["ap"]-ref["ap"],
                                   "top10_saved_float_diff":actual["top10"]["coverage"]-ref["top10"]["coverage"]})
    table("prediction_recalculation.csv",all_audits)

    legacy, old_p, old_y = e.archive()
    new_meta, new = e.prediction("severity","winner")
    old_idx = legacy.base_row.to_numpy()
    rows = e.t[old_idx]
    new_ids = set(new["idx"].tolist())
    stable = np.asarray([i in new_ids for i in old_idx])
    orig = legacy.period.astype(str).to_numpy()
    local = quarter(rows["local"])
    utc = quarter(rows["s"])
    old_local = pd.to_datetime(legacy.start_time, format="mixed").to_numpy(dtype="datetime64[s]").astype(np.int64)
    np.testing.assert_array_equal(rows["local"],old_local)
    assert np.all((orig == local) | ((orig=="2021Dec") & (local=="2021Q4")))
    assert np.all((rows["y"]==4) == old_y)
    # Reparse all affected original local timestamps with their source timezone.
    cross = ((orig=="2022Q4") | (orig=="2023Q1")) & (utc!=orig)
    clock = pd.DataFrame({"base_row":old_idx,"stable_id":rows["id"],"original_period":orig,
                          "rederived_local_quarter":local,"utc_quarter":utc,"cohort_intersection":stable,
                          "local_start":legacy.start_time,"utc_start":pd.to_datetime(rows["s"], unit="s", utc=True, errors="coerce"),
                          "grade4":old_y})
    affected = old_idx[cross]
    tz_map = {}
    for part in pd.read_csv(ROOT/"Data_Preparation/03_Cleaned_Data.csv",usecols=["timezone","start_time"],chunksize=200000):
        is_affected = part.index.isin(affected)
        if is_affected.any():
            tz_map.update(part.loc[is_affected,"timezone"].items())
    changed = clock.loc[cross].copy()
    changed["timezone"] = changed.base_row.map(tz_map)
    from model_optimization.data import utc_epoch
    converted = utc_epoch(pd.to_datetime(changed.local_start, format="mixed"),changed.timezone)
    np.testing.assert_array_equal(converted, rows["s"][cross])
    table("quarter_crossing_cases.csv",changed)
    table("quarter_flow.csv",clock.groupby(["original_period","utc_quarter","cohort_intersection"],as_index=False).size())
    clock.to_csv(OUT/"tables/quarter_member_clock.csv.gz",index=False,encoding="utf-8")
    q1mask = orig=="2023Q1"
    overlap = stable & (utc=="2023Q1")
    oldq = int(q1mask.sum())
    assert (oldq,int(overlap.sum())) == (105537,106108)
    q1flow = {"legacy_q1":oldq,"intersection_utc_q1":int(overlap.sum()),
              "q4_local_enter_q1":int(np.sum(overlap & (orig=="2022Q4"))),
              "q1_local_to_q2_utc":int(np.sum(q1mask & (utc=="2023Q2"))),
              "q1_invalid_utc":int(np.sum(q1mask & (utc=="invalid"))),
              "q1_local_other_not_in_intersection":int(np.sum(q1mask & (utc!="2023Q2") & (utc!="invalid") & ~stable)),
              "new_all_utc_q1":int(np.sum(quarter(e.t["s"][new["idx"]])=="2023Q1"))}
    assert (q1flow["legacy_q1"] + q1flow["q4_local_enter_q1"] - q1flow["q1_local_to_q2_utc"] -
            q1flow["q1_invalid_utc"] - q1flow["q1_local_other_not_in_intersection"] == q1flow["intersection_utc_q1"])
    archive_threshold = load(ROOT/"Analysis/severity_simplification/selection_lock.json")["threshold"]
    intersection, ni, oi = np.intersect1d(new["idx"],old_idx,return_indices=True)
    rows_i = e.t[intersection]
    np.testing.assert_array_equal(new["truth"][ni],old_y[oi])
    corrected = []
    for q in ("2022Q4","2023Q1"):
        for how, mask in (("same_members_UTC",quarter(rows_i["s"])==q),("same_members_local",orig[oi]==q)):
            yy = old_y[oi][mask]
            for name, p, cut in (("legacy",old_p[oi][mask],archive_threshold),
                                  ("new",new["p"][ni,-1][mask],new_meta["rule"]["threshold"])):
                m = probabilities_metrics(yy,np.c_[1-p,p],p>=cut,"severity")
                corrected.append({"reported_period":q,"sample_definition":how,"model":name,
                                  "n":m["n"],"precision":m["precision"][-1],"recall":m["recall"][-1],
                                  "f1":m["f1"][-1],"top10_coverage":m["top10"]["coverage"]})
        old = orig==q
        p = old_p[old]
        m = probabilities_metrics(old_y[old],np.c_[1-p,p],p>=archive_threshold,"severity")
        corrected.append({"reported_period":q,"sample_definition":"original_full_local","model":"legacy",
                          "n":m["n"],"precision":m["precision"][-1],"recall":m["recall"][-1],
                          "f1":m["f1"][-1],"top10_coverage":m["top10"]["coverage"]})
    table("quarter_corrected_metrics.csv",corrected)
    write(OUT/"tests/legacy_audit.json",{"fits":87,"completed_experiments":80,"verified_metric_rows":len(all_audits),
                                       "q1":q1flow,"reparsed_local_clock_rows":len(changed),
                                       "criteria_sha256":freeze["sha256"]["acceptance_criteria.json"]})
