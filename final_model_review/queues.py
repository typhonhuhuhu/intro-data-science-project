import os
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd

from model_optimization.data import epoch
from model_optimization.metrics import queue_finish
from .common import DATA, OUT, PREV, WORK, Evidence, load, quarter, sha, table, write

REPEATS = 100
SERVICES = (5, 10, 15, 20, 30)
STAFF = (1, 2, 3)
DEADLINES = (15, 30, 60)
PERIODS = ("2022Q4", "2023Q1")
POLICIES = ("FIFO", "LIFO", "history", "logistic", "model", "score_age")
RANDOM = ("random_choice", "random_fixed")


def inputs(e, scope):
    _, pred = e.prediction("severity", "winner")
    _, lr = e.prediction("severity", "baseline")
    with np.load(DATA / "roles/severity_confirmation.npz") as src:
        warm = src["selection"]
    ids = np.r_[warm, pred["idx"]]
    model = np.r_[pred["selection_p"][:, -1], pred["p"][:, -1]]
    re_l = np.r_[lr["selection_p"][:, -1], lr["p"][:, -1]]
    with np.load(DATA / "roles/severity_confirmation.npz") as src:
        np.testing.assert_array_equal(src["evaluation"], pred["idx"])
    if scope == "common":
        archive, oldp, oldy = e.archive()
        _, current, old = np.intersect1d(ids, archive.base_row, return_indices=True)
        ids, model, re_l = ids[current], model[current], oldp[old]
        np.testing.assert_array_equal(e.t["y"][ids] == 4, oldy[old])
    rows = e.t[ids]
    order = np.lexsort((ids, rows["s"], rows["county"]))
    # Preserve the original frozen arrival traversal on tied seconds.
    if scope == "full":
        order = np.argsort(rows["county"], kind="stable")
    ids, rows, model, re_l = ids[order], rows[order], model[order], re_l[order]
    if np.any(rows["county"] < 0):
        raise ValueError("Missing county requires an explicit capacity rule")
    p = quarter(rows["s"])
    p = np.select([p == name for name in PERIODS], [0, 1], default=-1)
    hist = e.history.fields(rows, e.cut)["hist_space_time"]
    return ids, rows, p, model, re_l, hist


def binary_input(path, rows, p, label, hist, model, logistic):
    dtype = np.dtype([(x, "<i4") for x in ("s", "county", "period", "label")] +
                     [(x, "<f8") for x in ("history", "model", "logistic")])
    data = np.empty(len(rows), dtype=dtype)
    for k, v in (("s", rows["s"]), ("county", rows["county"]), ("period", p), ("label", label),
                 ("history", hist), ("model", model), ("logistic", logistic)):
        data[k] = v
    with path.open("wb") as fh:
        np.array([len(rows), epoch("2023-04-01")], dtype="<i4").tofile(fh)
        data.tofile(fh)


def run_engine():
    start = time.monotonic()
    WORK.mkdir(parents=True, exist_ok=True)
    engine = Path(__file__).with_name("QueueEngine.cs")
    compiler = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    app = WORK / "queue_engine.exe"
    subprocess.run([str(compiler), "/nologo", "/optimize+", f"/out:{app}", str(engine)], check=True)
    e = Evidence()
    for scope in ("full", "common"):
        folder = WORK / scope
        folder.mkdir(exist_ok=True)
        binary = folder / "arrivals.bin"
        ready = folder / "engine_complete.json"
        ids, rows, p, model, logistic, hist = inputs(e, scope)
        binary_input(binary, rows, p, rows["y"] == 4, hist, model, logistic)
        fingerprint = {"input": sha(binary), "engine": sha(engine), "repeats": REPEATS}
        if not ready.exists() or load(ready) != fingerprint:
            subprocess.run([str(app), str(binary), str(folder), str(REPEATS), scope], check=True)
            write(ready, fingerprint)
        del rows, ids, p, model, logistic, hist
    write(OUT / "logs/queue_run.json", {"fit_count": 0, "seconds": time.monotonic() - start, "repeats_per_random_policy_and_scenario": REPEATS})


def split_regions(region):
    return np.r_[0, np.flatnonzero(region[1:] != region[:-1]) + 1, len(region)]


def range_max(values, right):
    """Maxima for monotonic [i, right[i]] windows, ties to the earliest row."""
    from collections import deque
    active = deque()
    previous = -1
    result = np.empty(len(values), dtype=np.int32)
    for i, end in enumerate(right):
        while active and active[0] < i:
            active.popleft()
        for j in range(previous + 1, end + 1):
            while active and values[active[-1]] < values[j]:
                active.pop()
            active.append(j)
        previous = end
        result[i] = active[0]
    return result


def matched_choices(rows, p, wait, model, logistic, hist):
    arr = rows["s"]
    y = (rows["y"] == 4).astype(int)
    region = rows["county"]
    endpoints = split_regions(region)
    results = []
    for lo, hi in zip(endpoints[:-1], endpoints[1:], strict=True):
        a = arr[lo:hi]
        labels = y[lo:hi]
        clock = a + wait[lo:hi] - 900
        pos = np.arange(hi-lo)
        right = np.searchsorted(a, clock, side="right") - 1
        if np.any(right < pos):
            raise AssertionError("No arriving record for FIFO step")
        n = right - pos + 1
        credit = clock - 900  # service=15 and completion deadline=30 minutes
        viable = np.maximum(pos, np.searchsorted(a, credit, side="left"))
        prefix = np.r_[0, np.cumsum(labels)]
        history_pick = range_max(hist[lo:hi], right)
        model_pick = range_max(model[lo:hi], right)
        logistic_pick = range_max(logistic[lo:hi], right)
        candidates = (prefix[right+1] - prefix[pos]) / n
        viable_pos = (prefix[right+1] - prefix[viable]) / n
        for period in range(2):
            eligible = p[lo:hi] == period
            before = clock < epoch("2023-04-01")
            for scope, mask in (("all", eligible), ("contested", eligible & (n > 1)),
                                ("contested_before_cutoff", eligible & (n > 1) & before)):
                if not mask.any():
                    continue
                record = {"period": PERIODS[period], "scope": scope, "county": int(region[lo]),
                          "choices": int(mask.sum()), "size_sum": int(n[mask].sum()),
                          "candidates_grade4_rate_sum": float(candidates[mask].sum()),
                          "random_grade4": float(candidates[mask].sum()), "random_timely_grade4": float(viable_pos[mask].sum()),
                          "random_viable_fraction_sum": float(((right + 1 - viable) / n)[mask].sum()),
                          "fifo_expired_fraction_sum": int((pos[mask] < viable[mask]).sum())}
                for name, pick in (("FIFO", pos), ("LIFO", right), ("model", model_pick),
                                   ("history", history_pick), ("logistic", logistic_pick)):
                    hits = labels[pick]
                    record[name+"_grade4"] = int(hits[mask].sum())
                    record[name+"_timely_grade4"] = int((hits[mask] * (pick[mask] >= viable[mask])).sum())
                    record[name+"_arrival_age_minutes"] = float(((clock-a[pick])/60)[mask].sum())
                results.append(record)
    return pd.DataFrame(results)


def analysis():
    e = Evidence()
    summaries, aggregate_mc, paired, choices_agg, choice_interval, regional, seed_rows = [], [], [], [], [], [], []
    rng = np.random.default_rng(320049)
    old_check = pd.read_csv(PREV / "tables/queue_replay.csv")
    for scope in ("full", "common"):
        ids, rows, p, model, logistic, hist = inputs(e, scope)
        folder = WORK / scope
        if not (folder / "engine_complete.json").exists():
            raise RuntimeError(f"Queue engine incomplete: {scope}")
        y = rows["y"] == 4
        groups = [(p == q) & (y == label) for q in range(2) for label in (0, 1)]
        subsets = [(i//2, 2+2*(i%2), m, [i]) for i,m in enumerate(groups)] + [
            (i,0,m,[i*2,i*2+1]) for i,m in enumerate((p==0,p==1))]
        arr = rows["s"]
        for service in SERVICES:
            for staff in STAFF:
                main = service == 15 and staff == 1
                if scope == "common" and not main:
                    continue
                token = f"{service}_{staff}"
                waits, peaks = {}, {}
                design = {"scope": scope, "service_minutes": service, "reviewers": staff}
                for k in POLICIES:
                    data = np.fromfile(folder / f"{k}_{token}.bin", dtype="<i4")
                    waits[k], peaks[k] = data[3:], data[:3]
                    assert len(waits[k]) == len(ids) and waits[k].min() >= service*60
                if main:
                    if scope == "full":
                        np.testing.assert_array_equal(waits["model"], np.rint(queue_finish(arr, rows["county"], model, 15)*60).astype(int))
                        np.testing.assert_array_equal(waits["FIFO"], np.rint(queue_finish(arr, rows["county"], np.zeros(len(arr)), 15)*60).astype(int))
                    raw_choices = matched_choices(rows, p, waits["FIFO"], model, logistic, hist)
                    table(f"queue_matched_counties_{scope}.csv", raw_choices)
                    for (period, choice_scope), members in raw_choices.groupby(["period","scope"]):
                        totals = members.drop(columns=["period","scope","county"]).sum()
                        choices_agg.append({"queue_scope": scope, "period": period, "decision_scope": choice_scope,
                                            "choices": int(totals.choices), **{k: float(v / totals.choices)
                                                                              for k,v in totals.items() if k != "choices"}})
                        resamples = rng.integers(0, len(members), size=(400,len(members)))
                        den = members.choices.to_numpy()[resamples].sum(axis=1)
                        for outcome in ("grade4", "timely_grade4"):
                            for comparator in ("random","history","FIFO","LIFO","logistic"):
                                delta = (members["model_"+outcome] - members[comparator+"_"+outcome]).to_numpy()
                                lo, hi = np.quantile(delta[resamples].sum(axis=1)/den, [.025, .975])
                                choice_interval.append({"queue_scope":scope,"period":period,"decision_scope":choice_scope,
                                                        "outcome":outcome,"reference":comparator,"difference":delta.sum()/members.choices.sum(),
                                                        "low":lo,"high":hi})
                for name, vector in waits.items():
                    for period,grade,mask, _ in subsets:
                        w = vector[mask]
                        a = arr[mask]
                        qs = [float(v / 60) for v in np.quantile(w, [.5, .9, .95])]
                        summaries.append({**design,"policy":name,"period":PERIODS[period],"grade":grade,
                                          "n":len(w),"wait_mean":w.mean()/60,"wait_p50":qs[0],"wait_p90":qs[1],"wait_p95":qs[2],
                                          "wait_over30":(w>1800).mean(),"wait_over60":(w>3600).mean(),"wait_over120":(w>7200).mean(),
                                          "unfinished_at_boundary":int(np.sum(a+w>=epoch("2023-04-01"))),
                                          "unstarted_at_boundary":int(np.sum(a+w-service*60>=epoch("2023-04-01"))),
                                          "peak_total":int(peaks[name][0]),"peak_arrival_quarter":int(peaks[name][1+period]),
                                          **{f"timely_{d}": int((w<=d*60).sum()) for d in DEADLINES}})
                for name in RANDOM:
                    with (folder / f"{name}_{token}.bin").open("rb") as stream:
                        bins = np.fromfile(stream, dtype="<i4", count=1).item()
                        block = np.fromfile(stream, dtype=np.dtype([("stats","<i8",(4,8)),("peak","<i4",(3,))]), count=REPEATS)
                        hists = np.fromfile(stream, dtype="<i4", count=4*bins).reshape(4,bins)
                        hits = np.fromfile(stream, dtype="<i4") if main else None
                    for period,grade,mask, indices in subsets:
                        data = block["stats"][:,indices,:].sum(axis=1).astype(float)
                        means = data.mean(axis=0)
                        n = int(mask.sum())
                        hist_cum = np.cumsum(hists[indices].sum(axis=0), dtype=np.int64)
                        qs = np.searchsorted(hist_cum, np.array([.5,.9,.95])*n*REPEATS)
                        summaries.append({**design,"policy":name,"period":PERIODS[period],"grade":grade,
                                          "n":n,"wait_mean":means[0]/n/60,"wait_p50":qs[0],"wait_p90":qs[1],"wait_p95":qs[2],
                                          "wait_over30":1-means[2]/n,"wait_over60":1-means[3]/n,"wait_over120":means[4]/n,
                                          "unfinished_at_boundary":means[5],"unstarted_at_boundary":means[6],
                                          "peak_total":block["peak"][:,2].mean(),"peak_arrival_quarter":block["peak"][:,period].mean(),
                                          **{f"timely_{d}":float(means[i+1]) for i,d in enumerate(DEADLINES)}})
                        for i,d in enumerate(DEADLINES):
                            mc = data[:,i+1]
                            aggregate_mc.append({**design,"policy":name,"period":PERIODS[period],"grade":grade,"deadline":d,
                                                 "mean":mc.mean(),"mc_se":mc.std(ddof=1)/np.sqrt(REPEATS),
                                                 "q025":np.quantile(mc,.025),"q975":np.quantile(mc,.975),"repeats":REPEATS,
                                                 "structurally_feasible":service<=d})
                        if main and grade:
                            for rep, v in enumerate(data[:,2]):
                                seed_rows.append({**design,"policy":name,"period":PERIODS[period],"grade":grade,
                                                  "replicate":rep,"timely_30":int(v)})
                    if main:
                        waits[name] = hits / REPEATS
                if main:
                    for period in range(2):
                        for label, mask in zip((0,1),groups[2*period:2*period+2],strict=True):
                            region, inv = np.unique(rows["county"][mask], return_inverse=True)
                            inv = inv.ravel()
                            n = np.bincount(inv)
                            boot = rng.integers(0,len(n),size=(500,len(n)))
                            denominator = n[boot].sum(axis=1)
                            for name in (*POLICIES,*RANDOM):
                                if name == "model":
                                    continue
                                compare = waits[name][mask] if name in RANDOM else (waits[name][mask]<=1800)
                                a = waits["model"][mask]
                                success = (a<=1800).astype(float)
                                diff = success-compare
                                totals = np.bincount(inv,weights=diff)
                                lo, hi = np.quantile(totals[boot].sum(axis=1)/denominator,[.025,.975])
                                b = waits[name][mask]
                                paired.append({**design,"period":PERIODS[period],"grade":2+2*label,"reference":name,
                                               "delta_count":float(diff.sum()),"delta_rate":diff.mean(),"low":lo,"high":hi,
                                               "advanced":None if name in RANDOM else int((a<b).sum()),
                                               "delayed":None if name in RANDOM else int((a>b).sum()),
                                               "lost_timely":None if name in RANDOM else int(((a>1800)&(b<=1800)).sum()),
                                               "extra_timely":None if name in RANDOM else int(((a<=1800)&(b>1800)).sum())})
                    for (state, period, grade), mask in pd.DataFrame({"state":rows["state"],"period":p,"grade":rows["y"]}).groupby(
                            ["state","period","grade"]).indices.items():
                        if period < 0:
                            continue
                        regional.append({**design,"period":PERIODS[period],"state":e.states.get(state,"unknown"),"grade":grade,
                                         "n":len(mask),"small":len(mask)<30,
                                         **{k:float(waits[k][mask].mean() if k in RANDOM else (waits[k][mask]<=1800).mean())
                                            for k in (*POLICIES,*RANDOM)},
                                         "model_wait_mean":float(waits["model"][mask].mean()/60),
                                         "FIFO_wait_mean":float(waits["FIFO"][mask].mean()/60)})
                    if scope == "full":
                        for q in range(2):
                            for name in ("FIFO","model","history"):
                                old = old_check[(old_check.period==PERIODS[q])&(old_check.policy==name)&(old_check.service_minutes==15)].iloc[0]
                                assert old.grade4_timely == int((waits[name][groups[q*2+1]]<=1800).sum())
    for name, records in (("queue_outcomes",summaries),("queue_mc_distributions",aggregate_mc),("queue_paired_deltas",paired),
                          ("queue_same_candidates",choices_agg),("queue_same_candidates_intervals",choice_interval),
                          ("queue_state_outcomes",regional),("queue_main_seed_results",seed_rows)):
        table(name+".csv",records)
