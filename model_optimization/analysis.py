from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score

from .archives import audit_archives, csv
from .common import CHECK, CONFIG, DATA, EXPERIMENTS, OUT, ROOT, TABLES, event, read, write
from .experiments import classify, slices
from .features import PORTABLE, Cohort, Historical, duration_class, grouped_key, raw_features
from .metrics import (binary_threshold, cm_metrics, paired, probabilities_metrics, queue_finish,
                      top_metrics, top_pick)


def load_result(exp):
    return read(EXPERIMENTS / exp / "result.json")


def saved(exp):
    with np.load(EXPERIMENTS / exp / "predictions.npz") as data:
        return {name: data[name] for name in data.files}


def diagnose(protocol):
    archive = audit_archives()
    cohort = Cohort(protocol)
    out = OUT / "diagnostics"
    cohort_counts = []
    for fold in protocol["development"]:
        for task in ("severity", "duration", "four"):
            _, roles = cohort.roles(fold, task)
            cohort_counts.append({"task": task, **roles})
    csv(out / "rolling_cohorts.csv", cohort_counts)
    summaries, conflict_examples = [], []
    for scope in ("severity", "duration"):
        for fold in protocol["development"]:
            roles, _ = cohort.roles(fold, scope)
            rows = cohort.table[roles[-1]]
            targets = ((rows["y"] == 4).astype(np.int8) if scope == "severity" else duration_class(rows["dur"]))
            features = raw_features(rows, PORTABLE)
            raw_hash = pd.util.hash_pandas_object(pd.DataFrame(features), index=False).to_numpy()
            coarse = pd.DataFrame({"cell": grouped_key(rows, 20), "hour_bin": rows["hour"] // 4,
                                   "month": rows["month"], "weather": rows["weather_condition"]})
            fine = coarse.assign(cell=grouped_key(rows, 5), hour_bin=rows["hour"])
            for grouping, key in (("exact", raw_hash), ("5km_hour_month_weather", pd.util.hash_pandas_object(fine, index=False)),
                                  ("20km_4hour_month_weather", pd.util.hash_pandas_object(coarse, index=False))):
                cross = pd.crosstab(key, targets)
                grouped = cross.to_numpy()
                if grouping != "20km_4hour_month_weather":
                    comparable = (cross.gt(0).sum(axis=1) > 1) & (cross.sum(axis=1) >= 5)
                    keys = cross.loc[comparable].sum(axis=1).sort_values(ascending=False, kind="stable").head(6)
                    for selected_key, n in keys.items():
                        match = np.flatnonzero(np.asarray(key) == selected_key)
                        _, per_label = np.unique(targets[match], return_index=True)
                        for item in match[per_label]:
                            entry = rows[item]
                            conflict_examples.append({"task": scope, "window": fold["id"], "grouping": grouping,
                                                      "group_size": int(n), "group_key": str(selected_key),
                                                      "historical_id": int(entry["id"]),
                                                      "label": int(targets[item]), "source": int(entry["src"]),
                                                      "local_start": str(np.datetime64(int(entry["local"]), "s")),
                                                      "lat": entry["lat"], "lng": entry["lng"],
                                                      "interval_minutes": entry["dur"] if scope == "duration" else None})
                for support in (2, 5, 20):
                    size = grouped.sum(axis=1)
                    counts = grouped[size >= support]
                    total = int(counts.sum())
                    prob = counts / counts.sum(axis=1, keepdims=True) if total else counts
                    mixed = (counts > 0).sum(axis=1) > 1
                    entropy = -np.sum(prob * np.log2(np.maximum(prob, 1e-15)), axis=1)
                    summaries.append({"task": scope, "fold": fold["id"], "scale": grouping, "min_support": support,
                                      "groups": len(counts), "covered_rows": total, "cohort_n": len(rows),
                                      "mixed_groups": int(mixed.sum()),
                                      "weighted_entropy_bits": float(np.dot(counts.sum(axis=1), entropy)/total) if total else None,
                                      "empirical_minority_fraction": float((total - counts.max(axis=1).sum())/total) if total else None})
    csv(out / "similar_input_conflicts.csv", summaries)
    csv(out / "similar_input_conflict_cases.csv", conflict_examples)
    group_path = TABLES / "cohort_quality_by_group.csv"
    groups = pd.read_csv(group_path)
    grade = groups.groupby(["source", "year", "severity"]).n.sum().unstack(fill_value=0)
    grade.columns = [f"grade_{n}" for n in grade.columns]
    grade["n"] = grade.sum(axis=1)
    grade["grade4_ratio"] = grade["grade_4"] / grade["n"]
    csv(TABLES / "severity_label_drift.csv", grade.reset_index())
    heap = pd.read_csv(TABLES / "duration_heaping.csv")
    heap["duration_class"] = duration_class(heap.rounded_0_1_min)
    heap["n_at_60"] = heap.n.where(heap.rounded_0_1_min.eq(60), 0)
    heap["n_at_120"] = heap.n.where(heap.rounded_0_1_min.eq(120), 0)
    heap["n_at_360"] = heap.n.where(heap.rounded_0_1_min.eq(360), 0)
    heap["n_within_5"] = heap.n.where(np.minimum(abs(heap.rounded_0_1_min-60), abs(heap.rounded_0_1_min-120)) <= 5, 0)
    csv(TABLES / "duration_label_drift.csv", heap.groupby(["source", "year", "duration_class"], as_index=False)[
        ["n", "n_at_60", "n_at_120", "n_at_360", "n_within_5"]].sum())
    write(out / "diagnosis_complete.json", {"archive_reviewed": bool(archive), "similarity_rows": len(summaries)})
    event("diagnosis_complete", similarity_rows=len(summaries))


def flatten(m):
    row = {k: m[k] for k in ("n", "accuracy", "macro_f1", "ap", "log_loss", "brier", "extreme")}
    for k in ("precision", "recall", "f1", "support"):
        for i, value in enumerate(m[k]):
            row[f"{k}_{i}"] = value
    for k in ("top10", "top20"):
        row.update({f"{k}_{name}": v for name, v in m[k].items()})
    return row


def collect_registry(states):
    results, registry = [], []
    budget = read(OUT / "training_budget.json")
    by_exp = defaultdict(list)
    for fit in budget["fits"]:
        by_exp[fit["experiment_id"]].append(fit)
    chosen = {exp for state in states.values() for exp in [*(state.get("best") or []), *[
        v for k, v in state.get("confirmation", {}).items() if k in ("winner", "four", "quantiles", "ordinal")]]}
    for directory in sorted(EXPERIMENTS.iterdir()):
        if not (directory / "plan.json").exists():
            continue
        plan = read(directory / "plan.json")
        status = (directory / "result.json").exists()
        exp = plan["experiment_id"]
        fits = by_exp[exp]
        row = {"experiment_id": exp, "task": plan["task"], "scope": plan["scope"], "round": plan["round"],
               "phase": "locked_confirmation" if plan["fold"] == "confirmation" else "development",
               "training_config": str(plan["config"]), "hypothesis": plan["hypothesis"],
               "features": "|".join(plan["features"]), "training_n": plan["roles"]["train"],
               "calibration_n": plan["roles"]["calibration_n"], "threshold_n": plan["roles"]["selection_n"],
               "evaluation_n": plan["roles"]["evaluation_n"], "train_start_epoch": plan["roles"]["first"],
               "train_cutoff": plan["roles"]["cut"], "evaluation_start": plan["roles"]["evaluation"],
               "evaluation_end": plan["roles"]["end"], "seed": plan["seed"], "actual_fits": len(fits),
               "fit_wall_seconds": sum(f.get("resources", {}).get("seconds", 0) for f in fits),
               "retained_as_research_reference": exp in chosen,
               "failure": " | ".join(f.get("error", "") for f in fits if f["status"] != "complete"),
               "status": "complete" if status else "incomplete"}
        if status:
            value = read(directory / "result.json")
            for period, methods in value["periods"].items():
                for method, m in methods.items():
                    results.append({"experiment_id": exp, "task": plan["task"], "scope": plan["scope"],
                                    "round": plan["round"], "candidate": plan["config"]["name"], "fold": plan["fold"],
                                    "period": period, "method": method, "train_n": plan["roles"]["train"], **flatten(m)})
            b = states[plan["task"]]
            decision = next((r["candidates"].get(plan["config"]["name"], {}) for r in b["rounds"]
                             if r["round"] == plan["round"]), {})
            reference = value["periods"]
            rng = list(reference)
            key = "top10" if plan["task"] == "severity" else "macro_f1"
            m, baseline = reference[rng[0]]["model"][key], reference[rng[0]]["majority"][key]
            row.update(main_metric=key, main_value=m["coverage"] if isinstance(m, dict) else m,
                       majority_baseline=baseline["coverage"] if isinstance(baseline, dict) else baseline,
                       mean_development_incumbent_gain=decision.get("mean_delta"),
                       next_decision="research reference" if exp in chosen else "archive evidence")
        registry.append(row)
    csv(OUT / "experiment_registry.csv", registry)
    csv(TABLES / "all_candidate_metrics.csv", results)
    return results


def quarter_evidence(cohort, protocol, task, confirmation):
    reference = saved(confirmation["winner"])
    baseline = saved(confirmation["baseline"])
    idx = reference["idx"]
    np.testing.assert_array_equal(idx, baseline["idx"])
    rows = cohort.table[idx]
    assessments, groups, pr, cover, cases, error_groups, drift, random_baselines = [], [], [], [], [], [], [], []
    state_names = {v: k for k, v in read(DATA / "levels.json")["state"].items()}
    scope_by_period = slices(rows)
    selected = read(CHECK / f"{task}_search.json")
    training_ids_path = DATA / "roles" / f"{task}_confirmation.npz"
    with np.load(training_ids_path) as roles:
        train_states, counts = np.unique(cohort.table["state"][roles["train"]], return_counts=True)
    state_count = dict(zip(train_states, counts, strict=True))
    train_support = np.array([state_count.get(v, 0) for v in rows["state"]])
    month = rows["s"].astype("datetime64[s]").astype("datetime64[M]").astype(str)
    rng = np.random.default_rng(protocol["seed"])
    random = rng.uniform(size=len(idx))
    if task == "duration":
        ordinal = saved(confirmation["ordinal"])
        qdata = saved(confirmation["quantiles"])
        old_history = Historical(cohort).fields(rows, "2021-01-01")
        np.testing.assert_array_equal(ordinal["idx"], idx)
        np.testing.assert_array_equal(qdata["idx"], idx)
    for period, mask in scope_by_period.items():
        y, p, pred = (reference[x][mask] for x in ("truth", "p", "pred"))
        dates = rows["s"][mask]
        bpred, bp = baseline["pred"][mask], baseline["p"][mask]
        hist = reference["base_p"][mask]
        current = probabilities_metrics(y, p, pred, task)
        baseline_metric = probabilities_metrics(y, bp, bpred, task)
        hist_metrics = probabilities_metrics(y, hist, hist.argmax(axis=1), task)
        prior = reference["train_prior"]
        majority_metrics = probabilities_metrics(y, np.broadcast_to(prior, p.shape), np.full(len(y), prior.argmax()), task)
        random_pred = rng.choice(p.shape[1], size=len(y), p=prior)
        random_out = probabilities_metrics(y, np.broadcast_to(prior, p.shape), random_pred, task)
        positive = y == (p.shape[1] - 1)
        random_out["top10"] = top_metrics(positive, random[mask], .10)
        random_out["top20"] = top_metrics(positive, random[mask], .20)
        pair = paired(y, pred, bpred, dates, task, protocol["seed"], protocol["bootstraps"], p[:, -1], bp[:, -1])
        history_pair = paired(y, pred, hist.argmax(axis=1), dates, task, protocol["seed"], protocol["bootstraps"],
                              p[:, -1], hist[:, -1])
        record = {"task": task, "period": period, "winner": confirmation["winner"], "model": current,
                  "baseline": baseline_metric, "historical": hist_metrics, "majority": majority_metrics,
                  "random": random_out, "vs_baseline_ci": pair, "vs_history_ci": history_pair}
        if task == "severity":
            fifo = top_metrics(positive, -dates.astype(float), .1)
            q_base = baseline["raw_p"][mask]
            raw = reference["raw_p"][mask]
            record.update(fifo=fifo, raw_before_calibration=probabilities_metrics(y, raw, pred, task),
                          baseline_raw_brier=baseline_metric["brier"])
        else:
            for name in ("winner", "baseline", "ordinal"):
                data = reference if name == "winner" else baseline if name == "baseline" else ordinal
                np.testing.assert_array_equal(data["idx"], idx)
                pp = data["p"][mask, 2]
                long = pp >= float(data["long_cut"])
                ml = probabilities_metrics((y == 2).astype(np.int8), np.column_stack([1 - pp, pp]), long, "severity")
                ml["long_false_negative"] = 1 - ml["recall"][-1]
                ml["predicted_short_given_long"] = float(np.mean(data["pred"][mask][y == 2] == 0))
                record["long_" + name] = ml
            q = qdata["q"][mask]
            actual = rows["dur"][mask]
            median_error = np.abs(actual - q[:, 1])
            median_base = np.abs(actual - reference["local_median"][mask])
            global_q = reference["global_q"]
            record["continuous"] = {
                "mae": float(median_error.mean()), "median_ae": float(np.median(median_error)),
                "local_median_mae": float(median_base.mean()), "local_median_medae": float(np.median(median_base)),
                "global_median_mae": float(np.abs(actual - global_q[1]).mean()),
                "interval_coverage": float(np.mean((actual >= q[:, 0]) & (actual <= q[:, 2]))),
                "interval_width": float(np.mean(q[:, 2] - q[:, 0])),
                "marginal_coverage": float(np.mean((actual >= global_q[0]) & (actual <= global_q[2]))),
                "marginal_width": float(global_q[2] - global_q[0]),
                "pinball": [float(np.mean(np.maximum(a*(actual-q[:, i]), (1-a)*(q[:, i]-actual))))
                            for i, a in enumerate((.1, .5, .9))],
                "ordinal": probabilities_metrics(y, ordinal["p"][mask], ordinal["pred"][mask], task)
            }
            stale = old_history["historical_p_duration"][mask]
            record["stale_2021_history"] = probabilities_metrics(y, stale, stale.argmax(axis=1), task)
            record["continuous"]["stale_local_median_mae"] = float(
                np.mean(np.abs(actual - old_history["historical_median"][mask])))
        assessments.append(record)
        from sklearn.metrics import precision_recall_curve
        for name, s in (("model", p[:, -1]), ("baseline", bp[:, -1]), ("historical", hist[:, -1])):
            prec, rec, cut = precision_recall_curve(positive, s)
            pick = np.unique(np.linspace(0, len(prec)-1, min(1200, len(prec)), dtype=int))
            pr.extend({"task": task, "period": period, "method": name, "precision": prec[i], "recall": rec[i],
                       "threshold": cut[i] if i < len(cut) else None} for i in pick)
            for fraction in (.01, .02, .05, .10, .15, .20, .30, .50, 1.):
                cover.append({"task": task, "period": period, "method": name, "fraction": fraction,
                              **top_metrics(positive, s, fraction)})
        segment_source = rows["src"][mask]
        w = rows["weather_timing"][mask]
        target_scope = (("state", rows["state"][mask]), ("month", month[mask]), ("source", segment_source),
                        ("weather_timing", w),
                        ("training_state_support", np.select([train_support[mask] == 0, train_support[mask] < 200],
                                                             ["unseen", "under_200"], default="200_plus")))
        for dimension, values in target_scope:
            for value in np.unique(values):
                segment = values == value
                if not segment.any():
                    continue
                m = probabilities_metrics(y[segment], p[segment], pred[segment], task)
                groups.append({"task": task, "period": period, "dimension": dimension,
                               "value": state_names.get(value, "unknown") if dimension == "state" else value,
                               **flatten(m)})
        positions = np.flatnonzero(mask)
        conditions = ([("false_positive", (y == 0) & (pred == 1), -p[:, -1]),
                       ("false_negative", (y == 1) & (pred == 0), p[:, -1])] if task == "severity"
                      else [("long_to_short", (y == 2) & (pred == 0), -rows["dur"][mask]),
                            ("short_to_long", (y == 0) & (pred == 2), rows["dur"][mask]),
                            ("boundary_miss", (y != pred) & (np.minimum(np.abs(rows["dur"][mask]-60),
                                                                       np.abs(rows["dur"][mask]-120)) <= 5),
                             np.minimum(np.abs(rows["dur"][mask]-60), np.abs(rows["dur"][mask]-120)))])
        for label, chosen, ranks in conditions:
            for i in np.flatnonzero(chosen)[np.argsort(ranks[chosen], kind="stable")[:20]]:
                r = rows[positions[i]]
                cases.append({"task": task, "period": period, "kind": label, "historical_id": int(r["id"]),
                              "local_start": np.datetime64(int(r["local"]), "s"), "state": state_names.get(r["state"]),
                              "lat": r["lat"], "lng": r["lng"], "source": r["src"], "truth": y[i], "prediction": pred[i],
                              "duration_minutes": r["dur"] if task == "duration" else None,
                              "weather_timing": r["weather_timing"], "target_score": p[i, -1]})
        if task == "duration":
            actual = rows["dur"][mask]
            boundary = np.minimum(np.abs(actual - 60), np.abs(actual - 120))
            for name, label in (("distance_to_boundary", np.select([boundary == 0, boundary <= 1, boundary <= 5],
                                                                   ["at", "within_1", "within_5"], default="above_5")),
                                ("exact_heaping", np.where(np.isclose(actual % 30, 0, atol=1e-5), "multiple_30", "other")),
                                ("source", segment_source)):
                for level in np.unique(label):
                    subset = label == level
                    box = cm_metrics(np.bincount(3*y[subset] + pred[subset], minlength=9).reshape(3, 3))
                    error_groups.append({"task": task, "period": period, "dimension": name, "value": level,
                                         "n": int(subset.sum()), "long_to_short": box["extreme"],
                                         "short_to_long": box["confusion"][0][-1] / max(box["support"][0], 1),
                                         "error_rate": 1. - box["accuracy"]})
    for name, items in (("groups", groups), ("pr_curve", pr), ("coverage_curve", cover), ("errors", cases),
                        ("boundary_and_extreme_errors", error_groups)):
        if items:
            csv(TABLES / f"{task}_{name}.csv", items)
    return assessments


def archive_overlap(cohort, confirmation):
    archive = ROOT / "Analysis" / "severity_simplification"
    data = saved(confirmation["winner"])
    with np.load(archive / "predictions.npz") as old:
        common, a, b = np.intersect1d(data["idx"], old["base_row"], return_indices=True)
        out = []
        for period, mask in slices(cohort.table[common]).items():
            i, j = a[mask], b[mask]
            y = data["truth"][i]
            np.testing.assert_array_equal(y, old["true"][j] == 4)
            p = old["simplified"][j]
            old_threshold = read(archive / "selection_lock.json")["threshold"]
            a_metrics = probabilities_metrics(y, data["p"][i], data["pred"][i], "severity")
            b_metrics = probabilities_metrics(y, np.column_stack([1-p, p]), p >= old_threshold, "severity")
            out.append({"period": period, "n": len(i), "new": a_metrics, "archived": b_metrics,
                        "interval_top10": paired(y, data["pred"][i], p >= old_threshold, cohort.table["s"][data["idx"][i]],
                                                 "severity", 42, 200, data["p"][i, -1], p)})
    write(TABLES / "severity_archive_common_members.json", out)
    return out


def compare_queue(cohort, protocol, confirmation):
    data = saved(confirmation["winner"])
    score = data["p"][:, -1]
    with np.load(DATA / "roles" / "severity_confirmation.npz") as roles:
        idx = np.r_[roles["selection"], data["idx"]]
        warmup = len(roles["selection"])
    rows = cohort.table[idx]
    assert np.all(rows["s"][1:] >= rows["s"][:-1])
    month = protocol["confirmation"]["cut"]
    history = Historical(cohort).fields(rows, month)["hist_space_time"]
    scores = {"FIFO": np.zeros(len(rows)), "history": history, "model": np.r_[data["selection_p"][:, -1], score],
              "random": np.random.default_rng(protocol["seed"]).uniform(size=len(rows))}
    quarters = slices(rows[warmup:])
    target = rows["y"][warmup:] == 4
    county = rows["county"][warmup:]
    out, strata, changes = [], [], []
    seed = protocol["seed"]
    for service in protocol["queue_service_minutes"]:
        waiting = {k: queue_finish(rows["s"], rows["county"], priority, service)[warmup:]
                   for k, priority in scores.items()}
        for period, arrivals in quarters.items():
            p = target & arrivals
            n = ~target & arrivals
            inv = np.unique(county[p], return_inverse=True)[1].ravel()
            size = int(inv.max()) + 1
            positive_n = np.bincount(inv, minlength=size)
            sample = np.random.default_rng(seed).integers(0, size, size=(protocol["bootstraps"], size))
            for policy, wait in waiting.items():
                timely = wait <= 30
                out.append({"period": period, "service_minutes": service, "policy": policy,
                            "arrivals": int(arrivals.sum()), "grade4_n": int(p.sum()), "grade4_timely": int(timely[p].sum()),
                            "grade4_timely_share": float(timely[p].mean()), "grade2_timely_share": float(timely[n].mean()),
                            "grade4_wait_cap120": float(np.minimum(wait[p], 120).mean()),
                            "grade2_wait_cap120": float(np.minimum(wait[n], 120).mean())})
                if policy == "model":
                    continue
                optimized = waiting["model"]
                d = (optimized <= 30).astype(int) - timely.astype(int)
                by_county = np.bincount(inv, weights=d[p], minlength=size)
                distribution = by_county[sample].sum(axis=1) / positive_n[sample].sum(axis=1)
                lo, hi = np.quantile(distribution, [.025, .975])
                changes.append({"period": period, "service_minutes": service, "comparison": policy,
                                "grade4_delta_n": int(d[p].sum()), "grade4_delta_share": float(d[p].mean()),
                                "grade4_delayed": int((optimized[p] > wait[p]).sum()),
                                "grade4_advanced": int((optimized[p] < wait[p]).sum()),
                                "grade4_moved_outside_30": int((d[p] == -1).sum()),
                                "grade2_delayed": int((optimized[n] > wait[n]).sum()),
                                "grade2_advanced": int((optimized[n] < wait[n]).sum()), "ci_low": lo, "ci_high": hi})
            if service == 15:
                region = rows["state"][warmup:]
                for state in np.unique(region[arrivals]):
                    group = p & (region == state)
                    if group.any():
                        strata.append({"period": period, "state_code": int(state), "grade4_n": int(group.sum()),
                                       **{k: float(np.mean(wait[group] <= 30)) for k, wait in waiting.items()}})
    for name, values in (("queue_replay", out), ("queue_paired_changes", changes), ("queue_region", strata)):
        csv(TABLES / f"{name}.csv", values)
    return changes


def decisions(severity, duration, four, queue, criteria):
    sev_c = criteria["severity_classification"]
    rank_c = criteria["severity_ranking"]
    dur_c = criteria["duration_classification"]
    gates = {}
    for v in severity:
        key = v["period"]
        m = v["model"]
        gates[key] = {"severity_precision": m["precision"][-1] >= sev_c["precision_4_min"],
                      "severity_recall": m["recall"][-1] >= sev_c["recall_4_min"],
                      "severity_f1": m["f1"][-1] >= sev_c["f1_4_min"],
                      "severity_over_history": v["vs_history_ci"]["low"] > 0,
                      "ranking_coverage": m["top10"]["coverage"] >= rank_c["coverage_min"],
                      "ranking_lift": m["top10"]["lift"] >= rank_c["lift_min"],
                      "ranking_over_history": m["top10"]["coverage"] > v["historical"]["top10"]["coverage"],
                      "queue_positive": all(q["grade4_delta_share"] > 0 for q in queue if
                                            q["period"] == key and q["service_minutes"] == 15 and q["comparison"] in ("FIFO", "history"))}
    for v in duration:
        m, long = v["model"], v["long_ordinal"]
        con = v["continuous"]
        b = v["baseline"]
        long_c = criteria["duration_long"]
        med_c = criteria["duration_median"]
        int_c = criteria["duration_interval"]
        gates[v["period"]].update({
            "duration_f1": m["macro_f1"] >= dur_c["macro_f1_min"],
            "duration_accuracy": m["accuracy"] >= dur_c["accuracy_min"],
            "duration_long_precision": m["precision"][-1] >= dur_c["long_precision_min"],
            "duration_long_recall": m["recall"][-1] >= dur_c["long_recall_min"],
            "duration_each_recall": min(m["recall"]) >= dur_c["each_recall_min"],
            "duration_extreme": m["extreme"] <= dur_c["long_to_short_max"],
            "duration_gain": m["macro_f1"]-b["macro_f1"] >= dur_c["macro_f1_gain_min"],
            "long_precision": long["precision"][-1] >= long_c["precision_min"],
            "long_recall": long["recall"][-1] >= long_c["recall_min"],
            "long_ap_gain": long["ap"] - max(v["historical"]["ap"], b["ap"]) >= long_c["ap_gain_min"],
            "long_top20_gain": long["top20"]["coverage"] - max(v["historical"]["top20"]["coverage"],
                                                               b["top20"]["coverage"]) >= long_c["top20_coverage_gain_min"],
            "median_mae": con["mae"] <= (1-med_c["relative_mae_reduction_min"]) * con["local_median_mae"],
            "median_ae": con["median_ae"] <= con["local_median_medae"],
            "interval_coverage": con["interval_coverage"] >= int_c["coverage_min"],
            "interval_width": con["interval_width"] <= con["marginal_width"]})
    def passed(keys):
        return all(all(gates[p].get(k, False) for k in keys) for p in ("2022Q4", "2023Q1"))
    perf = {
        "四等级直接分类": all(all(m["model"][k][-1] >= sev_c[f"{k}_4_min"] for k in ("precision", "recall", "f1"))
                          for m in four["periods"].values()),
        "Source1二级与四级分类": passed(("severity_precision", "severity_recall", "severity_f1", "severity_over_history")),
        "高影响事故排序": passed(("ranking_coverage", "ranking_lift", "ranking_over_history", "queue_positive")),
        "事故核实队列模拟": passed(("queue_positive",)),
        "时长直接三分类": passed(("duration_f1", "duration_accuracy", "duration_long_precision", "duration_long_recall",
                             "duration_each_recall", "duration_extreme", "duration_gain")),
        "长时事故二分类": passed(("long_precision", "long_recall", "long_ap_gain", "long_top20_gain")),
        "持续时间中位数": passed(("median_mae", "median_ae")),
        "持续时间预测区间": passed(("interval_coverage", "interval_width"))}
    write(OUT / "diagnostics" / "criterion_by_quarter.json", {
        "facts": {period: {name: bool(value) for name, value in values.items()} for period, values in gates.items()},
        "performance_pass": perf
    })
    return perf


def evaluate(protocol):
    states = {task: read(CHECK / f"{task}_search.json") for task in ("severity", "duration")}
    if any(not state.get("confirmation", {}).get("winner") for state in states.values()):
        raise RuntimeError("No confirmed candidate available for one or more tasks")
    collect_registry(states)
    cohort = Cohort(protocol)
    evidence = {}
    for task, state in states.items():
        evidence[task] = quarter_evidence(cohort, protocol, task, state["confirmation"])
    severity, duration = (states[name]["confirmation"] for name in ("severity", "duration"))
    four = load_result(severity["four"])
    archive_overlap(cohort, severity)
    queue = compare_queue(cohort, protocol, severity)
    perf = decisions(evidence["severity"], evidence["duration"], four, queue, read(CONFIG / "acceptance_criteria.json"))
    final = [{"task": task, "period": v["period"], "method": label, **flatten(v[label])}
             for task, values in evidence.items() for v in values
             for label in ("model", "baseline", "historical", "majority", "random")]
    final.extend({"task": "four", "period": p, "method": label, **flatten(m)}
                 for p, methods in four["periods"].items() for label, m in methods.items())
    csv(OUT / "final_metrics.csv", final)
    write(OUT / "diagnostics" / "evaluation.json", {**evidence, "confirmation_four": four,
                                                    "queue": queue, "performance": perf})
    write(OUT / "best_models.json", {task: {"selected": state["confirmation"], "status": state["status"],
                                           "development_selection": state["winner_config"], "production_accepted": False}
                                     for task, state in states.items()})
    event("evaluation_complete", no_external_confirmation=True)
