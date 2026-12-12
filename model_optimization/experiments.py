import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .common import (CHECK, CONFIG, DATA, EXPERIMENTS, MODELS, OUT, digest, elapsed, event, now,
                     read, revision, timer, versions, write)
from .features import CATEGORICAL, PORTABLE, Cohort, Historical, columns, duration_class, raw_features, train_features
from .metrics import binary_threshold, decision_weights, ordinal_pair, paired, probabilities_metrics


def candidate(name, engine, groups=PORTABLE, mode="direct", weight=1., scope=None, fraction=1.):
    return {"name": name, "engine": engine, "groups": list(groups), "mode": mode, "weight": weight,
            "scope": scope, "fraction": fraction}


SEVERITY = (
    ("可用输入和线性基线", (
        candidate("logistic", "logistic"), candidate("time_geo", "logistic", ("time", "geo")),
        candidate("time", "logistic", ("time",)), candidate("four_levels", "lgb", scope="four"))),
    ("非线性、事前历史与类别权重", (
        candidate("tree", "lgb"), candidate("history", "lgb", (*PORTABLE, "history20", "history5")),
        candidate("weighted", "lgb", weight=2.), candidate("no_facilities", "lgb", tuple(g for g in PORTABLE if g != "facilities")))),
    ("定位与天气、道路类别、历史粒度", (
        candidate("geo", "lgb", ("geo",)), candidate("no_weather", "lgb", tuple(g for g in PORTABLE if g != "weather")),
        candidate("no_road", "lgb", tuple(g for g in PORTABLE if g != "road")),
        candidate("history20", "lgb", (*PORTABLE, "history20")))),
    ("固定时间窗的嵌套训练规模", tuple(candidate(f"size_{v}", "lgb", fraction=v/100) for v in (10, 25, 50, 75)))
)
DURATION = (
    ("可用输入和同样本树模型基线", (
        candidate("tree", "lgb"), candidate("logistic", "logistic"),
        candidate("time", "lgb", ("time",)), candidate("time_geo", "lgb", ("time", "geo")))),
    ("有序分解、不同历史网格和可移植 CatBoost", (
        candidate("ordinal", "lgb", mode="ordinal"), candidate("history", "lgb", (*PORTABLE, "history20", "history5")),
        candidate("history20", "lgb", (*PORTABLE, "history20")), candidate("catboost_portable", "cat"))),
    ("量化极端误差及关键字段增量", (
        candidate("quantiles", "lgb", mode="quantiles"), candidate("no_weather", "lgb", tuple(g for g in PORTABLE if g != "weather")),
        candidate("no_facilities", "lgb", tuple(g for g in PORTABLE if g != "facilities")),
        candidate("no_road", "lgb", tuple(g for g in PORTABLE if g != "road")))),
    ("固定时间窗的嵌套训练规模", tuple(candidate(f"size_{v}", "lgb", fraction=v/100) for v in (10, 25, 50, 75))),
    ("数据来源的增量和地理单组", (candidate("known_source", "lgb", (*PORTABLE, "source")),
                                             candidate("geo", "lgb", ("geo",))))
)
SEVERITY = (SEVERITY[0], SEVERITY[3], SEVERITY[1], SEVERITY[2])
DURATION = (DURATION[0], DURATION[3], DURATION[4], DURATION[1], DURATION[2])
BASE = {"severity": SEVERITY[0][1][0], "duration": DURATION[0][1][0]}


class BudgetStop(RuntimeError):
    pass


class Budget:
    def __init__(self, protocol):
        self.limits = protocol["budget"]
        self.path = OUT / "training_budget.json"
        self.state = read(self.path) if self.path.exists() else {
            "limits": self.limits, "fits": [], "rounds": {}, "started_utc": now(), "interrupted_fits": 0
        }
        for row in self.state["fits"]:
            if row["status"] == "started":
                row["status"] = "interrupted"
                self.state["interrupted_fits"] += 1
                event("fit_interrupted", experiment_id=row["experiment_id"], component=row["component"])
        self.save()

    def save(self):
        self.state["task_started"] = {task: sum(r["task"] == task for r in self.state["fits"])
                                      for task in ("severity", "duration")}
        self.state["started_count"] = len(self.state["fits"])
        self.state["successful_count"] = sum(r["status"] == "complete" for r in self.state["fits"])
        self.state["actual_fit_wall_seconds"] = sum(r.get("resources", {}).get("seconds", 0) for r in self.state["fits"])
        self.state["wall_since_start_seconds"] = (datetime.now(timezone.utc)
                                                  - datetime.fromisoformat(self.state["started_utc"])).total_seconds()
        write(self.path, self.state)

    def available(self, task):
        self.save()
        if self.state["started_count"] >= self.limits["fits_total"]:
            raise BudgetStop("total_fit_limit")
        if self.state["task_started"][task] >= self.limits["fits_per_task"]:
            raise BudgetStop("task_fit_limit")
        if self.state["wall_since_start_seconds"] >= self.limits["max_hours"] * 3600:
            raise BudgetStop("wall_time_limit")

    def fit(self, task, exp, name, target, function):
        if target.exists():
            for row in reversed(self.state["fits"]):
                if row["experiment_id"] == exp and row["component"] == name:
                    if row["status"] == "interrupted":
                        row["status"] = "complete"
                        row["recovered_committed_component"] = True
                        self.save()
                    break
            return joblib.load(target)
        self.available(task)
        row = {"task": task, "experiment_id": exp, "component": name, "start_utc": now(), "status": "started"}
        self.state["fits"].append(row)
        self.save()
        start = timer()
        try:
            model = function()
            temp = target.with_suffix(".partial.joblib")
            joblib.dump(model, temp, compress=2)
            temp.replace(target)
            iterations = getattr(model, "n_estimators_", getattr(model, "tree_count_", None))
            if iterations is not None:
                row["boosting_iterations"] = int(iterations)
            row["status"] = "complete"
            return model
        except Exception as error:
            row.update(status="failed", error=repr(error))
            event("fit_failed", experiment_id=exp, component=name, error=repr(error))
            raise
        finally:
            row.update(end_utc=now(), resources=elapsed(start))
            self.save()


class Predictor:
    def __init__(self, engine, feature_names, settings):
        self.engine = engine
        self.feature_names = feature_names
        self.settings = settings
        self.categorical = [i for i, name in enumerate(feature_names) if name in CATEGORICAL]

    def prepare(self, x):
        if self.engine == "logistic":
            return x
        frame = pd.DataFrame(x, columns=self.feature_names)
        for i, known in self.levels.items():
            col = self.feature_names[i]
            kept = frame[col].where(frame[col].isin(known))
            if self.engine == "cat":
                frame[col] = kept.fillna(-1).astype(np.int32)
            else:
                frame[col] = pd.Categorical(kept, categories=known)
        return frame

    def fit(self, x, y, mode, weight=1., quantile=None):
        self.levels = {i: np.unique(x[np.isfinite(x[:, i]), i]).tolist() for i in self.categorical}
        p = self.settings["parameters"]
        seed, n_jobs = self.settings["seed"], self.settings["threads"]
        class_weight = None if weight == 1 else {0: 1., 1: weight}
        if self.engine == "logistic":
            numerics = [i for i in range(x.shape[1]) if i not in self.categorical]
            prep = ColumnTransformer([
                ("numbers", make_pipeline(SimpleImputer(add_indicator=True, keep_empty_features=True), StandardScaler()), numerics),
                ("categories", OneHotEncoder(handle_unknown="ignore", min_frequency=10, dtype=np.float32), self.categorical)
            ])
            # The compressed bundle contains both the fitted encoder and estimator.
            self.model = make_pipeline(prep, LogisticRegression(C=p["logistic_C"], max_iter=250,
                                         solver="lbfgs", class_weight=class_weight, random_state=seed))
        elif self.engine == "cat":
            from catboost import CatBoostClassifier
            self.model = CatBoostClassifier(iterations=p["cat_iterations"], depth=p["cat_depth"],
                                            learning_rate=p["learning_rate"], thread_count=n_jobs, random_seed=seed,
                                            cat_features=self.categorical, verbose=False, allow_writing_files=False,
                                            used_ram_limit="1400mb")
        else:
            from lightgbm import LGBMClassifier, LGBMRegressor
            common = dict(n_estimators=p["lgb_iterations"], learning_rate=p["learning_rate"],
                          num_leaves=p["leaves"], n_jobs=n_jobs, random_state=seed, verbosity=-1,
                          force_col_wise=True, min_child_samples=60, reg_lambda=3, deterministic=True)
            self.model = (LGBMRegressor(objective="quantile", alpha=quantile, **common) if mode == "regression"
                          else LGBMClassifier(class_weight=class_weight, **common))
        self.model.fit(self.prepare(x), y)
        self.n_estimators_ = getattr(self.model, "n_estimators_", getattr(self.model, "tree_count_", None))
        return self

    def probabilities(self, x):
        return self.model.predict_proba(self.prepare(x))

    def continuous(self, x):
        return self.model.predict(self.prepare(x))


def targets(table, task):
    if task == "duration":
        return duration_class(table["dur"])
    if task == "four":
        return table["y"] - 1
    return (table["y"] == 4).astype(np.int8)


def scores(models, x, mode):
    if mode == "quantiles":
        raw = np.column_stack([m.continuous(x) for m in models])
        q = np.sort(np.clip(raw, 0, 1440), axis=1)
        return np.eye(3)[duration_class(q[:, 1])], q, float((np.diff(raw, axis=1) < 0).any(axis=1).mean())
    if mode == "ordinal":
        a, b = [m.probabilities(x)[:, 1] for m in models]
        probability, violation = ordinal_pair(a, b)
        return probability, None, violation
    return models[0].probabilities(x), None, 0.


def logits(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def calibrate(p, model):
    if model is None:
        return p
    return model.predict_proba(logits(p[:, -1]))


def classify(p, rule):
    if "threshold" in rule:
        return (p[:, -1] >= rule["threshold"]).astype(np.int8)
    return (p * rule["weights"]).argmax(axis=1).astype(np.int8)


def slices(rows):
    date = pd.to_datetime(rows["s"], unit="s", utc=True).tz_localize(None)
    return {str(period): np.asarray(date.to_period("Q") == period) for period in date.to_period("Q").unique()}


class Lab:
    def __init__(self, protocol):
        self.protocol = protocol
        self.cohort = Cohort(protocol)
        self.history = Historical(self.cohort)
        self.budget = Budget(protocol)
        self.revision = revision()
        self.data_fingerprint = read(DATA / "cohort.json")["feature_matrix_sha256"]
        self.spec_fingerprint = digest(CONFIG / "freeze.json")
        self.roles_cache = {}

    def roles(self, fold, task):
        key = (fold["id"], task)
        if key not in self.roles_cache:
            self.roles_cache[key] = self.cohort.roles(fold, task)
            ids, meta = self.roles_cache[key]
            folder = DATA / "roles"
            folder.mkdir(exist_ok=True)
            path = folder / f"{task}_{fold['id']}.npz"
            if not path.exists():
                np.savez_compressed(path, **dict(zip(("train", "calibration", "selection", "evaluation"), ids, strict=True)))
            write(path.with_suffix(".json"), meta)
        return self.roles_cache[key]

    def experiment(self, task, fold, spec, round_no, hypothesis, platt=False):
        name = spec["name"] + ("_platt" if platt else "")
        exp = f"{task}-r{round_no:02}-{name}-{fold['id']}"
        directory = EXPERIMENTS / exp
        result = directory / "result.json"
        if result.exists():
            saved = read(result)
            if saved["inputs"]["matrix"] != self.data_fingerprint or saved["config"] != spec:
                raise RuntimeError(f"Cached experiment conflicts with active protocol: {exp}")
            return saved
        directory.mkdir(parents=True, exist_ok=True)
        print(exp, flush=True)
        local_timer = timer()
        scope = spec["scope"] or task
        (train, cal, select, eval_ids), meta = self.roles(fold, scope)
        train = train[:int(len(train) * spec["fraction"])]
        t = self.cohort.table
        names = columns(spec["groups"])
        x_train = train_features(self.cohort, self.history, train, spec["groups"])
        y_train = targets(t[train], scope)
        plan = {"experiment_id": exp, "task": task, "scope": scope, "round": round_no, "hypothesis": hypothesis,
                "config": spec, "seed": self.protocol["seed"], "feature_version": "portable-and-monthly-v1",
                "features": names, "roles": {**meta, "train": len(train)}, "fold": fold["id"],
                "inputs": {"matrix": self.data_fingerprint, "protocol": self.spec_fingerprint,
                           "training_indices": hashlib.sha256(train.tobytes()).hexdigest()},
                "code": self.revision, "dependencies": versions()}
        write(directory / "plan.json", plan)
        mode = spec["mode"]
        items = ([("above60", (y_train > 0).astype(np.int8), None), ("above120", (y_train > 1).astype(np.int8), None)]
                 if mode == "ordinal" else
                 [(f"q{int(q * 100)}", t["dur"][train], q) for q in (0.1, 0.5, 0.9)]
                 if mode == "quantiles" else [("direct", y_train, None)])
        models = []
        components = []
        for part, y, q in items:
            def train_one():
                return Predictor(spec["engine"], names, self.protocol).fit(
                    x_train, y, "regression" if q is not None else "classification", spec["weight"], q)
            target = directory / f"{part}.joblib"
            uncalibrated_target = EXPERIMENTS / f"{task}-r{round_no:02}-{spec['name']}-{fold['id']}" / target.name
            if platt and uncalibrated_target.exists():
                model = joblib.load(uncalibrated_target)
                target = uncalibrated_target
            else:
                model = self.budget.fit(task, exp, part, target, train_one)
            components.append(str(target.relative_to(OUT)))
            models.append(model)
        cutoff = fold["cut"]
        def scoring(ids):
            rows = t[ids]
            hist = self.history.fields(rows, cutoff)
            assert (rows["s"] >= self.history.snapshot(cutoff)["audit"][1]).all()
            values = raw_features(rows, spec["groups"], hist)
            probability, quantiles, crossing = scores(models, values, mode)
            return targets(rows, scope), probability, quantiles, crossing, hist
        calibration = None
        if platt:
            yc, pc, _, _, _ = scoring(cal)
            calibration = self.budget.fit(task, exp, "platt", directory / "platt.joblib", lambda:
                                          LogisticRegression(C=1e4, random_state=self.protocol["seed"]).fit(logits(pc[:, -1]), yc))
        ys, ps, _, _, _ = scoring(select)
        ps = calibrate(ps, calibration)
        rule = ({"threshold": binary_threshold(ys, ps[:, -1], 0.60)} if scope == "severity" else
                {"weights": decision_weights(ys, ps, enabled=mode != "quantiles")} if scope == "duration" else
                {"weights": [1] * 4})
        long_cut = binary_threshold(ys == 2, ps[:, -1], 0.55) if scope == "duration" else None
        ye, uncalibrated, q, crossed, hist = scoring(eval_ids)
        pe = calibrate(uncalibrated, calibration)
        pred = classify(pe, rule)
        trp = calibrate(scores(models, x_train, mode)[0], calibration)
        train_metrics = probabilities_metrics(y_train, trp, classify(trp, rule), scope)
        del x_train, trp
        outputs = {"idx": eval_ids, "truth": ye, "p": pe.astype(np.float32), "pred": pred,
                   "raw_p": uncalibrated.astype(np.float32), "selection_truth": ys,
                   "selection_p": ps.astype(np.float32), "long_cut": np.array(long_cut if long_cut is not None else np.nan)}
        if q is not None:
            outputs["q"] = q.astype(np.float32)
        base_p = None
        if scope == "severity":
            history = hist["hist_space_time"]
            base_p = np.column_stack([1 - history, history])
            outputs["recent_p"] = np.full(len(ye), y_train.mean(), dtype=np.float32)
        elif scope == "duration":
            base_p = hist["historical_p_duration"]
            outputs["local_median"] = hist["historical_median"]
            outputs["global_q"] = np.asarray(hist["marginal"])
        prior = (np.bincount(y_train, minlength=pe.shape[1]) + .5) / (len(y_train) + pe.shape[1] / 2)
        outputs["train_prior"] = prior
        if base_p is not None:
            outputs["base_p"] = base_p.astype(np.float32)
        e_rows = t[eval_ids]
        by_period = {}
        for period, mask in slices(e_rows).items():
            current = {"model": probabilities_metrics(ye[mask], pe[mask], pred[mask], scope)}
            current["majority"] = probabilities_metrics(ye[mask], np.broadcast_to(prior, pe[mask].shape),
                                                         np.full(mask.sum(), prior.argmax(), dtype=int), scope)
            if base_p is not None:
                current["historical"] = probabilities_metrics(ye[mask], base_p[mask], base_p[mask].argmax(axis=1), scope)
            by_period[period] = current
        np.savez_compressed(directory / "predictions.partial.npz", **outputs)
        (directory / "predictions.partial.npz").replace(directory / "predictions.npz")
        data = {**plan, "rule": rule, "test_monotonicity_violations": crossed, "long_cut": long_cut,
                "train_metrics": train_metrics, "periods": by_period, "calibrated": platt,
                "components": components,
                "archive_status": "retrospective; final periods previously inspected",
                "predictions_sha256": digest(directory / "predictions.npz"), "resources": elapsed(local_timer)}
        write(result, data)
        event("experiment_complete", experiment_id=exp, config=name, fold=fold["id"])
        return data

    def bootstrap(self, new, old, period):
        with np.load(EXPERIMENTS / new["experiment_id"] / "predictions.npz") as n, np.load(
            EXPERIMENTS / old["experiment_id"] / "predictions.npz") as b:
            np.testing.assert_array_equal(n["idx"], b["idx"])
            idx = n["idx"]
            mask = slices(self.cohort.table[idx])[period]
            return paired(n["truth"][mask], n["pred"][mask], b["pred"][mask], self.cohort.table["s"][idx[mask]],
                          new["task"], self.protocol["seed"], self.protocol["bootstraps"],
                          n["p"][mask, -1], b["p"][mask, -1])

    def choose(self, task, challenger, incumbent):
        period_values = lambda data, name: [row["periods"][row["fold"]]["model"][name] for row in data]
        if task == "severity":
            deltas = np.array([a["coverage"] - b["coverage"] for a, b in zip(
                period_values(challenger, "top10"), period_values(incumbent, "top10"), strict=True)])
            guard = np.mean(period_values(challenger, "ap")) >= np.mean(period_values(incumbent, "ap")) - .005
            min_gain = self.protocol["selection"]["min_severity_coverage_gain"]
        else:
            deltas = np.subtract(period_values(challenger, "macro_f1"), period_values(incumbent, "macro_f1"))
            guard = max(np.subtract(period_values(challenger, "extreme"), period_values(incumbent, "extreme"))) <= .02
            min_gain = self.protocol["selection"]["min_duration_macro_f1_gain"]
        intervals = [self.bootstrap(a, b, a["fold"]) for a, b in zip(challenger, incumbent, strict=True)]
        stable = any(deltas[i] > 0 and deltas[i + 1] > 0 for i in range(len(deltas) - 1))
        positive = sum(row["low"] > 0 for row in intervals) >= 2
        return {"retained": bool(deltas.mean() >= min_gain and stable and guard and positive),
                "delta": deltas.tolist(), "mean_delta": float(deltas.mean()), "guard": bool(guard),
                "intervals": intervals}

    def run(self, task):
        path = CHECK / f"{task}_search.json"
        rounds = SEVERITY if task == "severity" else DURATION
        state = read(path) if path.exists() else {"rounds": [], "no_improvement": 0, "best": None, "status": "search"}
        if state["status"] == "complete":
            return state
        development = self.protocol["development"]
        baseline = []
        best = []
        if state["best"]:
            best = [read(EXPERIMENTS / exp / "result.json") for exp in state["best"]]
        try:
            if state["status"] == "search":
                for j, (hypothesis, specs) in enumerate(rounds, start=1):
                    if j <= len(state["rounds"]):
                        continue
                    if j > self.budget.limits["rounds_per_task"] or state["no_improvement"] >= self.budget.limits["patience_rounds"]:
                        break
                    if len(specs) > self.budget.limits["candidates_per_round"]:
                        raise RuntimeError("Too many candidates in frozen round")
                    comparisons = {}
                    improvement = False
                    for spec in specs:
                        folds = development if spec["fraction"] == 1. else [development[1]]
                        try:
                            values = [self.experiment(task, fold, spec, j, hypothesis) for fold in folds]
                        except (ImportError, MemoryError, OSError, ValueError, RuntimeError) as error:
                            if isinstance(error, BudgetStop):
                                raise
                            comparisons[spec["name"]] = {"status": "failed", "error": repr(error)}
                            event("candidate_failed", task=task, round=j, candidate=spec["name"], error=repr(error))
                            continue
                        record = {"status": "complete", "experiment_ids": [v["experiment_id"] for v in values]}
                        if spec["name"] == BASE[task]["name"]:
                            best = values
                            baseline = values
                            record["retained"] = True
                        elif (best and len(folds) == 3 and spec["scope"] is None
                              and spec["mode"] != "quantiles" and "source" not in spec["groups"]):
                            record.update(self.choose(task, values, best))
                            if record["retained"]:
                                best = values
                                improvement = True
                        comparisons[spec["name"]] = record
                    valid = any("mean_delta" in row for row in comparisons.values())
                    state["no_improvement"] = 0 if improvement else state["no_improvement"] + int(valid)
                    state["rounds"].append({"round": j, "hypothesis": hypothesis, "candidates": comparisons,
                                            "substantive_improvement": improvement})
                    state["best"] = [v["experiment_id"] for v in best]
                    self.budget.state["rounds"][task] = len(state["rounds"])
                    self.budget.save()
                    write(path, state)
                    event("round_complete", task=task, round=j, substantive_improvement=improvement,
                          no_improvement=state["no_improvement"])
                if not best:
                    raise RuntimeError(f"No valid baseline for {task}")
                state["status"] = "locked"
                state["stop"] = ("three_nonimproving_rounds" if state["no_improvement"] >= self.budget.limits["patience_rounds"]
                                 else "planned_distinct_hypotheses_exhausted")
                state["winner_config"] = best[0]["config"]
                state["winner_round"] = best[0]["round"]
                state["locked_utc"] = now()
                write(path, state)
                event("confirmation_locked", task=task, configuration=state["winner_config"]["name"], reason=state["stop"])
            fold = self.protocol["confirmation"]
            specs = {"baseline": (BASE[task], 1, False),
                     "winner": (state["winner_config"], state["winner_round"], task == "severity")}
            if task == "severity":
                specs["four"] = (SEVERITY[0][1][-1], 1, False)
            else:
                specs["ordinal"] = (DURATION[3][1][0], 4, False)
                specs["quantiles"] = (DURATION[4][1][0], 5, False)
            for key, (spec, num, platt) in specs.items():
                v = self.experiment(task, fold, spec, num, "锁定后的历史确认与同样本基线", platt)
                state.setdefault("confirmation", {})[key] = v["experiment_id"]
                write(path, state)
            state["status"] = "complete"
        except BudgetStop as error:
            state.update(status="budget_stopped", stop=str(error))
            event("budget_stopped", task=task, reason=str(error))
        write(path, state)
        return state
