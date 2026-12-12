import json
import math
import shutil

import joblib
import numpy as np
import pandas as pd

from .common import (CHECK, DATA, EXPERIMENTS, MODELS, OUT, ROOT, digest, elapsed, event, read,
                     timer, write)
from .experiments import calibrate, classify, scores
from .features import Cohort, Historical, raw_features
from .metrics import ordinal_pair, paired, queue_finish
from .data import NAT, epoch


INFO = {
    "severity": "Source1 且已归档等级为 2/4，目录成员仅用于研究回放",
    "four": "四等级全来源历史报告，输入无匿名来源字段，目录成员仅用于研究回放",
    "duration": "UTC 可判定且记录间隔为 0–1440 分钟，目录成员仅用于研究回放",
    "long": "记录间隔大于 120 分钟的辅助研究，以同一时长适用范围为条件",
    "quantiles": "0–1440 分钟有限范围的历史记录间隔分位数研究"
}
UNITS = {"hour": "local hour 0..23", "dow": "local weekday 0..6", "month": "local month 1..12",
         "lat": "decimal degrees", "lng": "decimal degrees", "temperature_c": "°C", "humidity_pct": "%",
         "pressure_hpa": "hPa", "visibility_km": "km", "wind_speed_kmh": "km/h", "duration": "minutes"}


def export(protocol):
    states = {task: read(CHECK / f"{task}_search.json")["confirmation"] for task in ("severity", "duration")}
    configs = {"severity": states["severity"]["winner"], "four": states["severity"]["four"],
               "duration": states["duration"]["winner"], "long": states["duration"]["ordinal"],
               "quantiles": states["duration"]["quantiles"]}
    cohort = Cohort(protocol)
    history = Historical(cohort)
    for task, exp in configs.items():
        source = EXPERIMENTS / exp
        path = MODELS / task
        path.mkdir(exist_ok=True, parents=True)
        result = read(source / "result.json")
        components = []
        for ix, component in enumerate(result["components"]):
            target = path / f"component_{ix}.joblib"
            shutil.copyfile(OUT / component, target)
            components.append({"file": target.name, "sha256": digest(target)})
        if result["calibrated"]:
            shutil.copyfile(source / "platt.joblib", path / "platt.joblib")
            calibration = {"file": "platt.joblib", "sha256": digest(path / "platt.joblib")}
        else:
            calibration = None
        with np.load(source / "predictions.npz") as data:
            indexes = np.unique(np.linspace(0, len(data["idx"])-1, 40, dtype=int))
            rows = cohort.table[data["idx"][indexes]]
            expected = {"id": rows["id"].tolist(), "p": data["p"][indexes].tolist(), "pred": data["pred"][indexes].tolist()}
            if "q" in data:
                expected["q"] = data["q"][indexes].tolist()
        groups = result["config"]["groups"]
        cutoff = protocol["confirmation"]["cut"]
        fields = history.fields(rows, cutoff)
        matrix = raw_features(rows, groups, fields)
        columns = result["features"]
        catalog = [{"id": int(row["id"]), "time_utc": str(np.datetime64(int(row["s"]), "s")),
                    "encoded_input": {col: float(x) if np.isfinite(x) else None
                                      for col, x in zip(columns, vec, strict=True)}}
                   for row, vec in zip(rows, matrix, strict=True)]
        write(path / "catalog.json", catalog)
        write(path / "offline_verification_reference.json", expected)
        write(path / "evaluation.json", {"periods": result["periods"], "calibrated": result["calibrated"],
                                         "validation": result["archive_status"]})
        if any(g.startswith("history") for g in groups):
            target = path / "frozen_history_coefficients.npz"
            original = DATA / "history_v1" / f"{cutoff[:7]}.npz"
            shutil.copyfile(original, target)
            snapshot = {"file": target.name, "sha256": digest(target)}
        else:
            snapshot = None
        dependencies = ["numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "joblib", "psutil", "tzdata"]
        if result["config"]["engine"] == "cat":
            dependencies.append("catboost")
        (path / "requirements.txt").write_text("\n".join(
            f"{key}=={result['dependencies'][key]}" for key in dependencies
            if result["dependencies"].get(key) not in (None, "unavailable")) + "\n", encoding="utf-8")
        levels = read(DATA / "levels.json")
        write(path / "manifest.json", {"version": f"research-v1-{exp}", "experiment_id": exp,
                                      "scope": INFO[task], "historical_replay_only": True, "components": components,
                                      "catalog_sha256": digest(path / "catalog.json"),
                                      "calibrator": calibration, "frozen_history": snapshot, "inputs": result["inputs"],
                                      "mode": result["config"]["mode"], "rule": result["rule"], "long_cut": result["long_cut"],
                                      "class_order": [2, 4] if task == "severity" else [1, 2, 3, 4] if task == "four"
                                      else ["0–60", ">60–120", ">120–1440"],
                                      "features": columns, "units": {f: UNITS.get(f, "dimensionless") for f in columns},
                                      "category_encoding": {f: levels[f] for f in columns if f in levels},
                                      "allowed_request": {"historical_id": "integer A-${id} suffix"},
                                      "limitations": ["研究队列使用最终归档成员资格", "真实首报版本与标签发布时间未验证",
                                                      "仅允许本地历史目录评分", "外部部署验收待确认"]})
        (path / "README.md").write_text(
            f"# {task} 历史回放包\n\n{INFO[task]}。\n\n"
            f"在项目根目录运行 `python -m model_optimization replay --task {task} {expected['id'][0]}`。"
            "\n\n模型组件含拟合好的预处理器。manifest 记录字段顺序、类别字典和权重指纹。"
            "目录保存固定特征，调用方只提交目录 ID。已知历史结果另存于验证文件，用于离线一致性测试。"
            "\n\n依赖通过 requirements.txt 复现，调用代码位于项目 model_optimization 模块。\n", encoding="utf-8")


class Replay:
    def __init__(self, task):
        base = MODELS / task
        self.task = task
        self.config = read(base / "manifest.json")
        def verified(item):
            path = base / item["file"]
            if digest(path) != item["sha256"]:
                raise ValueError("Model or preprocessor fingerprint differs from the signed-off bundle")
            return joblib.load(path)
        self.models = [verified(m) for m in self.config["components"]]
        c = self.config["calibrator"]
        self.calibration = verified(c) if c else None
        if digest(base / "catalog.json") != self.config["catalog_sha256"]:
            raise ValueError("Catalog fingerprint mismatch")
        self.catalog = {row["id"]: row for row in read(base / "catalog.json")}

    def matrix(self, records):
        names = self.config["features"]
        x = np.empty((len(records), len(names)), np.float32)
        for i, record in enumerate(records):
            if set(record) != set(names):
                raise ValueError("Invalid internal catalog field set")
            for j, name in enumerate(names):
                v = record[name]
                if v is not None and (type(v) not in (float, int) or not math.isfinite(v)):
                    raise ValueError("Invalid internal catalog value")
                x[i, j] = v if v is not None else np.nan
        return x

    def score_catalog(self, records):
        p, q, _ = scores(self.models, self.matrix(records), self.config["mode"])
        p = calibrate(p, self.calibration)
        return p, classify(p, self.config["rule"]), q

    def predict_many(self, ids):
        if not isinstance(ids, list) or not 1 <= len(ids) <= 100 or any(type(i) is not int for i in ids):
            raise ValueError("Expected list of 1–100 historical integer IDs")
        if any(i not in self.catalog for i in ids):
            raise ValueError("ID outside the validated historical replay catalog")
        p, pred, q = self.score_catalog([self.catalog[i]["encoded_input"] for i in ids])
        return [{"historical_id": i, "model_version": self.config["version"], "research_only": True,
                 "scores": p[j].tolist(), "historical_rule_class": self.config["class_order"][pred[j]],
                 **({"interval_quantiles_minutes": q[j].tolist()} if q is not None else {}),
                 **({"long_flag": bool(p[j, -1] >= self.config["long_cut"])} if self.task == "long" else {})}
                for j, i in enumerate(ids)]


def reject(call, *args):
    try:
        call(*args)
    except ValueError:
        return True
    raise AssertionError("Invalid request was accepted")


def test(protocol):
    assert duration_boundaries() == [0, 0, 1, 1, 2, 2]
    p, violations = ordinal_pair(np.array([.2, .8]), np.array([.6, .3]))
    np.testing.assert_allclose(p, [[.6, 0, .4], [.2, .5, .3]])
    assert violations == .5
    np.testing.assert_array_equal(queue_finish(np.array([0, 1, 2]), np.array([1, 1, 1]),
                                               np.array([0, 0, 1]), 1), [1, 179/60, 118/60])
    for path in (DATA / "history_v1").glob("*.json"):
        log = read(path)
        assert log["max_end"] < log["cutoff"]
    for path in (DATA / "roles").glob("*.npz"):
        meta = read(path.with_suffix(".json"))
        table = np.load(DATA / "cohort.npy", mmap_mode="r")
        with np.load(path) as data:
            for label, cutoff in (("train", "cut"), ("calibration", "selection"), ("selection", "evaluation")):
                end = table["e"][data[label]]
                assert np.all((end != NAT) & (end < epoch(meta[cutoff])))
            assert len(np.unique(np.concatenate([data[x] for x in data.files]))) == sum(len(data[x]) for x in data.files)
    archive_checks = {}
    from severity.delivery import ReplayModel
    older = ReplayModel()
    ids = list(older.catalog)[:12]
    older_res = older.predict_batch([{"mode": "historical_replay", "replay_id": i} for i in ids])
    assert all(item["status"] == "ok" for item in older_res)
    for i, item in zip(ids, older_res, strict=True):
        assert abs(older.predict({"mode": "historical_replay", "replay_id": i})["score"] - item["score"]) < 1e-10
    archive_checks["severity_frozen_replay_12"] = True
    calibration_tests = []
    for task in INFO:
        start = timer()
        model = Replay(task)
        reference = read(MODELS / task / "offline_verification_reference.json")
        ids = reference["id"]
        expected = reference["p"]
        batch = model.predict_many(ids)
        np.testing.assert_allclose([x["scores"] for x in batch], expected, atol=3e-7, rtol=0)
        one = model.predict_many([ids[0]])[0]
        np.testing.assert_allclose(one["scores"], batch[0]["scores"], atol=1e-12, rtol=0)
        new_batch = model.predict_many([ids[-1], ids[0], ids[-1]])
        np.testing.assert_allclose(new_batch[1]["scores"], one["scores"], atol=1e-12, rtol=0)
        record = model.catalog[ids[0]]["encoded_input"]
        swapped = dict(reversed(list(record.items())))
        np.testing.assert_array_equal(model.matrix([record]), model.matrix([swapped]))
        reduced = dict(list(record.items())[1:])
        reject(model.matrix, [reduced])
        reject(model.matrix, [{**record, "severity": 4, "end_time": 0}])
        reject(model.predict_many, [None])
        reject(model.predict_many, [-1])
        reject(model.predict_many, [{"mode": "manual", "raw_fields": record}])
        reject(model.matrix, [{**record, next(iter(record)): float("inf")}])
        unknown = {**record, **{k: None for k in model.config["category_encoding"]}}
        assert np.isfinite(model.score_catalog([unknown])[0]).all()
        expected_decisions = [model.config["class_order"][i] for i in reference["pred"]]
        assert [x["historical_rule_class"] for x in batch] == expected_decisions
        if "q" in reference:
            np.testing.assert_allclose([x["interval_quantiles_minutes"] for x in batch], reference["q"], atol=1e-4, rtol=0)
        warm = timer()
        for _ in range(10):
            model.predict_many(ids)
        timing = elapsed(warm)
        calibration_tests.append({"task": task, "status": "pass", "catalog_rows": len(ids),
                                  "batch_40_ms_mean": timing["seconds"] * 100, **elapsed(start)})
        write(MODELS / task / "input_output_example.json", {"input": [ids[0]], "output": [one]})
    write(OUT / "diagnostics" / "engineering_verification.json",
          {"research_replay_packages": calibration_tests, "archived": archive_checks, "site_integration": "pending",
           "checks": ["reload", "single", "batch", "batch composition", "field order", "missing or extra fields",
                      "nonfinite", "unknown category", "out of scope", "offline parity", "blocked label/end-time input",
                      "label availability cutoff", "disjoint roles", "history timestamps"]})
    event("tests_complete", replay_packages=len(calibration_tests))


def duration_boundaries():
    from .features import duration_class
    return duration_class(np.array([0, 60, 60.001, 120, 120.001, 1440])).tolist()
