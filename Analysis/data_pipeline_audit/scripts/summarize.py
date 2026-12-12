"""Join audit evidence, compute effect sizes, and publish the sample-flow and comparison tables."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from importlib.metadata import version

import numpy as np
import pandas as pd

from audit_public import ROOT, OUT, COHORTS, ANALYSIS, DATA
from compare_catboost_ids import set_stats

REPORT = OUT.parent


def load(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def csv(name):
    return pd.read_csv(OUT / name)


def export(name, rows, base=OUT):
    pd.DataFrame(rows).to_csv(base / name, index=False, encoding="utf-8-sig")


def fingerprints():
    paths = [ROOT / item for item in [
        "US_Accidents_March23.csv", "README.md", "进度记录.md", "Research_Scope.txt",
        "Severity_Task_Scope.txt", "Severity_Evaluation_Plan.txt", "clean_data.py", "prepare_model.py", "weather_processing.py",
        "severity/model.py", "severity/README.md", "severity/__main__.py", "severity/delivery.py", "weather_association/cohorts.py",
        "Data_Preparation/03_Cleaned_Data.csv", "Data_Preparation/04_Data_Dictionary.xlsx",
        "Data_Preparation/05_Data_Splitting_Report.docx", "Data_Preparation/06_Cleaning_Log.csv", "Data_Preparation/_stats.json",
        "Data_Preparation/08_Severity_Data.csv", "Data_Preparation/08_Duration_Data.csv", "Data_Preparation/08_Final_Data.csv",
        "Data_Preparation/09_Final_Log.csv", "Data_Preparation/legacy_prepare.py",
    ]]
    paths += list((ROOT / "best_duration_model").rglob("*"))
    for relative in [
        "severity_final_holdout/freeze.json", "severity_final_holdout/predictions.npz",
        "severity_final_holdout/rows.csv.gz", "severity_final_holdout/cohort.json",
        "severity_diagnostic12/cohorts.json", "severity_feature_comparison/2021_B_model.joblib",
        "severity_feature_comparison/2021_train_base_rows.npy", "severity_feature_comparison/2020Q4_train_base_rows.npy",
        "severity_feature_comparison/2021_B_predictions.npz", "severity_feature_comparison/2020Q4_B_predictions.npz",
        "severity_separated_evaluation/2021_roles.csv.gz", "severity_separated_evaluation/2020Q4_roles.csv.gz",
        "severity_separated_evaluation/2021_evaluation.npz", "severity_separated_evaluation/2020Q4_evaluation.npz",
        "severity_simplification/model.joblib", "severity_simplification/selection_lock.json", "severity_simplification/predictions.npz",
        "severity_binary/roles.csv.gz", "severity_source1/development_roles.csv.gz", "severity_source1/evaluation_rows.csv.gz",
        "severity_rolling/cache_index.json", "severity_operational/data_readiness.json",
        "severity_delivery/replay_catalog.json", "severity_delivery/build_replay_catalog.py",
        "severity_delivery/模型评价统计表/replay_verification.csv",
        "duration_target_audit/counts.json", "duration_target_audit/target_decision.json",
    ]:
        paths.append(ANALYSIS / relative)
    paths += list((ANALYSIS / "severity_operational").glob("*_completion.npz"))
    paths.extend((REPORT / "scripts").glob("*.py"))
    rows = []
    for path in sorted(set(paths)):
        if path.is_file() and path.suffix != ".pyc":
            with path.open("rb") as stream:
                sha = hashlib.file_digest(stream, "sha256").hexdigest()
            rows.append({"file": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": sha})
    export("input_code_fingerprints.csv", rows)
    git_output = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    versions = {"git_head": git_output, "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
                **{package: version(package) for package in ["scikit-learn", "matplotlib", "openpyxl", "python-docx", "tzdata"]}}
    (OUT / "run_environment.json").write_text(json.dumps(versions, indent=2), encoding="utf-8")


def effects():
    f = pd.read_csv(OUT / "cohort_counts.csv", dtype={"level": "string"})
    f = f.pivot(index=["dimension", "level"], columns="cohort", values="n").reindex(columns=list(COHORTS)).fillna(0).astype("int64")
    f.columns.name = None
    grouped = f.groupby(level="dimension").transform("sum")
    portions = f / grouped.replace(0, np.nan)
    output = f.copy()
    distance = []
    for cohort in COHORTS:
        output[cohort + "_composition"] = portions[cohort]
        output[cohort + "_retained_from_A"] = f[cohort] / f[COHORTS[0]].replace(0, np.nan)
        output[cohort + "_delta_pp_from_A"] = 100 * (portions[cohort] - portions[COHORTS[0]])
        for dim, v in output[cohort + "_delta_pp_from_A"].abs().groupby(level="dimension"):
            distance.append({"dimension": dim, "cohort": cohort, "total_variation_vs_A": v.sum() / 200})
    for prior, after in [("A_clean", "B_weather"), ("B_weather", "C_severity"), ("C_severity", "D_duration"),
                         ("C_severity", "E_logistic_actual")]:
        output[f"{after}_retained_from_{prior}"] = f[after] / f[prior].replace(0, np.nan)
    output.reset_index().to_csv(OUT / "cohort_selection_effects.csv", index=False, encoding="utf-8-sig")
    export("cohort_total_variation.csv", distance)
    dist = csv("duration_histogram.csv")
    moments = load("public_replay.json")["duration_0_1440_moments_n_sum_sumsq"]
    n0, s0, sq0 = moments[COHORTS[0]]
    ref = s0 / n0
    std0 = np.sqrt(sq0 / n0 - ref ** 2)
    rows = []
    for label, (n, s, sq) in moments.items():
        mean = s / n
        std = np.sqrt(sq / n - mean ** 2)
        part = dist.loc[dist.cohort.eq(label)].sort_values("lo")
        bracket = part.loc[part.n.cumsum() >= n / 2].iloc[0]
        rows.append({"cohort": label, "valid_duration_0_1440_n": n, "mean_min": mean, "sd_min": std,
                     "median_bin_lo_min": bracket.lo, "median_bin_hi_min": bracket.hi,
                     "smd_vs_A_equal_weight_sd": (mean - ref) / np.sqrt((std ** 2 + std0 ** 2) / 2)})
    export("duration_effect_sizes.csv", rows)


def identifiers_and_duration_variants():
    clean_index = np.load(OUT / "clean_to_raw_row.npy", mmap_mode="r")
    tasks = np.load(OUT / "public_task_base_rows.npz")
    duration_rows = tasks["duration_min"]
    public_test, cursor = [], 0
    support = Counter()
    for f in pd.read_csv(DATA / "08_Duration_Data.csv", usecols=["split", "duration_min"], chunksize=300_000):
        mask = f.split.eq("test")
        public_test.append(clean_index[duration_rows[cursor:cursor + len(f)][mask]])
        support.update(np.searchsorted([60., 120.], f.loc[mask, "duration_min"], side="left"))
        cursor += len(f)
    assert cursor == len(duration_rows)
    a = np.concatenate(public_test)
    counts = csv("duration_rule_sensitivity_by_year.csv").groupby(["scenario","duration_class_index"]).n.sum()
    actual_counts = csv("catboost_verified_aggregates.csv").set_index("role").loc["test"]
    rows = [{"scenario": "PUBLIC", "evidence": "verified public indices", "n": len(a),
             **dict(zip(["short", "middle", "long"], [support[i] for i in range(3)]))},
            {"scenario": "CATBOOST", "evidence": "archived aggregate; membership absent", "n": int(actual_counts.n),
             **dict(zip(["short", "middle", "long"], [int(actual_counts[col]) for col in ["short_le60", "middle_gt60_le120", "long_gt120_le1440"]]))}]
    with np.load(OUT / "duration_rule_sensitivity_raw_rows.npz") as test:
        for name in test.files:
            summary, _, _ = set_stats(a, test[name])
            rows.append({"scenario": name, "evidence": "counterfactual only", "n": len(test[name]), **summary,
                         **dict(zip(["short", "middle", "long"], [counts[name, i] for i in range(3)]))})
    export("duration_test_scenarios.csv", rows)
    ids = np.empty(len(clean_index), dtype="int32")
    for f in pd.read_csv(DATA / "03_Cleaned_Data.csv", usecols=["accident_id"], chunksize=300_000):
        suffix = pd.to_numeric(f.accident_id.str.extract(r"^A-(\d+)$", expand=False), errors="raise")
        assert suffix.notna().all()
        ids[f.index] = suffix.to_numpy(dtype="int32")
    np.save(OUT / "clean_accident_id_suffix.npy", ids)
    for name in ["boundary_rows", "severity_only_rows", "holdout_12_rows", "utc_proxy_test_delta"]:
        f = csv(f"{name}.csv")
        f["raw_row"] = clean_index[f.base_row]
        actual_ids = pd.Series("A-" + pd.Series(ids[f.base_row]).astype("string"))
        if "accident_id" in f:
            assert (f.accident_id.astype("string") == actual_ids).all()
        f["accident_id"] = actual_ids
        if "base_row_historical_witness" in f:
            f["raw_row_historical_witness"] = clean_index[f.base_row_historical_witness]
            f["accident_id_historical_witness"] = "A-" + pd.Series(ids[f.base_row_historical_witness]).astype("string")
        f.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    np.save(OUT / "public_duration_test_raw_rows.npy", a)


def lineage():
    raw, public, early = (load(name) for name in ("raw_replay.json", "public_replay.json", "holdout_join.json"))
    stats, misses = public["counts"], public["independent_conditions"]
    boundary = csv("crossing_summary.csv")
    splits = csv("split_flow.csv")
    stages = []

    def step(stage, source, target, script, func, start, end, fields, cells, rule, why, effect, evidence="实测"):
        stages.append(dict(zip(["阶段", "输入", "输出", "脚本", "函数", "输入行数", "输出行数", "置空字段数",
                                "新增空单元格数", "规则", "原因", "影响", "证据状态"],
                               [stage, source, target, script, func, start, end, fields, cells, rule, why, effect, evidence])))
        stages[-1]["净删除行数"] = start - end if start is not None and end is not None else None
        stages[-1]["净删除比例"] = (start - end) / start if start and end is not None else None

    rn, nt, nn = raw["rows_raw"], raw["rows_after_time"], raw["rows_clean"]
    invalid = raw["invalid"]
    range_counts = [v for k, v in invalid.items() if k.startswith("range_") and v]
    step("01 清理时间文本并解析", "原始 CSV", "内存中标准化记录", "clean_data.py", "clean_chunk 169", rn, nt, 0, 0,
         "删末尾小数秒；按秒解析；仅开始时间失败删行", "统一时间", "保留当地墙钟时间；结束/天气解析失败本批为零")
    step("02 格式与单位标准化", "时间解析后", "SI 单位及 0/1 字段", "clean_data.py", "clean_chunk 191–218",
         nt, nt, 0, 0, "字符串修剪、6 位坐标、单位换算、布尔编码", "统一字段", "坐标舍入定义后续事件键")
    step("03 范围置空", "规范化记录", "范围校验后", "clean_data.py", "clean_chunk 219–235",
         nt, nt, len(range_counts), sum(range_counts), "超列范围置空；坐标非法时双字段置空，本批0", "保留其他字段",
         "会增加气象缺失；同一行可能多个字段异常")
    step("04 全局去重", "范围校验后", "首条记录", "clean_data.py", "clean_chunk 236–254",
         nt, nn, 0, 0, "同当地整秒及六位小数起点坐标保留文件首条", "避免重复计数", "重复组内标签和结束时间可能不同")
    step("05 时长标签", "首条记录", "03_Cleaned_Data.csv", "clean_data.py", "clean_chunk 256–267",
         nn, nn, 1, raw["nulls"]["duration_min"], "负值或>24小时置空；先校验后舍入至0.1分钟；无效分档单列标记",
         "限定任务标签", "报告间隔长尾仍保留在起止字段")
    step("06 公共名义时间划分", "03 规范化行", "03.split", "clean_data.py", "clean_chunk 282–291",
         nn, nn, 0, 0, "当地开始年份 train≤2020/val=2021/test≥2022", "时间外评价名义分段", "未校验标签实际可用时点")
    bc = int(boundary.loc[boundary.cohort.eq("clean"), "n"].sum())
    step("07 公共跨截止标记", "03.split", "任务 split（过滤前）", "weather_processing.py", "cross_boundary_to_train 16",
         nn, nn, 0, 0, f"{bc}挂入 train（部分原本 train）", "按公共处理约定", "污染严格标签截止，详见交叉表")
    n = nn
    for title, key, rule in [
        ("08 气象时刻缺失", "lag_missing", "排除缺失时间差"),
        ("09 事故后天气", "lag_future", "排除 lag<0"),
        ("10 气象超窗口", "lag_stale", "排除 lag>30，保留 0 和 30"),
    ]:
        end = n - misses[key]
        step(title, "上一阶段", "天气窗口队列", "prepare_model.py", "inspect_windows 87 / run_finalize 202",
             n, end, 0, 0, rule, "落实事前信息并限制陈旧观测", "改变被纳入的州、时间、来源")
        n = end
    step("11 天气完整性", "天气窗口队列", "共用标签筛选母集", "prepare_model.py", "filter_weather_missing 130",
         n, stats["shared_weather_complete_enough"], 0, 0, "七项天气最多一项缺失", "限制填补程度", "天气缺失与标签无效有重叠")
    n = stats["shared_weather_complete_enough"]
    step("12 邮编和天气填补", "共用母集", "共用特征", "prepare_model.py / weather_processing.py",
         "normalize_zipcode 76 / WeatherImputer.fit,transform", n, n, 1, stats["zipcode_invalid"],
         "五位邮编；数值按同站、区域、全局填补；类别缺失回退 Unknown", "可用数值与缺失追踪",
         "天气值填补减少缺失；详见填补表；公共同站库含当前批次")
    for task, ckey, fn, condition in [("severity", "C_severity", "08_Severity_Data.csv", "等级1–4"),
                                       ("duration", "D_duration", "08_Duration_Data.csv", "时长0–1440分钟")]:
        step(f"13 {task} 标签分支", "共用特征", fn, "prepare_model.py", "build_task_frames 116", n, stats[ckey], 0, 0,
             condition, "仅校验本任务目标", "删除对方标签和事后字段")
        for role in ("train", "val", "test"):
            count = int(splits.loc[splits.stage.eq(task) & splits.public_split.eq(role), "n"].sum())
            step(f"14 公共 {task} {role} 分区", fn, role, "prepare_model.py", "run_finalize 202", None, count, 0, 0,
                 f"split == {role}", "标记分区", "本步骤为拆分，分区之外的行仍在母表")
    step("15 早期 B_raw 训练标签截止", "2021 前的等级合格记录", "已结束训练池", "severity/model.py", "_load_diagnostic12",
         1906434, 1905607, 0, 0, "开始早于2021且结束早于2021", "避免未结束标签", "结束是可用性代理", "独立重放并匹配模型训练成员")
    step("16 早期 B_raw 近似事件清除", "已结束训练池", "B_raw 训练", "severity/model.py", "_load_diagnostic12",
         1905607, 1905582, 0, 0, "剔除与2021验证同候选组的训练记录", "降低同事件污染", "开发验证母集670,915行", "独立重放并匹配模型训练成员")
    for row in csv("early_severity_role_flow.csv").query("fold == '2021' and role != 'train'").itertuples():
        step(f"16 B_raw 开发期 {row.role}", "2021开发集；角色名义区间", row.role, "severity/model.py", "_load_separated_evaluation 3408",
             row.nominal, row.nominal - row.end_not_ready, 0, 0, "拟合或选型标签结束早于段末；后续评价依开始时间",
             "提高时间隔离", "End_Time是标签可用代理", "独立重放并匹配历史角色成员")
        step(f"16 B_raw 开发期 {row.role} 事件隔离", row.role, row.role, "severity/model.py", "partition 3438",
             row.nominal - row.end_not_ready, row.actual, 0, 0, "校准和选型与后续名义窗口进行事件隔离",
             "降低近似事故交叉", "评价继承按开始时间的角色", "独立重放并匹配历史角色成员")
    step("17 早期等级保留评价", "公共等级测试同成员", "B_raw 测试", "severity/model.py", "load_test 3705",
         early["eligible"], early["scored"], 0, 0, "剔除与历史合格记录相连的候选事件", "隔离历史与测试", "逐行复现预测数组成员")
    for row in csv("logistic_role_flow.csv").itertuples():
        role = row.role
        for tag, start, end, rule in [
            ("来源", row.weather_eligible_all, row.after_source1, "Source1"),
            ("等级", row.after_source1, row.after_grade24, "2 或 4"),
            ("结束时间", row.after_grade24, row.after_end_gate, "结束严格早于本段末"),
            ("候选组", row.after_end_gate, row.actual_role_source1_grade24, "与后续名义窗口隔离"),
        ]:
            step(f"18 逻辑回归 {role} {tag}", f"{row.start_inclusive} 至 {row.end_exclusive} 当地时间（前闭后开）", role,
                 "severity/model.py", "_load_binary 4151 / _load_simplification 5018", start, end, 0, 0, rule,
                 "来源和标签条件化、减少评价污染", "角色成员独立逐行核对")
    model = load("severity_artifact_check.json")
    step("19 逻辑回归后期评价范围", "早期B_raw保留测试", "逻辑回归 2022–2023", "severity/model.py", "_load_source1 / _load_simplification",
         early["scored"], model["held_new"], 0, 0, "仅保留 Source1 且等级2/4", "符合任务定义", "同一个评估母集")
    step("20 排队模拟时钟", "逻辑回归含2021年12月的评分行", "operational replay", "severity/model.py", "_load_operational 4863",
         model["latest_scores_including_december"], model["queue_rows"], 0, 0, "当地时刻不能转为唯一有效UTC则无法排队",
         "模拟到达时钟", "只影响排队模拟分母")
    if model["delivery_replay"]["available"]:
        step("20 课程网站回放目录取样", "逻辑回归历史评分（六段）", "severity_delivery/replay_catalog.json",
             "Analysis/severity_delivery/build_replay_catalog.py", "main", None, model["delivery_replay"]["member_count"],
             0, 0, "每期等距取96个候选，保留前24个合输入契约项", "课程演示目录",
             "子样本与冻结成绩逐条匹配，模型评价分母保持不变")
    for role in load("catboost_artifact_check.json")["sets"]:
        name = role["role"]
        step(f"21 CatBoost {name}", "严格版原始重建队列", f"{name}_metadata.npz（本地缺失）",
             "best_duration_model/provenance/train_boundary_sweep.py", "prepare 38",
             None, role["n"], None, None, "最终实验继承严格 UTC 划分；训练复用 A 方案 50 万",
             "时间隔离、早停和验证选型分工", "各上游净删除及训练池分母暂不可核",
             "独立核对归档计数；成员与原划分生成器缺失")
    frame = pd.DataFrame(stages)
    for col in ["输入行数", "输出行数", "净删除行数", "置空字段数", "新增空单元格数"]:
        frame[col] = frame[col].astype("Int64")
    frame.to_csv(REPORT / "数据血缘及样本流转表.csv", index=False, encoding="utf-8-sig")


def differences():
    pub = load("public_replay.json")["counts"]
    early = load("holdout_join.json")
    m = load("severity_artifact_check.json")
    r = load("raw_replay.json")
    cat = csv("catboost_verified_aggregates.csv").set_index("role")
    stage = csv("split_flow.csv")
    p_test = int(stage.loc[stage.stage.eq("duration") & stage.public_split.eq("test"), "n"].sum())
    rows = [
        ("原始 / 基础清洗", r["rows_raw"], r["rows_clean"], "同当地整秒及六位小数坐标的组保留首条",
         "clean_data.py:169,236；raw_replay.json", "全表重放 SHA-256 和独立精确事件键", "是", "无", "总体下降且改变来源/等级构成"),
        ("公共等级 / 公共时长", pub["C_severity"], pub["D_duration"], "公共合格天气中 >24 小时的有效等级行，其时长目标置空",
         "prepare_model.py:116；severity_only_rows.csv", "按顺序重放、比较稳定键、标记和目标", "是", "无", "时长适用对象额外限于24小时"),
        ("公共等级测试 / B_raw 保留评价", early["eligible"], early["scored"], "近似事件组与2022年前的合格历史相连",
         "severity/model.py:2515,3705；holdout_12_rows.csv", "两边逐行集合与12条历史证人", "是", "无", "减少疑似事件重复，数量小"),
        ("公共时长测试 / 最终CatBoost测试", p_test, int(cat.loc["test","n"]), "净差已证实；净差由不同队列产生，实际进出原因尚未闭合",
         "train_boundary_sweep.py:20,38–72；selected_metrics.json；duration_test_scenarios.csv", "公开集合逐行；模型侧核支持数/矩阵；规则敏感性",
         "仅确认净差与政策有异", "严格分区生成器、与训练同版的原始指纹及 test_metadata.npz", "不可在不同队列上直接比较模型表现"),
        ("早期等级保留 / 最新逻辑回归同测试年月", early["scored"], m["held_new"], "限制Source1且2/4级",
         "severity/model.py:4771–4787,5160–5176；severity_artifact_check.json", "归档预测逐行集合", "是", "无", "适用范围缩小、四级和二分类指标不可互换"),
        ("逻辑回归评分 / operational 排队", m["latest_scores_including_december"], m["queue_rows"], "无效UTC到达时钟",
         "severity/model.py:_load_operational；severity_queue_flow.csv", "按NPZ时期逐行核对", "是", "无", "仅排队模拟分母改变"),
        ("逻辑回归训练 / CatBoost训练", int(csv("logistic_role_flow.csv").iloc[0].actual_role_source1_grade24), int(cat.loc["train","n"]),
         "任务、训练时段、标签和50万抽样方案不同", "logistic_role_flow.csv；direct_CatBoost_fit.json",
         "等级成员重建、时长归档计数", "两侧量确认；时长抽样代表性待证", "训练池、训练抽样脚本和训练索引", "禁止把数量差解释为数据丢失"),
    ]
    export("最终差异解释总表.csv", [dict(zip(["对比", "左侧", "右侧", "左减右", "原因", "证据位置", "验证方法",
                                               "是否完全确认", "缺失证据", "研究影响"], [title, a, b, a-b, *rest]))
                                            for title, a, b, *rest in rows], REPORT)


if __name__ == "__main__":
    effects()
    identifiers_and_duration_variants()
    lineage()
    differences()
    fingerprints()
    print("effect sizes, identity crosswalk, lineage and checksums complete", flush=True)
