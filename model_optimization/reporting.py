from pathlib import Path

import pandas as pd

from .archives import csv
from .common import CHECK, EXPERIMENTS, OUT, ROOT, TABLES, event, read, write
from .delivery import export
from .figures import render


def percent(x):
    return f"{x:.2%}"


def points(x):
    return f"{x * 100:+.2f} 个百分点"


def render_table(rows, keys):
    return "\n".join(["| " + " | ".join(keys) + " |", "| " + " | ".join("---" for _ in keys) + " |",
                      *["| " + " | ".join(str(row[k]).replace("|", "／") for k in keys) + " |" for row in rows]])


def simple_table(keys, values):
    return render_table([dict(zip(keys, row, strict=True)) for row in values], keys)


def markdown(path, name, text):
    (path / f"{name}.md").write_text(text.strip() + "\n", encoding="utf-8")


def main_matrix(ev, archive, checked):
    severity, duration = ev["severity"][-1], ev["duration"][-1]
    sev, dur = severity["model"], duration["model"]
    old_sev = next(row for row in archive if row["period"] == "2023Q1" and row["method"] == "archive_logistic")
    old_dur = read(ROOT / "best_duration_model" / "evaluation" / "selected_metrics.json")["test"]["selected"]
    four = ev["confirmation_four"]["periods"]["2023Q1"]["model"]
    queue15 = {r["comparison"]: r["grade4_delta_n"] for r in ev["queue"]
               if r["service_minutes"] == 15 and r["period"] == "2023Q1"}
    perf = ev["performance"]
    keys = ["模型或任务", "原始表现", "最终表现", "验收要求", "指标验收", "实际价值", "交付等级", "交付建议"]
    def state(name):
        return "通过" if perf[name] else "未通过"
    def old_metrics(m):
        return " / ".join(percent(m[k][-1]) for k in ("precision", "recall", "f1"))
    classes = [
        ("四等级直接分类", "旧天气筛选四级召回 12.01%（2023）",
         old_metrics(four), "连续两季四级P≥30%、R≥60%、F1≥40%及基线增量",
         state("四等级直接分类"), "观察跨来源标签变化", "C", "图表与档案回放"),
        ("Source1二级与四级分类", old_metrics(old_sev), old_metrics(sev),
         "连续两季四级P≥30%、R≥60%、F1≥40%及基线增量",
         state("Source1二级与四级分类"), "四级条件风险分层", "C", "关闭自由分级预测"),
        ("高影响事故排序", f"前10%覆盖 {percent(old_sev['top10']['coverage'])}",
         f"前10%覆盖 {percent(sev['top10']['coverage'])}，Lift {sev['top10']['lift']:.2f}",
         "覆盖≥45%、Lift≥4、超历史比例且队列两季获益", state("高影响事故排序"),
         "固定核实预算下展示优先级", "B" if perf["高影响事故排序"] and checked else "C",
         "只对已校验的历史队列开放排序研究"),
        ("事故核实队列模拟", "旧同随访样本2023Q1较 FIFO 多91条及历史比例多86条",
         f"2023Q1较FIFO多{queue15['FIFO']}条，较历史多{queue15['history']}条", "连续两季15分钟服务场景优于FIFO及历史比例",
         state("事故核实队列模拟"), "对比时限内核实及延迟代价",
         "B" if perf["事故核实队列模拟"] and perf["高影响事故排序"] and checked else "C",
         "历史模拟页面限定假设"),
        ("时长直接三分类", f"Macro-F1 {old_dur['macro_F1']:.4f}；准确率 {percent(old_dur['accuracy'])}",
         f"Macro-F1 {dur['macro_f1']:.4f}；准确率 {percent(dur['accuracy'])}",
         "两季F1/准确率≥.50；长时P/R≥.45/.55；每类R≥.40；长→短≤.25；增量≥.03",
         state("时长直接三分类"), "描述性三档模型对照", "C" if dur["macro_f1"] > duration["majority"]["macro_f1"] else "D",
         "仅展示研究回放，默认显示历史时长分布"),
        ("长时事故二分类", "有边界扫掠归档",
         old_metrics(duration["long_ordinal"]), "P/R≥.45/.55，AP及前20%覆盖超两强基线",
         state("长时事故二分类"), "评估高风险长间隔", "B" if perf["长时事故二分类"] and checked else "C",
         "研究回放中的辅助分析"),
        ("持续时间中位数", "保留历史分布",
         f"MAE {duration['continuous']['mae']:.1f} 分钟", "同队列较分区历史中位数MAE降≥5%，中位绝对误差不升",
         state("持续时间中位数"), "记录间隔点估计对照", "B" if perf["持续时间中位数"] and checked else "C",
         "历史分布与误差对照"),
        ("持续时间预测区间", "无同口径归档",
         f"覆盖 {percent(duration['continuous']['interval_coverage'])}，均宽 {duration['continuous']['interval_width']:.1f} 分钟",
         "覆盖≥75%，宽度不高于历史分位数", state("持续时间预测区间"),
         "展示条件间隔分布的宽度", "B" if perf["持续时间预测区间"] and checked else "C", "保留历史区间研究"),
        ("自由输入情景预测", "旧等级接口限制手动输入", "研究目录 ID 与固定特征",
         "线上可得字段、输入身份、时间外确认和性能均通过", "未通过", "历史统计可替代", "D",
         "自由输入仅查询历史统计"),
        ("历史样本回放", "已有等级目录及接口", "5 个研究回放模型包" if checked else "回放包待核验",
         "保存重载、批次一致、目录约束、事后字段隔离、离线一致", "通过" if checked else "待核验",
         "课程教学与可重复展示", "C" if checked else "BLOCKED", "按受信任的本地历史目录回放"),
        ("现有网站工程接入", "现有等级本机服务，时长包依赖历史快照", "本地回放契约和测试",
         "实际网站联调、实时字段可用及外部确认", "待证据", "离线接口可供后续联调", "BLOCKED",
         "保持现有入口，部署验收待确认"),
        ("原77特征CatBoost逐条对照", "834,416条测试归档，有模型权重与聚合指标", "原测试ID和历史库缺失",
         "可重建归档样本和特征并逐条复评", "待证据", "保留历史聚合对比", "BLOCKED",
         "补档后运行旧审计差集脚本")
    ]
    return [dict(zip(keys, row, strict=True)) for row in classes]


def report(protocol):
    evidence = read(OUT / "diagnostics" / "evaluation.json")
    audit = read(OUT / "diagnostics" / "data_audit.json")
    archive = read(OUT / "inventory" / "severity_archive_recomputed.json")
    states = {task: read(CHECK / f"{task}_search.json") for task in ("severity", "duration")}
    budget = read(OUT / "training_budget.json")
    verify_path = OUT / "diagnostics" / "engineering_verification.json"
    checked = verify_path.exists() and all(x["status"] == "pass" for x in read(verify_path)["research_replay_packages"])
    path = OUT / "reports"
    path.mkdir(exist_ok=True)
    matrix = main_matrix(evidence, archive, checked)
    csv(OUT / "model_acceptance_matrix.csv", matrix)
    sev, dur = evidence["severity"], evidence["duration"]
    overlap = read(TABLES / "severity_archive_common_members.json")
    s, d = sev[-1]["model"], dur[-1]["model"]
    inspections = (
        ("公共数据审计", "同原表和清洗表指纹，核验两公共建模表行数、去重组和跨年；归档输出可复用", "时长旧测试差集未闭合"),
        ("时长目标审计", "记录起止间隔可计算，原始标签的整点堆积和来源差异可复用", "实地清除和恢复语义缺证"),
        ("等级四分类与特征对照", "时间地点、天气、设施的同队列A/B/C/D及地理消融；四级与一级薄弱", "开发窗与新回测样本协议不同"),
        ("时间分离评价与保留测试", "角色分离、概率修正、分块区间；持久化测试行和预测数组；2022 B_raw 准确率78.95%，四级召回8.22%", "同窗多数类准确率90.41%"),
        ("Source1跟进与简化", "复算冻结逻辑回归与原树的预测；新逻辑回归比旧树在2023Q1少900个二级误报并多15个四级命中", "仅天气合格且最终记录2/4级"),
        ("队列回放与同候选审查", "复用早期绝对收益和相同候选集命中率、延迟、按县区不确定性；新回测复跑", "真实到达时间、全量告警和处置能力缺失"),
        ("等级交付", "冻结回放目录、字段契约、批处理和历史聚合卡片可复用", "自由输入未开放，网站线上联调缺证"),
        ("原77特征时长CatBoost", "707棵树权重可加载，复核模型包清单、训练500,000、测试834,416及混淆矩阵", "原时长SQLite、训练索引、严格分区生成器和逐条归档分数不可见"),
        ("时空和气象关联", "可复用分州来源地图、覆盖、效应量、分层气象说明", "仅显示收录事故关联，不能推断车流暴露或气象因果")
    )
    markdown(path, "01_现有模型与实验清单", "# 现有模型与实验清单\n\n" +
             simple_table(["研究", "已核研究及可复用结果", "边界或待证"], inspections) +
             "\n\n完整文件索引及数量见 [归档文件](../inventory/archive_files.csv) 和 [目录清单](../inventory/inventory.csv)。"
             "预测输入、冻结阈值、既有NPZ形状和归档逐季复算见 [模型核验](../inventory/archive_model_checks.json)。")
    duplicate = audit["duplicate"]
    current = audit["independent"]["counts"]
    quality = simple_table(["项目", "核验结果"], [
        ("原始 → 清洗", f"{audit['raw_rows_via_same_fingerprint_replay']:,} → {audit['clean_rows']:,}，同 SHA-256 的原始重放"),
        ("公共等级、时长及公共时长测试", f"{sum(audit['public']['severity'].values()):,}、{sum(audit['public']['duration'].values()):,}、{audit['public']['duration']['test']:,}"),
        ("原77特征归档测试与公共净差", f"834,416 − 833,908 = {audit['catboost_test_net_delta']} 条"),
        ("同点同秒疑似事件组", f"{duplicate['groups']:,} 组，删除 {duplicate['removed_exact']:,} 条"),
        ("疑似组内标签冲突", f"等级 {duplicate['mixed_severity_groups']:,} 组（{percent(duplicate['mixed_severity_groups']/duplicate['groups'])}），结束时间 {duplicate['mixed_end_groups']:,} 组（{percent(duplicate['mixed_end_groups']/duplicate['groups'])}）"),
        ("跨公共分割线", f"基础表 {current['all_clean_crossing_legacy_boundaries']:,} 条，天气候选 {current['legacy_public_weather_candidates_crossing']:,} 条。旧流程先回拨跨截止记录，新训练要求结束严格早于截止"),
        ("未来天气", f"{current['weather_future']:,}；新队列保留事故并将相关天气置未知"),
        ("天气窗口筛选", f"事前或同时0–30分钟 {current['weather_eligible']:,}，七项最多缺一 {current['weather_eligible_max1_missing']:,}"),
        ("UTC计时", f"开始时区或DST歧义 {current['utc_invalid_start']:,} 条；必要历史结束代理无效 {current['end_proxy_invalid']:,} 条"),
        ("UTC时长目标", f"有效0–1440分钟 {current['interval_valid']:,} 条；超过1440分钟 {current['interval_over_1440']:,} 条")
    ])
    markdown(path, "02_数据与标签质量诊断", "# 数据与标签质量诊断\n\n" + quality +
             "\n\n公共两表由同一基础文件派生。原等级分类归档保存了可重建成员的基础行号，时长归档只有成员计数和聚合评价。"
             "旧CatBoost短、中、长时在500,000条训练样本分别为318,365、86,421、95,214；测试中分别为223,479、353,040、257,897。"
             "重新建立的月份冻结历史库使用最近12个月、起止时间全早于快照，并加15分钟边界隔离。"
             "旧库时长率冻结到2021年前，事件计数在预测前实时滚动；当前快照口径和网格均不同。"
             "\n\n新评价使用UTC季度，小时、星期、月份来自当地时间。一个结束时点只是标签可用性的代理，仍然无法确认原始修订日期、首次快照和供应商口径。"
             "道路类别由街名规则派生，设施未知保留未知。历史部分详见 [新队列审计](../diagnostics/data_audit.json) 和 [群组构成](../tables/cohort_quality_by_group.csv)。")
    near = pd.read_csv(OUT / "diagnostics" / "similar_input_conflicts.csv")
    near = near[(near["fold"] == "2021Q4") & (near["min_support"] == 5)]
    learned = pd.read_csv(TABLES / "all_candidate_metrics.csv")
    learned = learned[(learned["method"] == "model") & (learned["period"] == "2021Q3")]
    learn_examples = []
    for task, metric in (("severity", "top10_coverage"), ("duration", "macro_f1")):
        curve = learned[(learned["task"] == task) & (learned["candidate"].str.startswith("size_") | learned["candidate"].eq("tree"))]
        for row in curve.sort_values("train_n").to_dict("records"):
            learn_examples.append((task, f"{row['train_n']:,}", f"{row[metric]:.4f}"))
    heap = pd.read_csv(TABLES / "duration_label_drift.csv")
    heaped = heap[["n_at_60", "n_at_120", "n_at_360"]].sum().tolist()
    markdown(path, "03_模型性能瓶颈分析", "# 模型性能瓶颈分析\n\n" +
             simple_table(["优先级与问题", "证据及涉及范围", "可改善性与验证"], [
                 ("高 · 标签及数据源/时期漂移", "基础表疑似重复的等级/终点冲突；归档四级版本与真实首报无对应；各来源时长分布和整点堆积不同",
                  "当前可分来源和季度、用较近期训练。真实口径需首报及更新时间链，新增收集成本高"),
                 ("高 · 初期信息不足", "模型只见时间位置、道路、设施、合格天气及过去历史；错误段有相似输入却不同标签",
                  "历史增量可验证，车道、车辆数、处置状态和交通流需要外部可用字段"),
                 ("高 · 范围和平台输入", "Source1未知供应商且队列以最终2/4级定义，时长需事后知道0–24小时",
                  "课程只开回放；真实事件全量队列验证成本较高"),
                 ("中 · 配置和不平衡", "等级四级小类，时长阈值临界及非平稳；见加权、PR、类别指标和区间",
                  "调阈值和校准成本低。要求固定预算、精确率及漏报同时改善"),
                 ("中 · 历史和地理代理", "5/20公里与道路班次能捕捉空间差异，稀疏城区或未见支持证据薄",
                  "检查历史支持、跨期区间和消融。需考虑数据来源作为地理的混杂因素"),
             ]) + "\n\n2021Q4 相似输入分组（最少5条）\n\n" +
             simple_table(["任务", "粒度", "覆盖条数", "组数", "经验非多数标签比例", "条件标签熵/比特"],
                          [(r.task, r.scale, int(r.covered_rows), int(r.groups),
                            percent(r.empirical_minority_fraction), f"{r.weighted_entropy_bits:.3f}")
                           for r in near.itertuples()]) +
             "\n\n粗网格、小时分档和天气类别聚合会把不同道路及事故事实聚在一起。精确特征重复的覆盖更低。"
             "这些数值随最小支持和采样变动，属于观察到的冲突和经验熵，不构成理论误差界。"
             f"在新口径的有效时长标签中，按0.1分钟计，恰落在60、120、360分钟的记录分别为{heaped[0]:,}、{heaped[1]:,}、{heaped[2]:,}条。"
             "记录系统的估算或回填是候选机制，当前字段无法逐条校验。"
             "\n\n" + simple_table(["任务", "2021Q3固定评价窗训练规模", "等级前10%覆盖或时长Macro-F1"], learn_examples) +
             "\n\n在训练样本上限内，两条学习曲线均无持续单调上升。"
             "误报、漏报、时长边界、来源和稀疏地区的逐项证据在 [表格目录](../tables)。"
             "[相似输入冲突实例](../diagnostics/similar_input_conflict_cases.csv)")
    def class_values(rows):
        return [(r["period"], r["model"]["n"], *(percent(r["model"][k][-1]) for k in ("precision", "recall", "f1")),
                 f"{r['model']['ap']:.4f}", percent(r["model"]["top10"]["coverage"]), f"{r['model']['top10']['lift']:.2f}",
                 percent(r["historical"]["top10"]["coverage"])) for r in rows]
    markdown(path, "04_等级模型自动优化报告", "# 等级模型自动优化报告\n\n" +
             f"开发窗为2021Q2–Q4。选中 `{states['severity']['winner_config']['name']}`，确认模型以2022-08-01 UTC 截止重新拟合，"
             "8月作独立概率校准，9月按至少60%召回约束选择精确率最高的阈值。"
             "\n\n" + simple_table(["季度", "样本", "四级P", "四级R", "四级F1", "AP", "前10%覆盖", "Lift", "历史覆盖"], class_values(sev)) +
             "\n\n与旧冻结逻辑回归的共同成员对比\n\n" +
             simple_table(["季度", "共同样本", "P差", "R差", "F1差", "前10%覆盖差与配对区间"],
                          [(r["period"], r["n"], *(points(r["new"][k][-1] - r["archived"][k][-1]) for k in ("precision", "recall", "f1")),
                            f"{points(r['interval_top10']['point'])} [{points(r['interval_top10']['low'])}, {points(r['interval_top10']['high'])}]")
                           for r in overlap]) +
             "\n\n四等级模型采用独立队列，只有历史归档允许确定进入二级/四级队列，因此两项指标不互换。"
             "温度、缺失、地理与路网属于关联特征。固定阈值、队列整体排序、按比例选样各有不同分母和含义。"
             "Platt 概率修正前后的损失及各窗随机与历史基线见 [完整评价](../diagnostics/evaluation.json)。")
    markdown(path, "05_时长模型自动优化报告", "# 时长模型自动优化报告\n\n" +
             f"锁定 `{states['duration']['winner_config']['name']}`。同队列强基线是重训的便携字段直接 LightGBM。"
             "短时包含60.0分钟，中时包含120.0分钟。累积分类器的单调违反用成对均值投影。"
             "分位数回归分别拟合10%、50%和90%分位数，并在交叉时对三个输出排序。"
             "\n\n" + simple_table(["季度", "样本", "Macro-F1", "准确率", "长时P/R/F1", "各类召回", "真实长→短", "较强基线F1差"],
                 [(r["period"], r["model"]["n"], f"{r['model']['macro_f1']:.4f}", percent(r["model"]["accuracy"]),
                   " / ".join(percent(r["model"][k][-1]) for k in ("precision", "recall", "f1")),
                   " / ".join(map(percent, r["model"]["recall"])), percent(r["model"]["extreme"]),
                   f"{r['vs_baseline_ci']['point']:+.4f} [{r['vs_baseline_ci']['low']:+.4f}, {r['vs_baseline_ci']['high']:+.4f}]")
                  for r in dur]) +
             "\n\n" + simple_table(["季度", "有序长时AP", "长时前20%覆盖", "有序三分类F1", "中位数MAE/历史MAE（分钟）", "分位区间覆盖/均宽"],
                 [(r["period"], f"{r['long_ordinal']['ap']:.4f}", percent(r["long_ordinal"]["top20"]["coverage"]),
                   f"{r['continuous']['ordinal']['macro_f1']:.4f}",
                   f"{r['continuous']['mae']:.1f}/{r['continuous']['local_median_mae']:.1f}",
                   f"{percent(r['continuous']['interval_coverage'])}/{r['continuous']['interval_width']:.1f} 分钟")
                  for r in dur]) +
             "\n\n旧77特征归档的混合期 Macro-F1 为0.4136，准确率约41.45%。样本成员、分期和训练特征均有差异，旧分数用于背景。"
             "真实超过24小时的记录在该任务范围之外，因此该模型的时长分类和分位区间均有选择边界。"
             "\n\n" + simple_table(["季度", "事前12个月局地中位数MAE", "同方法冻结于2021年初的MAE", "长时AP历史时空基线"],
                 [(r["period"], f"{r['continuous']['local_median_mae']:.1f}",
                   f"{r['continuous']['stale_local_median_mae']:.1f}", f"{r['historical']['ap']:.4f}") for r in dur]) +
             "\n\n上述冻结试验使用重建后的历史规则，只替换快照日期。[边界与极端错误](../tables/duration_boundary_and_extreme_errors.csv)")
    q_table = []
    for x in evidence["queue"]:
        if x["service_minutes"] == 15:
            q_table.append((x["period"], x["comparison"], f"{x['grade4_delta_n']:+,}", points(x["grade4_delta_share"]),
                            f"[{points(x['ci_low'])}, {points(x['ci_high'])}]", x["grade4_delayed"], x["grade2_delayed"]))
    markdown(path, "06_模型价值与实际应用评价", "# 模型价值与实际应用评价\n\n" +
             "排序已经在固定预算下同随机、按时间从早到晚、历史时空比例和新逻辑回归比较。"
             "整季度排序是离线资源情景，含队列逐到达服务的核实模拟另算。模拟使用每县一名连续在线核实员、"
             "UTC 记录开始时代理到达、无抢占，9月启动作为暖机，跨季度积压保留，末批记录允许继续完成。"
             "\n\n" + simple_table(["季度", "15分钟服务对照", "四级及时净增", "及时率净增", "按县重采样95%区间", "四级延后数", "二级延后数"], q_table) +
             "\n\n点估计依赖人员安排、完整接报构成和真实时钟；历史队列包括事后确定的 Source1 二/四级记录。"
             "跨县同时发生的冲击和既往多次查看带来的选择偏差未进入区间。"
             "15分钟服务下相对随机优先级的四级及时率区间在两季都跨零。"
             "长时分类可描述风险分层，历史区域中位数有时优于训练回归。未验证能降低实际交通延误。"
             "\n\n[全部服务时长](../tables/queue_replay.csv) · [县区重采样及延误](../tables/queue_paired_changes.csv) · [分州公平性比较](../tables/queue_region.csv)")
    runs = []
    for task, st in states.items():
        for r in st["rounds"]:
            done = [name for name, a in r["candidates"].items() if a["status"] == "complete"]
            selected = [name for name, a in r["candidates"].items() if a.get("retained")]
            failures = [name for name, a in r["candidates"].items() if a["status"] == "failed"]
            runs.append((task, r["round"], r["hypothesis"], "、".join(done), "、".join(selected) or "无",
                         "、".join(failures) or "无"))
    markdown(path, "07_全部实验与停止训练原因", "# 全部实验与停止训练原因\n\n" +
             simple_table(["任务", "轮次", "假设", "完成配置", "更新最佳", "失败配置"], runs) +
             f"\n\n累计启动 {budget['started_count']} 次拟合，实际成功 {budget['successful_count']} 次，"
             f"拟合壁钟 {budget['actual_fit_wall_seconds']/60:.1f} 分钟。按主任务等级 {budget['task_started']['severity']} 次，"
             f"时长 {budget['task_started']['duration']} 次。"
             f"等级停止状态 `{states['severity']['stop']}`、连续无改进计数 {states['severity']['no_improvement']}；"
             f"时长停止状态 `{states['duration']['stop']}`、连续无改进计数 {states['duration']['no_improvement']}。"
             "\n\n每个任务上限8轮和60次拟合，总上限120次和12小时；已失败启动仍计入计数。"
             "样本规模轮固定在2021Q3，以同一240,000条池的10/25/50/75/100%嵌套抽样诊断，正式评价窗口保留全部合格成员。"
             "选择用开发窗配对周块差异及阈值、误差护栏；已锁定候选和最终确认记录在检查点。"
             "时长路线触发停止后，计划中的第5轮开发消融未执行。预注册分位数任务只执行固定的确认窗评价，相关拟合已计入预算。"
             "\n\n[逐实验登记](../experiment_registry.csv) · [预算](../training_budget.json) · [停止与拟合日志](../decision_log.jsonl)")
    markdown(path, "08_最终模型验收报告", "# 最终模型验收报告\n\n" + render_table(matrix, list(matrix[0])) +
             "\n\n表内一组等级三项指标依次为四级精确率、召回率、F1，时长长时二分类使用相同顺序。"
             "模型阈值及辅助任务门槛在新增训练前冻结。"
             "确认季历史上已查看，2022Q4与2023Q1是本轮锁定后读取的回测结果。"
             "正式部署需首次快照、有代表性的实际平台流量和全新的外部时期。"
             "\n\n[冻结验收门槛](../config/acceptance_criteria.json) · [逐季门槛核验](../diagnostics/criterion_by_quarter.json)")
    markdown(path, "09_平台模型接入建议", """# 平台模型接入建议

地图和统计页可使用经核对的历史日期、地区、天气与来源聚合。显示样本数、数据起止、筛选维度、分母和低覆盖提示。自由输入页面查询可比的历史分布。

课程回放接收本地受信任目录的整数ID，响应提供研究版本、得分、历史规则结果。真实事后等级和时长在研究展示的独立验证数据层读取。排序和队列回放保留服务时间、队列人群、排序规则，显示提前和延迟的结果。

现有 [等级回放服务与请求说明](../../severity_delivery/平台接入说明.md) 可做兼容层。新模块提供命令和同契约的 `Replay.predict_many` 函数，五个模型各有固定输入和推理权重。网站所需商业数据供应商映射、实时气象、已知设施、全来源真实接报及现场进展仍待验证。原版时长包的原始输入推理还缺同版历史库。

本机研究验收结果见 [工程核验](../diagnostics/engineering_verification.json)。网站上线与访问权限由项目既有宿主管理。
""")
    markdown(path, "10_可直接用于课程报告的研究结论", "# 可直接用于课程报告的研究结论\n\n" +
             f"本研究从7,186,782条清洗记录中构建UTC顺序回测，训练标签以记录结束早于截止为代理，天气仅使用开始前30分钟内观测。"
             "对两个预测任务使用单独的目标与评价队列。"
             f"2023Q1的Source1二/四级条件模型取得四级精确率{percent(s['precision'][-1])}、"
             f"召回率{percent(s['recall'][-1])}、F1 {percent(s['f1'][-1])}。核实预算10%时覆盖"
             f"{percent(s['top10']['coverage'])}的四级报告，历史时空比例基线覆盖{percent(sev[-1]['historical']['top10']['coverage'])}。"
             f"时长分类在该季 Macro-F1 {d['macro_f1']:.4f}，准确率{percent(d['accuracy'])}，"
             f"有{percent(d['extreme'])}的真实长时记录被分为短时。"
             "区间与中位数回归提供事后记录间隔的辅助证据。"
             "\n\n来源构成、标签冲突与天气可用性变化解释了部分跨期退化。研究结果支持历史分布、特定历史队列排序与模型对照，"
             "当前归档缺失事故真实首报、更新时间、车道占用、处置状态与现场交通恢复时点，限制了自由输入和业务验收。"
             "外部确认需要没有参与研究选择的新时期记录，并覆盖完整接报流。")
    markdown(path, "11_AI协作与人工复核记录", """# AI协作与人工复核记录

AI依据项目授权读取本地归档、检查Git、核对数据文件指纹、实现独立回测、执行拟合、评价和回放测试，并生成中文图表。新增内容写入 model_optimization 和 Analysis/model_optimization。项目归档、公共数据和原服务入口作为只读研究输入。未提交或推送Git。未上传数据。

本轮执行中冻结了验收标准、UTC时期、次级任务门槛及样本上限。逻辑回归校准、随机基线、近似事件规则和历史平滑由本轮研究设计确定。年份窗口历史上已被反复查看，后续结论依赖新时期和业务首报数据。

最终评价首次写入时遇到布尔类型序列化错误，已修复并复跑后处理。训练检查点和拟合预算未发生变化。

人工复核状态为待完成。复核重点包括标签供应商口径、是否能辨认首报可用字段、真实核实员和队列停留时间、区间与现场观测的语义差距，以及最终是否批准接入网站。实际启动与失败信息可在预算和日志中反查。
""")
    markdown(OUT, "missing_evidence", """# 缺失证据与限制

- 原77特征 CatBoost 的归档测试元数据、训练与早停/选择成员、严格分区生成器、原训练版本散列及同版 history.sqlite。现有新历史快照是独立版本，不能用来宣称恢复旧测试。
- 原数据没有可信首报接收时间、更新链、匿名供应商映射或原始标签算法版本，结束时点只作可用性代理。
- 未经研究选择的新时期，能够逐一对应到真实车道开放及交通流恢复的标签，全量实际警情及核实能力。
- 研究选择、多模型比较和单种子设计对配对区间的影响未全部建模。空间样本体现的是平台覆盖。
- 网站实际宿主联调、平台输入契约实测及外部生产验收。当前结果只核验本机历史回放。
""")
    markdown(OUT, "reproduction", """# 重现与恢复

在项目根目录通过同一 Python 环境运行。协议与验收门槛在 config 下，运行会核验文件冻结散列。模型权重和出价规则见各模型包。不同输入版本需要新实验输出。

```powershell
python -X utf8 -m model_optimization audit
python -X utf8 -m model_optimization diagnose
python -X utf8 -m model_optimization run --task all
python -X utf8 -m model_optimization resume
python -X utf8 -m model_optimization evaluate
python -X utf8 -m model_optimization report
python -X utf8 -m model_optimization test
python -X utf8 -m model_optimization report
```

也可分别运行 `run --task severity` 或 `run --task duration`。断点保存在 checkpoints，各角色、分块历史和输入矩阵可重用。已提交的单独拟合和完整实验会被识别，预算保留已启动的失败或中断拟合。实际测试以已运行入口的日志为准。

依赖版本见 logs/machine.json、实验计划及每个模型包的 requirements.txt。软件使用本机CPU与4线程训练，存在可用GPU但训练流程使用可复现的CPU参数。CatBoost 模型使用本项目已有 Windows wheel 解包依赖，若环境已装对应版本也可直接导入。时间、固定随机种子、矩阵及训练成员的散列见 experiment_registry.csv 和各实验 plan.json。
""")
    render(evidence, states, matrix)
    export(protocol)
    event("report_complete", reports=11, engineering_verified=checked)
