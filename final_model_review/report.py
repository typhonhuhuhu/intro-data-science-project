import json
import subprocess

import pandas as pd

from .common import CONFIG, OUT, PACK, PREV, ROOT, TABLES, load, sha, write


def frame(name):
    return pd.read_csv(TABLES/(name+".csv"))


def md(path,text):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(text.strip()+"\n",encoding="utf-8")


def pct(x):
    return f"{x:.2%}"


def num(x):
    return f"{x:,.0f}"


def pp(x):
    return f"{100*x:+.2f} 个百分点"


def markdown_table(header, values):
    return "\n".join(["| "+" | ".join(header)+" |","| "+" | ".join("---" for _ in header)+" |",
                      *["| "+" | ".join(str(x).replace("|","／") for x in line)+" |" for line in values]])


def record_file_lists():
    trees=(ROOT/"final_model_review",OUT,PACK)
    excluded={"checkpoints","__pycache__"}
    files=[p for tree in trees for p in tree.rglob("*") if p.is_file() and not excluded.intersection(p.relative_to(tree).parts)]
    files=sorted(p for p in files if p.name not in ("submission_files.csv","separate_and_input_files.csv","release_summary.json")
                 and p.suffix!=".log")
    tracked=set(subprocess.run(["git","-c","core.quotePath=false","ls-files"],cwd=ROOT,text=True,encoding="utf-8",
                               capture_output=True,check=True).stdout.splitlines())
    paths=[p.relative_to(ROOT).as_posix() for p in files]
    ignored=set(subprocess.run(["git","-c","core.quotePath=false","check-ignore","--stdin"],cwd=ROOT,
                               input="\n".join(paths)+"\n",text=True,encoding="utf-8",capture_output=True).stdout.splitlines())
    rows=[]
    for path,p in zip(paths,files,strict=True):
        status="tracked" if path in tracked else "ignored" if path in ignored else "untracked"
        usage="standalone website handoff" if path.startswith("Final_Delivery/") else "research audit"
        rows.append({"path":path,"bytes":p.stat().st_size,"sha256":sha(p),"git_status":status,"usage":usage,
                     "disposition":"local audit or separate transfer" if status=="ignored" else "proposed formal submission"})
    pd.DataFrame(rows).to_csv(OUT/"submission_files.csv",encoding="utf-8-sig",index=False)
    extras=[
        ("US_Accidents_March23.csv","ignored","only original raw replay; no website dependency"),
        ("Data_Preparation/03_Cleaned_Data.csv","ignored","reparse past clock and regenerate historical statistics"),
        ("Analysis/model_optimization/datasets/cohort.npy","ignored","refit/analysis on original local experiment sources"),
        ("Analysis/model_optimization/datasets/utc_order.npy","ignored","rebuild historic cohorts"),
        ("Analysis/model_optimization/datasets/roles/","ignored contents","verify fit metadata and full prediction roles"),
        ("Analysis/model_optimization/datasets/history_v1/","ignored arrays","frozen history sample reference"),
        ("Analysis/model_optimization/experiments/*/predictions.npz","ignored","all 80 experiment outputs needed for complete original audit"),
        ("Analysis/model_optimization/experiments/*/*.joblib","ignored","frozen original experiment components; final copies ship in Final_Delivery"),
        ("Analysis/severity_source1/evaluation_rows.csv.gz","ignored","archive membership and local-to-UTC flow"),
        ("Analysis/severity_simplification/predictions.npz","ignored","old comparator for matched ranking and queues"),
        ("Analysis/final_model_review/checkpoints/long_baseline/scores.npz","ignored","restore saved same-sample baseline without refitting"),
        ("best_duration_model/data/history.sqlite","not present","required only for legacy 77-feature native reconstruction"),
        ("original CatBoost test_metadata.npz and matching partition generator","not present","needed to close original 508-row net difference")]
    pd.DataFrame(extras,columns=["path","status","purpose"]).to_csv(OUT/"separate_and_input_files.csv",encoding="utf-8-sig",index=False)
    return len(rows),sum(r["bytes"] for r in rows if r["path"].startswith("Final_Delivery/"))


def report():
    audit=load(OUT/"tests/legacy_audit.json")
    verify=load(OUT/"verification_results.json")
    q1=audit["q1"]
    old_compare=frame("quarter_corrected_metrics")
    rank=frame("ranking_budget")
    rank10=rank[(rank.policy=="model")&(rank.fraction==.10)]
    c=rank10[rank10.scope=="common"].reset_index(drop=True)
    full=rank10[rank10.scope=="full"].reset_index(drop=True)
    bounds=frame("ranking_intervals")
    same=frame("ranking_same_hits")
    contrib=frame("ranking_state_contributions")
    byq=[]
    for _,r in full.iterrows():
        d=contrib[(contrib.scope=="full")&(contrib.period==r.period)]
        positive=d.extra_hits.clip(lower=0).sort_values(ascending=False)
        mass=float(positive.iloc[:5].sum()/positive.sum())
        k=same[(same.scope=="full")&(same.reference==r.best_history)&(same.period==r.period)].iloc[0]
        ci=bounds[(bounds.scope=="full")&(bounds.period==r.period)&(bounds.fraction==.10)&(bounds.reference==r.best_history)].iloc[0]
        byq.append((r.period,num(r.records),num(r.reviewed),num(r.hits),pct(r.precision),pct(r.coverage),f"{r.lift:.2f}",
                    num(r.extra_vs_random),num(r.extra_vs_best_history),f"[{pct(ci.low)}, {pct(ci.high)}]",
                    num(k.model_k_for_same_hits),num(k.reviews_saved),int((d.extra_hits>0).sum()),int((d.extra_hits<0).sum()),pct(mass)))
    q=frame("queue_paired_deltas")
    qs=frame("queue_outcomes")
    mc=frame("queue_mc_distributions")
    ch=frame("queue_same_candidates")
    qci=frame("queue_same_candidates_intervals")
    long=frame("long_baselines")
    gates=frame("long_acceptance_gates")
    weekly=frame("long_week_bootstrap")
    prev=load(PREV/"diagnostics/criterion_by_quarter.json")
    gate_sha=sha(CONFIG/"acceptance_criteria.json")
    assert gate_sha==audit["criteria_sha256"]
    assert verify["tests_passed"]
    assert prev["performance_pass"]["高影响事故排序"]
    assert not gates[["precision_pass","recall_pass","ap_gain_pass","top20_gain_pass"]].all(axis=None)
    main=q[(q.scope=="full")&(q.grade==4)].reset_index(drop=True)
    def delta(period,name):
        return main[(main.period==period)&(main.reference==name)].iloc[0]
    def model_l(period,method):
        return long[(long.period==period)&(long.method==method)].iloc[0]
    q2=full.iloc[0]
    q3=full.iloc[1]
    dl=model_l("2023Q1","ordinal_long")
    da=model_l("2023Q1","all_long")
    fifs=delta("2023Q1","FIFO")
    hist=delta("2023Q1","history")
    basis=[
        ("四等级直接分类","旧四等级归档","2023Q1 四级召回 0.02%（新回测）","多数组与近期标签比例","四级召回远低于门槛","未通过","C","只展示旧研究和混淆矩阵","归档，不打包"),
        ("Source1 二级与四级分类","5／20 km 事前历史 LightGBM","2023Q1 P 15.01%／R 52.97%／F1 23.39%","共同口径旧逻辑回归","精确率增、召回降，未达到组合门槛","未通过","C","历史案例评分","目录 ID，最终等级在独立标签表"),
        ("固定预算高影响排序","同一 LightGBM","10%覆盖 54.70%／57.96%","逐预算最强历史比例、共同队列旧逻辑回归","全量两季 +991／+423；共同 +420／+195 对旧模型","通过","B","按支持州和历史周期交互核实预算","仅归档批量分配"),
        ("连续核实队列","默认 FIFO；8 个预计算策略","15分钟单人，模型 vs 固定随机 +1.27／+16.32 条","固定随机优先级与 LIFO","固定随机区间跨零，LIFO 两季及时数更高","增量未证实","C","历史机制模拟与等待代价","39 个可行参数组合，真实接报效率待验证"),
        ("时长直接三分类","便携字段直接 LightGBM","Macro-F1 0.3997／0.4198","同样本轻量树","同一强基线，增量 0","未通过","C","历史短中长分档与混淆矩阵","记录间隔，0–1440 分钟视窗"),
        ("长时二分类","有序 LightGBM 的 >120 分钟概率","2023Q1 P 50.83%／R 83.26%／F1 63.12%","直接三分类长时列、冻结历史时空比例","两季AP增量 −0.0331／+0.0014","未通过","C","研究比较与历史病例","不开放独立预测筛选"),
        ("历史统计与替代查询","按州、月、日型及4小时块的统计表","短中长占比、等级份额、四分位与来源","支持度与数据血缘核验","弱支持不显示比例或分位数","通过","正式课程功能","自由情景入口查询历史统计","各分母分开，低于30标注支持弱"),
        ("历史案例回放","三个独立模型包","独立工作目录复查、单批一致、离线吻合","相同归档预测与标签隔离","工程验证通过","通过","C","真实案例的评分和已知结果","只接收目录ID，须分开获取结果"),
        ("自由输入实时预测","无","分类、平台输入及外部验证均不足","独立新时期与实际首报","不可验收","禁止","D","由条件历史统计替代","无预测入口"),
        ("真实网站部署与旧CatBoost逐条对比","无生产模型","网站联调、归档原索引和原历史库缺失","独立平台联调及历史样本索引","可见性和可迁移性待证据","待证据","BLOCKED","交付本地可用接口供开发","未接入真实网站或交通管理系统")]
    keys=["任务","最终模型","核心指标","强基线","实际增量","验收结果","交付等级","网站功能","使用限制"]
    matrix=pd.DataFrame(basis,columns=keys)
    for path in (OUT/"acceptance_matrix.csv",PACK/"model_acceptance_matrix.csv"):
        matrix.to_csv(path,encoding="utf-8-sig",index=False)
    table_matrix=markdown_table(keys,basis)
    fits=frame("fit_counts")
    md(OUT/"01_已有实验真实性与一致性核验.md",f"""# 已有实验真实性与一致性核验

核对了原 87 次拟合的提交组件、模型文件、训练角色索引散列和 80 个保存预测。重算 {audit['verified_metric_rows']} 个实验季度的标签、混淆矩阵与 Macro-F1。保存的概率是 float32，细小的同分排序差异见复算表。开发窗和确认窗的评价使用全量合格成员；模型拟合从其事前可用队列中最多抽取 240,000 条，学习曲线使用其嵌套子集。概率校准使用独立 8 月窗 110,465 条，未计入直接分类训练样本。旧逻辑回归的原始训练时间窗、天气筛选和分割策略和新模型有差别。逐条原时长复评仍缺归档成员。

{markdown_table(['预算任务','目标','组件','拟合数','最少样本','最多样本'],[(r.budget_task,r.target_scope,r.component,r.fits,num(r.min_rows),num(r.max_rows)) for r in fits.itertuples()])}

## 季度口径更正

原报告的 105,537 是旧模型按**当地开始时间**统计的完整 2023Q1，106,108 是新旧都能评分、按 **UTC 开始时间**分季的共同成员。逐条核验显示当地 2022Q4 有 **{q1['q4_local_enter_q1']:,}** 条移入 UTC Q1，当地 2023Q1 有 **{q1['q1_local_to_q2_utc']:,}** 条移入 UTC Q2，Q1 没有其他排除。等式为 105,537 + 829 − 258 = 106,108。新模型完整 UTC Q1 本身有 {q1['new_all_utc_q1']:,} 条。旧表当地时间和基础表均逐行相等，另外重新读取了受影响行的时区并复算 UTC。

{markdown_table(['2023Q1 口径','模型','条数','精确率','召回率','前10%覆盖'],[(r.sample_definition,r.model,num(r.n),pct(r.precision),pct(r.recall),pct(r.top10_coverage)) for r in old_compare[old_compare.reported_period=='2023Q1'].itertuples()])}

[流转交叉表](tables/quarter_flow.csv) · [跨界样本](tables/quarter_crossing_cases.csv) · [逐行时钟](tables/quarter_member_clock.csv.gz) · [更正前后指标](tables/quarter_corrected_metrics.csv) · [逐次拟合审计](tables/fit_by_component.csv) · [预测复算](tables/prediction_recalculation.csv)
""")
    md(OUT/"02_固定预算排序价值分析.md",f"""# 固定预算排序价值分析

每季对同一事故集应用同一个向上取整的核实预算。对比完全随机期望与300次嵌套超几何抽样、按到达时间、历史州比例、20 km 区域比例、区域时段比例、重训逻辑回归和 LightGBM。原逻辑回归额外在 UTC 共同队列比较。历史率只由 2022-08-01 UTC 前已结束的记录计算，平滑常数30。逐预算列出最高历史命中数，便于检查所有历史规则。周块区间保留固定已实现预算和各策略实际选择，未校正多重比较。

{markdown_table(['季度','队列','核实','四级','精确率','覆盖','Lift','较随机多','较最强历史多','覆盖差95%区间','同等历史命中所需核实','可少核实','净增州','净减州','前5州占正净增'],byq)}

共同成员在 10% 预算下，两季相对旧逻辑回归的四级命中分别由 1,700 增至 2,120、由 1,203 增至 1,398。2023Q1 若以最强历史策略在核实 22,170 条时找到的 2,413 条四级为目标，按模型离线回放核实 14,167 条即可达到，少 8,003 条。这个数使用事后知道的命中位置，证明了同档历史预算的可节省空间。它依赖整季候选提前齐备。

1%–2%预算的每条核实效率最高；5%预算在两季都给出较大的历史基线净增（+1,019、+545）。10%是已有冻结验收点，覆盖与增量均稳定。更高预算逐步饱和，50%时比最强历史基线仅多196和81条。州贡献集中度以所有**正**净增之和为分母。州内、月份和不同历史支持度见分表。分州展示门槛为当期至少2,000条且四级至少30条。

[全部预算](tables/ranking_budget.csv) · [预算区间](tables/ranking_intervals.csv) · [随机模拟](tables/ranking_random.csv) · [同命中所需工作量](tables/ranking_same_hits.csv) · [分州和历史支持度](tables/ranking_subgroups.csv)
""")
    qrows=[]
    srows=[]
    for p in ("2022Q4","2023Q1"):
        for r in main[main.period==p].itertuples():
            qrows.append((p,r.reference,f"{r.delta_count:+,.2f}",f"[{pp(r.low)}, {pp(r.high)}]",
                          "—" if pd.isna(r.delayed) else num(r.delayed)))
        sub=ch[(ch.period==p)&(ch.queue_scope=="full")&(ch.decision_scope=="contested")].iloc[0]
        one=qci[(qci.period==p)&(qci.queue_scope=="full")&(qci.decision_scope=="contested")&
                (qci.reference=="random")&(qci.outcome=="timely_grade4")].iloc[0]
        srows.append((p,num(sub.choices),pct(sub.fifo_expired_fraction_sum),pct(sub.random_viable_fraction_sum),
                      pct(sub.model_grade4),pct(sub.random_grade4),pct(sub.model_timely_grade4),pct(sub.random_timely_grade4),
                      f"[{pp(one.low)}, {pp(one.high)}]"))
    md(OUT/"03_随机策略与动态队列机制审查.md",f"""# 随机策略与动态队列机制审查

主场景以记录开始 UTC 代理到达，每县1人持续在线，每条15分钟，无抢占。空闲人员立即选择已经到达的记录；同秒按冻结顺序；跨日、班次和季度均不清队列。2022年9月暖机，2023-04-01 UTC 停止加入新报告，完成随访并单独记录边界未开始和未完成数。采用相同到达流、能力和分母。完成在到达后30分钟内计及时。独立引擎逐条复现原主场景模型与 FIFO 的完成耗时，对已知四级及时人数也逐季对照通过。

每种服务和人员组合，对逐次随机、固定随机优先级各做100次独立模拟，保存种子顺序、Monte Carlo标准误及经验分位数。主场景效应区间按县配对重采样。固定优先级给每条记录一次随机数，逐次随机则在每次空闲时对现有候选重新抽样。共同成员附表中的逻辑回归使用旧冻结模型，完整成员表使用上一轮同队列重训的逻辑回归。评分加等待权重用 log-odds + 每等待小时1分，在本次作为事后机制对照。

{markdown_table(['季度','对照策略','LightGBM 额外及时四级','及时率差95%区间','较对照推迟四级'],qrows)}

在主场景中，将固定随机相对 FIFO 的差值和模型相对固定随机的差值相加，恰好得到模型相对 FIFO 的差值。两季固定随机已经带来约 488、282 条净增，模型再增 1.27、16.32 条，县块区间跨零。逐次随机的顺序效应较弱，模型仍多 228.05、140.56 条，但共同队列上的区间跨零。LIFO 在全量主场景又比模型多 261、84 条。这里的差值拆解是描述性比较；服务过程和提前选择会改变后续积压。

## 同一候选集合

以 FIFO 的每个派单时点为共同参考，候选都是该刻已到达且尚未处理的报告。精确随机期望是候选中符合条件的四级记录比例，只在选择当下计算。统计列为存在竞争的决策次数，并保留截止前决策的敏感性表。

{markdown_table(['季度','竞争次数','FIFO候选已无及时可能','随机候选仍可及时','选中四级 模型','选中四级 随机','选中及时四级 模型','选中及时四级 随机','及时率差95%区间'],srows)}

每条服务需15分钟，已经等待超过15分钟的记录即使立即开始也无法满足30分钟完成时限。竞争时点约四分之三的 FIFO 候选已失去及时机会，解释了为什么打破 FIFO 会增加及时数。固定随机和后到优先都能利用这项机制。单步反事实的收益不能相加为完整队列收益。模型仍会推迟部分四级；例如 Q1 比 FIFO 推迟 {int(fifs.delayed):,} 条四级，完整表同时记录二级及总体等待尾部。全量 5/10/15/20/30 分钟、1–3 人和 15/30/60 分钟时限均已计算，服务时间超过完成时限的组合标为结构性不可行。

[服务及等待](tables/queue_outcomes.csv) · [随机标准误与区间](tables/queue_mc_distributions.csv) · [同候选单步](tables/queue_same_candidates.csv) · [同候选区间](tables/queue_same_candidates_intervals.csv) · [分州](tables/queue_state_outcomes.csv)
""")
    rows=[]
    for period in ("2022Q4","2023Q1"):
        for method in ("ordinal_long","direct_long","logistic_long","frozen_spacetime","area_month_hour_history","all_long"):
            z=model_l(period,method)
            rows.append((period,method,num(z.grade_long_n),pct(z.prevalence),pct(z.precision),pct(z.recall),
                         f"{z.f1:.4f}",f"{z.ap:.4f}",pct(z.top20_coverage),num(z.reviewed),num(z.fp),num(z.fn)))
    md(OUT/"04_长时事故二分类专项验收.md",f"""# 长时事故二分类专项验收

任务正类仍为记录间隔大于120且不超过1440分钟，0–120分钟为负类。用于同样本比较的单独逻辑回归为本轮唯一新增拟合。所有阈值诊断使用此前分离的2022年9月选择集，盲留新时期仍缺失。固定常数评分没有排序区分度，表里若出现与随机期望不同的前20%覆盖，来自确定性的同分先后顺序。全部预测为长时及随机排序未使用概率损失评价。

{markdown_table(['季度','策略','长时数','基准比例','精确率','召回率','F1','AP','前20%覆盖','提示数','误报','漏报'],rows)}

全判长时的 F1 与 2p/(1+p) 两窗逐项吻合。模型对全判长时的 F1 提升两季分别为 0.0074 和 0.0451，配对周块95%区间分别约为 [0.0025, 0.0114]、[0.0248, 0.0493]。真实比例在 Q1 已有 {pct(dl.prevalence)}，模型精确率比它高 {pp(dl.precision-dl.prevalence)}；在 {num(dl.reviewed)} 条提示中找到 {num(dl.tp)} 条，仍漏 {num(dl.fn)} 条。全判长时核实全部 {num(da.reviewed)} 条，找到全部 {num(da.tp)} 条。Q1 的高召回同时来自在这一季对约 {pct(dl.reviewed/dl.n)} 的记录发出长时提示。

冻结门槛要求两季精确率≥45%、召回率≥55%、AP至少超两项强基线0.02且前20%覆盖至少超0.03。Q4精确率37.10%、AP较两强基线的较优者低0.0331；Q1的AP和前20%覆盖增量仅0.00144、0.00098。相对于直接三分类长时列，Q1的F1差接近零且区间跨零。可描述历史筛查和工作量与漏报交换，现有证据不足以支持独立上线。概率校准图表只用于研究代理分数的可靠性检查。记录间隔以事后清洗样本为条件，不具有真实清障标签的语义。

[完整指标和短时误报](tables/long_baselines.csv) · [冻结门槛](tables/long_acceptance_gates.csv) · [配对周块区间](tables/long_week_bootstrap.csv) · [来源州月时段](tables/long_subgroups.csv) · [概率分箱](tables/long_calibration.csv) · [校准曲线](figures/09_长时评分校准.png)
""")
    md(OUT/"05_模型最终冻结与停止训练决定.md",f"""# 模型最终冻结与停止训练决定

本轮新增等级拟合0次，时长拟合1次（用于同样本二分类逻辑回归基线，耗时 {load(OUT/'logs/additional_fit.json')['wall_seconds']:.1f} 秒）。累计 88 次，等级44、时长44。原80项实验及权重保留，新增基线不替换任何默认模型。队列回放、历史比例、Bootstrap和重评分均未拟合模型。

正式冻结排序/等级研究的 LightGBM 与 Platt、时长三分类 LightGBM 和有序二分类 LightGBM。只打包这些权重、嵌入预处理器、固定阈值、字段目录、SHA-256 及实际读取的冻结历史快照。一级至四级直接模型和分位数模型继续留在原研究归档。冻结验收标准散列为 {gate_sha}。原排序和原队列的 FIFO／历史验收结果保留；本次新增的随机对照要求使动态队列的交付级别定为 C。

停止继续训练。固定预算排序已有稳定的历史信号，动态队列的瓶颈在完整接报流、真实到达定义、服务能力和评价设计。时长的瓶颈在跨期标签占比、目标语义和现场信息；有序模型对强基线增量不足。候选方向是有首报快照与现场标签的新的外部队列验证。未用追加预算继续搜索。

[模型清单](model_registry.json) · [最终验收](acceptance_matrix.csv) · [新增拟合](logs/additional_fit.json)
""")
    md(OUT/"06_平台功能开放与限制清单.md","# 平台功能开放与限制清单\n\n"+table_matrix+
       "\n\n固定预算页面保留所有分组支持度。动态队列默认显示 FIFO，其他策略和时限仅使用实际计算的参数。"
       "历史查询按真实归档分母显示数量。真实恢复时间、实时分级、真实核实人员调度均无平台预测入口。")
    md(OUT/"07_网站开发人员接入说明.md","""# 网站开发人员接入说明

从项目交付目录读取平台契约和字段字典，先用自带请求响应样例联调。后端可在 Python 服务内调用 `runtime.request(action, payload)`，也可直接读取预计算 JSON。依赖安装完成后，运行 `python runtime.py ranking '<JSON对象>'` 可复算同一份返回。独立工作目录可直接运行，网站端无需原 CSV 或原训练路径。

| 页面 | 请求与返回 | 服务端输入及展示规则 |
| --- | --- | --- |
| 高影响排序 | period、cohort、state、budget；返回各策略的核实数、发现数、覆盖、Lift | 仅两季及八个测试预算。州局部预算要求当期≥2,000且四级≥30。原逻辑回归使用共同队列；完整队列只有重训逻辑回归。随机命中是期望数。 |
| 交通管理模拟 | period、service_minutes、reviewers、deadline_minutes、policy | 只开放实际核验组合，服务时间超过时限返回 STRUCTURALLY_INFEASIBLE。grade=0 为全体、2及4为历史等级。随机策略返回100次均值，界面保留标准误和等待尾部。 |
| 时长研究 | 打开 duration_research 与 duration_binary 的 evaluation.json，按目录回放 | 短中长为有界记录间隔。展示基线、长时先验和误差；无实时恢复时间。 |
| 历史回放 | replay 与 observed 分两步传 task 和 ids，1–100个整数 ID | 读取 catalog 中可观察字段。单条和批量一致。真实标签单独调用 observed，前端不得把标签或字段加回 replay。 |
| 自由情景 | historical 传州、历史年月、日型及本地4小时起点 | 使用历史统计，响应显示等级与时长各自分母、来源比例可从计数派生、区间四分位；支持不足返回计数和空比例。 |

错误使用 `ok=false` 及错误代码。API 不接收真实标签、自由特征、未知数据源或目录外ID。网站联调、用户权限与部署验收由下一阶段完成。

[平台契约](../../Final_Delivery/api_contract/platform_contract.json) · [字段字典](../../Final_Delivery/api_contract/fields.json) · [实际样例](../../Final_Delivery/api_contract/request_response_examples.json)
""")
    md(OUT/"08_课程报告可用研究结论.md",f"""# 课程报告可用研究结论

在按 UTC 分季的 Source1 二级和四级历史队列中，加入事前历史特征的 LightGBM 在前10%预算覆盖 54.70% 和57.96%的四级报告。相对最强的地区历史规则，分别多找到 {num(q2.extra_vs_best_history)}、{num(q3.extra_vs_best_history)} 条。原冻结逻辑回归在共同成员上分别少420和195条。数据支持在有界历史队列中展示事故优先级。

模型在15分钟服务、每县1人的历史队列中，比先到先核实多及时核实489和298条，但相对于固定随机优先级仅多约1和16条，配对区间含零。后到先核实主场景下及时数还更高。同一候选集合上，模型挑到可及时完成的四级报告比例未与精确随机期望区分。核实收益很大部分可由打破先到先得与截止时限机制解释。

长时有序模型在2023Q1的精确率为50.83%、召回83.26%、F1为0.6312。全判长时已获F1为0.5861，直接三分类的长时列为0.6314。两个已复看的季度没有同时通过强基线增量门槛，时长只保留历史研究和历史分布。独立业务结论仍需首报、真实现场标签、完整接报流和全新时期。
""")
    md(OUT/"10_AI协作与复核记录.md","""# AI协作与复核记录

本阶段使用本地归档对齐稳定事故ID，复算上轮80项实验，构建独立队列事件引擎，执行补充基线拟合并生成离线网站交付包。新的比较包含已查看过的历史数据，属于最终专项复核和机制分析。验收阈值、原预测、原权重及上轮计数保持原状。

多人员引擎试跑暴露出空闲后并发人员的服务时钟可能倒退。已用跨空闲期的合成案例复现、修正为单调派单时钟，再重跑所有人员组合并以单人逐事件结果和原归档交叉核验。这个问题出现在本轮新建的多人员敏感性实现，无需改动原队列输入或结论。

人工复核和网站运行验收仍待完成。请保留两个随机结果的差别、候选集反事实的边界、UTC/当地季度口径、初期输入未验证和长时目标的定义。整个流程未提交、推送或上传项目数据。
""")
    release="""# 最终模型与网站数据交付

本目录可独立复制。正式课程功能是历史统计和历史预算排序，队列模拟和预测分数属于有明确范围的历史研究回放。实际接入网站的宿主与外部部署尚未验收。

- `severity_ranking` 保存唯一默认等级评分权重、历史配置、全量和共同样本容量表。
- `duration_research`、`duration_binary` 保存各自唯一默认研究权重和真实归档病例。
- `historical_statistics` 和 `simulation` 保存按支持参数预计算的轻量数据。
- `api_contract` 保存参数字典、实际请求响应和使用限制。

安装 `requirements.txt`，从任意工作目录用 Python 3.12 执行 `runtime.py`。示例请求和响应见 [样例](api_contract/request_response_examples.json)。三个模型以独立副本完成离线一致性、批量和标签隔离验证。归档权重使用可信本地 joblib 文件，运行时会校验指纹。

[冻结模型登记](model_registry.json) · [最终验收](model_acceptance_matrix.csv) · [平台契约](api_contract/platform_contract.json)
"""
    md(PACK/"README.md",release)
    md(OUT/"09_正式提交与依赖文件清单.md","""# 正式提交与依赖文件清单

正式交付包括 Final_Delivery、final_model_review 源码和本目录的报告、表格、图表、核验 JSON。提交候选与当前是否被忽略均见 SHA-256 清单。现有 Git 忽略规则会排除原始大表、实验 NPZ、部分 joblib 和日志。最终包中复制的运行权重不使用 Analysis 的忽略规则。没有暂存、提交或推送。

历史网站 JSON 和独立回放只需复制 Final_Delivery 及安装其中锁定的 Python 依赖。完整专项复验另需原项目的 cohort、角色文件、归档预测和公共表，列在单独传输与输入清单。队列模拟再计算使用 Windows .NET Framework C# 编译器，网站读取预计算 JSON 时不依赖编译器或原始数据。

仓库发布最终报告、摘要表和运行资产。逐行季度变动、按县决策时点数据等明细保留在本地，具备下表数据后可运行对应命令复算。

```powershell
python -X utf8 -m final_model_review audit
python -X utf8 -m final_model_review ranking
python -X utf8 -m final_model_review queue
python -X utf8 -m final_model_review long
python -X utf8 -m final_model_review package
python -X utf8 -m final_model_review verify
python -X utf8 -m final_model_review report
```

新增逻辑回归的完成检查点存在时只读取保存分数。队列使用输入与引擎指纹检查缓存。所有输出按同一 UTC 和本地口径标注。

[提交候选及散列](submission_files.csv) · [需单独传输及外部依赖](separate_and_input_files.csv) · [网站运行依赖](../../Final_Delivery/requirements.txt)
""")
    corrections=[
        ("04_等级模型自动优化报告.md","本次复核将旧 105,537 条明确为完整当地 2023Q1，将 106,108 条明确为 UTC Q1 的新旧共同成员。当地 Q4 转入829条，当地 Q1 转出258条。保留原预测和模型，详见[季度口径更正](../../final_model_review/01_已有实验真实性与一致性核验.md)。"),
        ("08_最终模型验收报告.md","本文件记录初步验收。最终专项复核保留原 FIFO／历史比例门槛的通过记录；新增的固定随机优先级对照未证实动态增量，连续模拟交付级别更新为 C。固定预算历史排序保持 B。见[最终交付验收](../../final_model_review/06_平台功能开放与限制清单.md)。")
    ]
    for name,note in corrections:
        path=PREV/"reports"/name
        original=path.read_text(encoding="utf-8")
        label="## 最终专项复核补注"
        if label not in original:
            with path.open("a",encoding="utf-8") as stream:
                stream.write(f"\n{label}\n\n{note}\n")
    from .plots import plot
    plot()
    files,bytes_n=record_file_lists()
    write(OUT/"release_summary.json",{"output_files_in_inventory":files,"delivery_bytes":bytes_n,
                                     "reports":10,"figures":len(list((OUT/"figures").glob("*.png"))),"runtime_verification":True,"fits_total":88,
                                     "new_fits_severity":0,"new_fits_duration":1,"queue_grade":"C","ranking_grade":"B"})
