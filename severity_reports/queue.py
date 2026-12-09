"""Saved-output reports grouped by research stage."""
from pathlib import Path

ROOT_DIRECTORY = Path(__file__).resolve().parent.parent


def queue_replay():
    """Rebuild the queue_replay report from saved experiment outputs."""
    import json
    import numpy as np
    import pandas as pd
    from severity_queue_replay import OUT, ROOT
    from severity_stage234 import sha256
    
    verification = json.loads((OUT / "verification.json").read_text())
    assert verification["arrival_aware"] and not verification["final_test_loaded"]
    protocol = json.loads((OUT / "protocol.json").read_text())
    assert sha256(ROOT / "severity_queue_replay.py") == protocol["code_sha256"]
    scores = pd.read_csv(OUT / "scores.csv")
    county = pd.read_csv(OUT / "county_scores.csv")
    changes = pd.read_csv(OUT / "paired_completion_changes.csv")
    deltas = []
    for (fold, minutes), group in county.groupby(["fold", "service_minutes"]):
        for comparator in ["fifo", "historical_time_place"]:
            left = group.loc[group.policy.eq("model_p4")]
            right = group.loc[group.policy.eq(comparator)]
            joined = left.merge(right, on=["state", "county", "timezone"], suffixes=("_model", "_reference"), validate="one_to_one")
            np.testing.assert_array_equal(joined.completed_model, joined.completed_reference)
            supported = joined.grade4_deadline_support_model.gt(0)
            difference = joined.grade4_within30_model - joined.grade4_within30_reference
            model = scores.loc[scores.fold.eq(fold) & scores.service_minutes.eq(minutes) & scores.policy.eq("model_p4")].iloc[0]
            reference = scores.loc[scores.fold.eq(fold) & scores.service_minutes.eq(minutes) & scores.policy.eq(comparator)].iloc[0]
            deltas.append(dict(fold=fold, service_minutes=int(minutes), comparator=comparator,
                total_counties=len(joined), grade4_supported_counties=int(supported.sum()),
                counties_more_timely_grade4=int((supported & difference.gt(0)).sum()),
                counties_fewer_timely_grade4=int((supported & difference.lt(0)).sum()),
                additional_grade4_within30=int(model.grade4_within30-reference.grade4_within30),
                recall30_difference=float(model.grade4_recall30-reference.grade4_recall30),
                restricted_mean_time_reduction=float(reference.grade4_restricted_mean_minutes-model.grade4_restricted_mean_minutes),
                extra_completed_grade4=int(model.verified_grade4-reference.verified_grade4)))
    pd.DataFrame(deltas).to_csv(OUT / "paired_policy_deltas.csv", index=False)
    columns = ["fold", "service_minutes", "policy", "completed", "verified_grade4",
               "grade4_per10", "grade4_deadline_support", "grade4_within30",
               "grade4_recall30", "grade4_restricted_mean_minutes"]
    text = [
        "交通事故报告核实队列回放",
        "",
        "任务是评估已有B模型四级评分，能否在相同人工核实能力下让历史四级报告更早完成核实。",
        "结果显示两个窗口均有小幅的30分钟期限内覆盖收益，且部分四级报告被推迟。预算和地区决定收益幅度，需同时审视提前和延后。",
        "使用已查看的2020年12月和2021年第四季度开发评价记录。开始时间近似接报时间，历史Severity=4作为目标代理。",
        "三种排序分别为到达顺序、过去合格记录的县/六小时时段四级比例、B原版P4。每次选择仅包含已到达且待核实的事件，相同评分按到达时间和记录ID排序。",
        "",
        "模拟条件",
        "每个州/县/时区组合设一个虚拟核实人员，单条服务分别耗时5、15、30分钟。服务一经开始就完成，不被新事件打断。人员空闲时立即取下一条。起始队列为空，窗口结束后停止计数。",
        "5/15/30分钟是分析假设，缺少真实核实时长、班次和可用警力。该值不能换算为推荐警员人数。",
        "历史基线仅使用较早修正段/选择段中结束早于评价起点的记录，取最近90天可用样本。2020只覆盖10—11月。县/六小时时段比例用100个虚拟观测向全局比例收缩，此数值在评分前固定。",
        "县界近似资源辖区，县内跨时区分开排队。当地时间转UTC比较，夏令时歧义/不存在时刻和缺辖区行排除，数量见cohort.json。",
        "",
        "总体结果",
        scores[columns].round(6).to_string(index=False),
        "",
        "单位与分母",
        "grade4_per10为每完成10次核实得到的历史四级报告数。grade4_within30为接报后30分钟内完成的四级数，分母仅包括窗口结束前至少30分钟到达的四级。",
        "grade4_restricted_mean_minutes是接报至核实完成耗时，包含正在服务的时间，每条最多记120分钟。尚未完成按120分钟计，仅使用窗口结束前至少120分钟到达的四级。",
        "service_minutes=30时，30分钟指标基本只计无需排队即可开始服务的记录，同刻批量到达仍可能因排序而变化。",
        "",
        "模型相对到达顺序及简单历史比例的配对差异",
        pd.DataFrame(deltas).round(6).to_string(index=False),
        "",
        "四级报告被提前或推迟的数量",
        changes.to_string(index=False),
        "earlier/later仅统计两种策略在窗口内都完成且时间严格提前/推迟的四级。rescued_before_end表示到达顺序未完成、排序后完成，displaced_past_end表示相反情形。",
        "",
        "决策含义",
    ]
    for fold in scores.fold.unique():
        for minutes in [5, 15, 30]:
            row = next(r for r in deltas if r["fold"]==fold and r["service_minutes"]==minutes and r["comparator"]=="fifo")
            text.append(f"{fold} 每条{minutes}分钟时，模型相比先到先核实，30分钟内四级核实数变化{row['additional_grade4_within30']:+d}，四级120分钟封顶平均耗时减少{row['restricted_mean_time_reduction']:.2f}分钟。")
    text += [
        "三种策略每县的完成总数相同。持续时间充裕时，各策略会处理大多数记录，完整时期的每10次四级发现数可能近似相等，模型收益主要体现为完成先后和期限内覆盖。",
        "更早核实一部分事件会让其他事件更晚，配对记录同时报告这两种变化。模型排序的适用性还取决于可接受的等待上限。",
        "",
        "解释和后续数据",
        "P4用于形成候选核实顺序，支持的解释是某些历史四级报告获得更早核实。要验证占道处置或警力需求，需补充首报快照、核实后的占道/车辆移动结果、接报/核实时间、人员可用状态和实际调度记录。",
        "天气合格筛选后的事故只是全部工作量的一部分。遗漏事件、窗口前积压和真实辖区边界可能改变拥挤程度。模型输入在历史开始时刻的实际可用性也缺少快照证据。",
        "核实后准确获知历史等级、固定服务时长均为模拟假设。本次没有反事实识别警力安排对事故后果的影响。收益仍需真实工作流数据确认。",
        "2021年每条15分钟情景，模型比到达顺序多及时核实85条，比历史时空比例多68条。四级120分钟封顶平均核实耗时为27.61分钟，到达顺序为29.70分钟。窗口内都完成的四级中268条提前、170条延后，另15条从窗口后提前到窗口内、11条反向推迟。",
        "同情景洛杉矶县30分钟内四级数由0/45增至13/45，迈阿密-戴德县由0/19增至10/19。圣迭戈县由7/10降至6/10。以上为开发回放的地区例子，样本量较小。",
        "回放不使用2022—2023保留测试，也没有按结果选定某个核实预算作为真实配置。窗口和模型均已参与此前开发，指标为描述性结果。",
        "",
        "复现",
        "python -m unittest test_severity_queue_replay.py",
        "python -u severity_queue_replay.py",
        "python -m severity_reports queue_replay",
        "完成输出拒绝覆盖。protocol.json包含评分前协议和缓存指纹，county_scores.csv可追溯每县结果，completion_records.csv.gz包含每条完成时间。",
        "已验证未来到达事件不能插队到已开始服务之前、同刻到达的确定性排序、固定核实能力与相同完成总数。"
    ]
    (OUT / "report.txt").write_text("\n".join(text), encoding="utf-8")
    print(scores[columns].round(4).to_string(index=False))
    print(pd.DataFrame(deltas).round(4).to_string(index=False))


def queue_choice_audit():
    """Rebuild the queue_choice_audit report from saved experiment outputs."""
    import json
    import joblib
    import numpy as np
    import pandas as pd
    from severity_queue_choice_audit import OUT, CACHE
    from severity_stage234 import ROOT, FACILITIES, sha256
    
    decisions = pd.read_csv(OUT / 'decisions.csv.gz', dtype={'fold': 'string'})
    intervals = []
    rng = np.random.default_rng(20261208)
    for (fold, minutes), frame in decisions.groupby(['fold', 'service_minutes']):
        for comparator in ['fifo', 'historical', 'random']:
            work = frame.assign(delta=frame.model_hit-frame[comparator+'_hit'], n=1)
            blocks = work.groupby(['state', 'county', 'timezone'])[['delta', 'n']].sum().to_numpy()
            sample = rng.integers(0, len(blocks), size=(1000, len(blocks)))
            totals = blocks[sample].sum(axis=1)
            low, high = np.quantile(totals[:, 0]/totals[:, 1], [.025, .975])
            intervals.append(dict(fold=fold, service_minutes=minutes, comparator=comparator,
                counties=len(blocks), hit_rate_difference=work.delta.mean(), low=low, high=high))
    pd.DataFrame(intervals).to_csv(OUT / 'county_block_intervals.csv', index=False)
    cases = pd.read_csv(OUT / 'case_candidates.csv')
    index = json.loads((CACHE / 'cache_index.json').read_text())
    raw = pd.concat(pd.read_pickle(CACHE / 'raw_cache' / name) for name in index['2021']).set_index('base_row')
    raw = raw.loc[cases.base_row].copy()
    bundle = joblib.load(ROOT / 'Analysis/severity_feature_comparison/2021_B_model.joblib')
    encoder = bundle['full_inputs'].baseline
    prepared = bundle['weather'].transform(raw)
    x = pd.DataFrame(encoder.encode(prepared.assign(**dict.fromkeys(FACILITIES, 0))), columns=bundle['columns'])
    terms = np.asarray(bundle['model'].booster_.predict(x, pred_contrib=True)).reshape(len(x), 4, x.shape[1]+1)
    logits = terms.sum(axis=2)
    exp = np.exp(logits-logits.max(axis=1, keepdims=True))
    probabilities = exp/exp.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(probabilities, bundle['model'].predict_proba(x), atol=1e-12)
    np.testing.assert_allclose(probabilities[:, 3], cases.p4, atol=1e-12)
    full = []
    for i, row in cases.iterrows():
        for k in range(4):
            for feature, contribution in zip([*x.columns, 'base_logit'], terms[i, k]):
                full.append(dict(case=row['case'], base_row=int(row.base_row), grade=k+1,
                                 feature=feature, contribution=contribution))
    pd.DataFrame(full).to_csv(OUT / 'case_multiclass_contributions.csv', index=False)
    for k in range(4):
        cases['p'+str(k+1)] = probabilities[:, k]
    cases.to_csv(OUT / 'case_probabilities.csv', index=False)
    lines = ['同候选集选择审查补充解释', '',
        '15分钟情景的全部竞争时刻中，2020模型命中率1.6865%，随机期望1.7214%；2021模型1.6765%，随机期望1.7094%。',
        '2021年30分钟情景中模型2.0842%，随机期望1.6731%；2020同情景模型1.5319%，随机期望1.5962%。',
        '目前选择收益随窗口和虚拟服务时长变化，尚不足以确定稳定适用条件。', '',
        '按州/县/时区整体重采样1000次，保留同县内重复候选和时序依赖；跨县共同冲击未建模。',
        '以下区间仅描述已查看开发数据，对多情景比较未作校正，不代表新的独立验收。',
        pd.DataFrame(intervals).to_string(index=False), '',
        '成功例位于AL Tuscaloosa。2021-11-17，一条二级报告已等30分钟，一条四级报告已等6.78分钟。',
        '模型选中四级，两个P4约为0.33617%和0.33615%，差异极小。两条报告的P4/P2几乎相同。',
        '四类概率一起归一化，其他等级的评分变化也能改变P4。该例说明一次正确选择可以发生在近乎相同的评分之间。',
        '失败例位于AL Jefferson。2021-12-16 03:17，两条报告同时到达，实际分别为四级和二级。',
        '模型给二级报告P4约1.5848%，四级报告约1.5509%，从而优先选了二级。',
        '对模型选中的二级报告，四级相对二级的对数比贡献中，小时余弦约+0.689，县约+0.344，天气类型约-0.361，州约-0.391。',
        '这些值相对模型基准项解释单条预测。解释两条的差异需要逐项相减；失败例邮编差异贡献约-0.111，月份正弦约+0.078。',
        '树模型贡献取决于输入组合，相同时间或天气也可能因交互而分得不同贡献。',
        'case_multiclass_contributions.csv给出四类所有原始评分贡献。每类求和得z，P4=exp(z4)/sum(exp(z1)..exp(z4))，已逐条核验。',
        '候选案例按最小候选集和固定地区/时间顺序挑选，方便检查，不能用于估计总体成功率。', '',
        '下一步先在已有开发期检验近期训练与地区/来源分布变化是否解释失败，并记录首报输入缺口。',
        '若继续改模型，应先固定时间划分、候选与逐级指标，再执行比较。2022—2023已用于验收，后续重用应标明已查看。',
        '警力人数、车辆与处置装备的建议需要首报占道信息、真实核实耗时、在岗资源和实际调度结果。',
        '复现补充分析 python -m severity_reports queue_choice_audit。']
    (OUT / 'interpretation.txt').write_text('\n'.join(lines), encoding='utf-8')
    (OUT / 'supplement_verification.json').write_text(json.dumps(dict(
        code_sha256=sha256(Path(__file__)),
        additive_multiclass_probabilities_match=True,
        decisions_sha256=sha256(OUT / 'decisions.csv.gz'),
        final_test_loaded=False), indent=2), encoding='utf-8')


