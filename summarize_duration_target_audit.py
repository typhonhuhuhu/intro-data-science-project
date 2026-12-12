"""Research scope completion and duration-label audit conclusions."""
import json
import pandas as pd
from audit_duration_target import OUT,ROOT

def main():
    s=pd.read_csv(OUT/'source_year_summary.csv'); t=pd.read_csv(OUT/'top_exact_durations.csv'); policies=pd.read_csv(OUT/'policy_sensitivity.csv')
    v=json.loads((OUT/'verification.json').read_text()); e=json.loads((OUT/'task_export_check.json').read_text())
    assert v['protected_hashes_unchanged'] and v['code_hash_matches'] and v['checks']['clean']['duration_policy_mismatches']==0
    assert e['historical_export_rows']==e['expected_from_clean_weather_cohort']
    main=s.loc[s.source.eq('all')]
    bysource=s.loc[s.stage.eq('clean')&s.cohort.eq('all_history')&s.source.ne('all')]
    sensitivity=policies.loc[policies.stage.eq('clean')&policies.cohort.eq('all_history')&policies.source.eq('all')]
    top=t.loc[t.stage.eq('clean')&t.cohort.eq('all_history')&t['rank'].le(5)]
    sources=[
      {'url':'https://learn.microsoft.com/en-us/bingmaps/rest-services/traffic/traffic-incident-data','accessed':'2026-12-08','support':'end为将结束的时间，存在isEndTimeBackfilled标识start+2h计算；并非所有结束时间为人工确认恢复时间。','limit':'当前文档不能确认历史Source品牌或历史回填比例；本CSV缺回填标识与更新时间。'},
      {'url':'https://developer.mapquest.com/documentation/api/traffic/incidents/get.html','accessed':'2026-12-08','support':'startTime/endTime为事件起止时间字段；另有独立delay字段。','limit':'不能由endTime推断FHWA时点；无Source官方映射。'},
      {'url':'https://ops.fhwa.dot.gov/tim/preparedness/tim/performance_measures.htm','accessed':'2026-12-08','support':'道路清除、事件清除分别依赖首次获知、全部车道开放、最后响应者离场等不同时间点。','limit':'本数据没有这些时点链，因此记录间隔不能直接替代真实清除时间。'}]
    (OUT/'source_evidence.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2),encoding='utf-8')
    decision={
      'date':'2026-12-08','arithmetic_chain':'passed:recomputed duration with current second-truncation/0.1minute policy matches historical clean labels',
      'label_name':'recorded_start_end_interval_minutes','physical_clearance_or_recovery_validated':False,
      'initial_prediction_time_validated':False,'current_le24h_export':'legacy truncated-label cohort,not representative of full-duration population',
      'modeling_decision':'conditional research modeling only after target/policy frozen;do not market as true recovery-time prediction',
      'policy_decision':'preserve existing exports;retain raw start/end for separate diagnostic label,flag >24h/7d/heaping;do not automatically delete fixed-duration records or claim all long records erroneous',
      'future_comparisons':['positive full recorded interval with robust/log or quantile methods','explicit bounded target min(recorded_interval,1440),label capped semantics','legacy<=24h sensitivity only,report selection coverage'],
      'missing_evidence':['historical source/vendor field definitions and mapping','actual vs estimated/backfilled end flags','first report/update snapshots and field availability times','correspondence to all-lanes-open or traffic-recovery observations'],
      'scope':'2016-2021 only;no new training/test statistics/rewritten labels'}
    (OUT/'target_decision.json').write_text(json.dumps(decision,ensure_ascii=False,indent=2),encoding='utf-8')
    report='''步骤1、2完成记录（2026-12-08）

步骤1：研究问题与平台场景固定
研究范围见根目录Research_Scope.txt，README已链接并修正过时状态。
保留历史事故时空分析与交通影响探索性预测。分别定义历史浏览、来源未知的手动情景、来源已知报告三条路径；来源未知不能套用来源条件模型的分数。目标限定“被收录事故的历史报告等级”和待审计“记录起止间隔”，首次获知时预测真实影响尚需快照和字段时点证据。
输入保持时间/位置/天气/真实设施40字段；持续时间不作等级输入，两任务不使用彼此实际标签。输出研究概率、版本、样本支持与边界；显式decision_grade与最大概率等级分别记录。未来独立验收前须固定候选和关键类别容差；未虚构业务标准或改变项目名称。

步骤2：时长标签链路审计
范围为2016—2021开始的原始记录5719309、清洗记录5424668；扫描文件时先按开始年份过滤后才计算时长，不统计2022/2023测试时长。复现clean_data.py截断小数秒后计算end-start，检查原标签按0.1分钟四舍五入和>24h置空规则。
'''+main[['stage','cohort','n','missing','negative','zero','gt24h','gt7d','exact120_rate','positive_all_mean','positive_all_median','positive_le24h_mean','positive_le24h_median']].to_string(index=False)+'''

逐条检查：历史清洗duration_min与当前代码规则不一致0条；历史天气任务覆盖2577349条，其中>24h7801条，现时长导出2569548条，与重建数量一致。导出计数不是逐ID成员一致证明；清洗表与天气缓存base_row则已核对覆盖。原始小数秒历史169439条，此审计复现原秒截断，不宣称亚秒标签准确；0.1分钟舍入会进一步损失秒级精度。

主要发现一：长尾非常稀少但支配平均数
清洗历史>24h16900条，占0.3115%；这些记录贡献约74.97%的正记录间隔总和。正记录均值408.20分钟，剔除>24h后102.50分钟；中位数59.57→59.55分钟，变化很小。
'''+sensitivity.to_string(index=False)+'''
上限24h、7天及截尾处理均显著改变标签分布。现导出不是对全体事故时长的无偏样本；其目标最多是保留区间内记录间隔的条件分布。实际预测时不知道最终时长是否<=24h，不能用真实未来时长筛选作为线上准入条件。
clean_data.py旧日志将全部>24h称为记录错误，证据不足；本轮纠正研究解释，不覆盖旧脚本/CSV以保持实验可复现。最长间隔约2812939分钟（约5.35年）应重点核查，但不能据它认定所有>24h均错误。

主要发现二：堆积不是只有整2小时
精确120分钟仅占清洗历史0.2515%，删除它的敏感性分析并未解决长尾。整360分钟有364208条（6.71%）；Source1占364206条，约该来源16.07%。
'''+top.to_string(index=False)+'''
Source1在2016/2017年中位数均360分钟、2018年240分钟，2021年约118.12分钟；Source2/3在部分年份在约29分40秒到30分钟附近堆积。模式可能与实际持续时间、估计/有效期/更新节律或采集处理有关，目前不足以确立机制，不按整时长批量删标签。

主要发现三：跨来源/时期差异显著
'''+bysource[['source','year','n','gt24h','gt24h_rate','positive_all_median','positive_all_p99']].to_string(index=False)+'''
清洗历史Source1的>24h率2021年约1.117%，Source2同年约0.0256%；长时处理会对不同来源施加不同选择偏差。合并均值与来源构成变化可能混淆真实交通差异，未来应分来源/时期报告。

语义证据与不可判定项
'''+json.dumps(sources,ensure_ascii=False,indent=2)+'''
原始CSV无lastModified、isEndTimeBackfilled、首次报告快照或全车道开放时点。现接口规则不能回溯证明历史Source对应品牌。起止时间是无偏移本地字符串，夏令时或时钟口径可能影响个别差值，未进行没有依据的统一UTC修正。

审计结论
算术与代码链路通过；真实恢复/清除时长的语义验收未通过。可有条件研究“记录起止间隔”，尚不支持把模型称作真实恢复时间预测器。未训练时长模型。
建议先保留原始间隔和>24h/7天/整时长风险标志，分别冻结全量正间隔、明确定义的24h封顶目标和原<=24h敏感性对照；不要先删除长尾再将结果推广至所有事故。分位数/稳健方法的效果也需独立时序验证，不能仅因分布长尾就宣布更优。
超过阈值记录在本数据中有已记录end，不自动等于右删失；缺观察截止/实际解除状态时不能直接套生存模型解释。预计/回填终点若无法识别，预测的仍可能是报告机制。

收益与代价
收益：明确了可交付范围；核实标签链路；量化24h过滤造成的目标变化，定位整6h与来源/年份变化。代价：收缩“真实交通恢复时间”的承诺；后续若要实用预测，需要外部时点证据或新快照，现CSV不能独立补齐。
待解puzzle：6h堆积机制是什么；长尾哪些是实际持续、哪些是更新/数据错误；供应商时间定义是否跨版本变化；记录起止间隔能否在未来提供超越近期来源中位数的增量。这些不以调参或主观重标代替证据。

验证：原脚本和runtime保护哈希保持，审计代码哈希与协议匹配，历史标签重算一致，任务导出历史计数核对通过。原数据和训练模型未覆盖，最终测试未用于任何时长分布选择或训练。
'''
    (OUT/'report.txt').write_text(report,encoding='utf-8')
    p=ROOT/'进度记录.md'; text=p.read_text(encoding='utf-8'); heading='## 2026-12-08 研究场景固定与时长标签审计（步骤1、2）'
    if heading not in text:
        p.write_text(text+'\n\n'+heading+'\n\n已完成Research_Scope.txt，区分历史浏览、手动来源未知情景、已知来源报告；明确报告等级/记录起止间隔与真实物理影响的区别，输入输出与独立验收路径。README修正过时状态并链接成果。\n\n审计audit_duration_target.py与summarize_duration_target_audit.py，报告Analysis/duration_target_audit/report.txt；协议、分来源年/月分布、精确时长堆积、政策敏感性、语义证据与target_decision.json保留。\n\n历史原始5719309、清洗5424668条。历史清洗duration_min重算不一致0条；>24h16900条（0.3115%）贡献约74.97%记录时长总和，均值408.20→删除后102.50分钟，中位数59.57→59.55分钟。天气历史2577349条中>24h7801，时长导出历史2569548条与预期计数吻合。\n\n整120min占0.2515%；整360min有364208条，其中Source1为364206条（该来源约16.07%），Source1在2016/17中位360min、2018为240min、2021约118.12min，显示强来源/时期模式。堆积不证明回填，长尾也不全是错误；旧日志把全部>24h称记录错误应收缩解释，不改旧CSV以保留实验可复现。\n\n语义审计结论：起止间隔计算通过，实际恢复/道路清除时长未验证。当前API文档存在估计/回填结束时间说明，但无匿名Source映射、回填标志或首次快照，不能推断历史记录身份。仅有条件研究“记录起止间隔”；暂不训练时长模型或改标签。后续先冻结原始正间隔/明确24h封顶目标/旧过滤敏感性；不可用未来真实时长做线上准入，也不可将>24h随意当右删失。\n\n收益是目标和数据风险明确，代价是收缩实用恢复时间承诺；关键puzzle为6h堆积机制、长尾真值、供应商口径及跨期预测增益。2016—2021审计不统计2022/2023测试时长，保护哈希与代码检查通过。\n',encoding='utf-8')
    print('Scope, duration target decision, report and progress complete')

if __name__=='__main__': main()
