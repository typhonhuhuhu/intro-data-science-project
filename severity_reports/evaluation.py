"""Saved-output reports grouped by research stage."""
from pathlib import Path

ROOT_DIRECTORY = Path(__file__).resolve().parent.parent


def calibration():
    """Rebuild the calibration report from saved experiment outputs."""
    import json
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ROOT=ROOT_DIRECTORY
    OUT=ROOT/'Analysis/severity_calibration'
    
    r=pd.read_csv(OUT/'temporal_scores.csv')
    selected=r.loc[r.fold.eq('2021') & r.model.eq('tuned')]
    methods=['raw','temperature','class_bias']
    fig,axes=plt.subplots(1,2,figsize=(12,4.2),layout='constrained')
    colors=['#233B50','#336B87','#C28E54']; groups=['all','source:Source1','source:Source2','source:Source3']
    for i,m in enumerate(methods):
        rows=selected.loc[selected.method.eq(m)].set_index('group')
        axes[0].bar(np.arange(4)+(i-1)*.24,[rows.loc[g,'log_loss'] for g in groups],width=.24,label=m,color=colors[i])
        axes[1].bar(np.arange(2)+(i-1)*.24,[rows.loc['all','class3_recall']*100,rows.loc['all','class4_recall']*100],width=.24,label=m,color=colors[i])
    axes[0].set(xticks=np.arange(4),xticklabels=['All','Source1','Source2','Source3'],ylabel='Log loss (lower is better)',title='Probability loss by source')
    axes[1].set(xticks=np.arange(2),xticklabels=['Grade 3','Grade 4'],ylabel='Recall (%)',title='Classification trade-off')
    for ax in axes:
        ax.spines[['top','right']].set_visible(False); ax.legend(frameon=False,fontsize=8); ax.grid(axis='y',alpha=.15); ax.set_axisbelow(True)
    fig.suptitle('Frozen tuned40 model: calibration H1 2021, evaluation H2 2021',fontsize=12)
    fig.savefig(OUT/'calibration_tradeoffs.png',dpi=170); plt.close(fig)
    delta=pd.read_csv(OUT/'calibration_gains_losses.csv')
    overview=r.loc[r.group.eq('all'),['fold','model','method','n','log_loss','brier','macro_f1','class1_n','class3_recall','class4_recall']]
    text='''

本轮实证结论：
1. 2021校准310638条（1级22条）、后续评估359055条（1级44条），边界剔除109条；2020Q4校准113220条（1级27条）、后续66047条（1级4条），边界剔除675条。1级不足以支持精细校准准确性承诺，较早窗口尤其薄弱。
2. 主力2021H2原始Log loss0.396633/Brier0.232118，温度缩放后0.390017/0.229832；Macro-F1保持0.340652、3级召回0.423674、4级0.062221。较早基线Dec2020 Log loss0.420198→0.405372，提示整体收益在两个窗口出现。不是独立确认或显著性证明。
3. 类别偏置主力Log loss进一步降至0.335667、Brier0.184780，但Macro-F1降至0.263976，3级召回42.37%→6.33%，4级6.22%→0.40%。这是整体概率损失与少数类决策取舍，不能简单宣布更优或算法失败。
4. 全局校准掩盖来源代价：主力温度缩放使Source2的Log loss增加0.020468、Source3增加0.004187；偏置分别增加0.190149、0.089488。较早窗口亦有Source2/3退化。故不自动提升任何校准器，默认接口仍未校准版本；要根据平台目标来源决定可接受收益/损失。
5. 主力H2平均P1原0.000375，温度后0.000056，实际占比0.000123；总体收缩并非各级概率都更准确。所有方法1级TP仍0。温度不能修复原最大概率判断；偏置同样未恢复1级。
6. 主力原模型Log loss0.396633略优于近期校准段等级比例基线0.406514；近期比例Brier0.207689反而优于原模型0.232118，说明不能只用一种指标评价额外信息价值。训练历史比例Log loss0.505360，更差，反映类别构成变化。校准不自动解决来源规则差异。
7. 建议保留原概率为开发参照、温度版为整体概率候选；下一轮优先确认目标平台的来源/时期适用范围、统一预处理，并对来源退化预设验收条件。暂不按本次后续表现反向搜正则/温度参数，不使用测试集继续迭代。正式推广前仍需未参与选择的确认数据。
'''
    with (OUT/'report.txt').open('a',encoding='utf-8') as f: f.write(text)
    section='''

## 2026-12-07 概率诊断与时间分离校准完成

先写入累计尝试/失败复盘，再运行severity_calibration.py、summarize_severity_calibration.py。成果Analysis/severity_calibration：report.txt、raw_diagnostics_month_source.csv、temporal_scores.csv、calibration_gains_losses.csv、reliability_bins.csv、cohorts.json、固定协议与验证、6个校准器及后续概率缓存、calibration_tradeoffs.png。

冻结原设施200轮及主力274轮模型；2021H1校准/H2评估两模型，2020Q4固定200轮模型以Oct-Nov校准/Dec评估作早期对照。校准段end_time<评估起点，核对模型训练/校准/评估base_row无重叠。2021仅使用val集合，按旧规则回流训练的跨界记录不参与校准与评估。非完全独立测试，仍受旧天气模式、实际标签发布时间未知和近似事件匹配局限。

方法固定原概率、单温度T∈[0.1,10]、零和类别偏置（3自由度，L2=0.01不搜索），并比较训练历史比例及校准段近期比例（0.5平滑）。概率按月份/Source诊断，可靠性分箱额外细分低概率段，报告各类AP、实际数、均值偏差、Brier、召回、TP/FP。校准器仅在校准段优化；没有重新训练或接触最终测试集。

'''+overview.to_string(index=False)+'\n'+text+'''
验证：所有优化收敛，温度保持argmax不变，保存校准器重载一致，概率有限且归一，原模型哈希不变、执行代码与协议哈希匹配。默认severity_probability.py未改，校准包标注开发实验，未声明经过独立验证。当前概率API仍输出probability_calibrated=false。图用于展示收益/来源退化与少数类召回取舍。
'''
    progress=ROOT/'进度记录.md'
    if '## 2026-12-07 概率诊断与时间分离校准完成' not in progress.read_text(encoding='utf-8'):
        with progress.open('a',encoding='utf-8') as f: f.write(section)
    print('summary and progress updated')


def feature_comparison():
    """Rebuild the feature_comparison report from saved experiment outputs."""
    import json
    import pandas as pd
    from severity_feature_comparison import OUT, ROOT
    
    verification=json.loads((OUT/'verification.json').read_text())
    assert verification['protected_hashes_unchanged'] and not verification['test_rows_loaded']
    scores=pd.read_csv(OUT/'scores.csv')
    overall=pd.read_csv(OUT/'overall_scores.csv')
    deltas=pd.read_csv(OUT/'feature_deltas.csv')
    intervals=json.loads((OUT/'paired_week_intervals.json').read_text())
    protocol=json.loads((OUT/'protocol.json').read_text())
    inventory=pd.read_csv(OUT/'experiment_inventory.csv')
    columns=['fold','method','n','log_loss','brier','macro_f1','accuracy','class1_tp','class1_fp','class3_recall','class4_recall','class4_fp']
    lines=['等级预测：任务固定与同条件特征对照（2026-12-08）','',
        '本轮完成方案步骤1、2。主任务为来源未知条件下的历史事故报告等级预测，目标和输入输出见 Severity_Task_Scope.txt。',
        '预测目标为历史 Severity=1/2/3/4；不等同伤亡或真实物理影响。缺首次快照，不能声称已验证首次获知时预测。',
        '现有主力是LightGBM，上一轮方案中称CatBoost已纠正。网站手动场景不提供匿名Source选项。',
        '', '本轮主要判断：',
        '1. 天气在有/无设施两条路径、两个开发窗口均降低Log loss和Brier，但加入天气后的三级/四级召回可能下降，不能称各级全面改善。',
        '2. 已有天气时加入设施，两窗Macro-F1增加约0.0061—0.0066，三级召回增加约7.38—7.43个百分点；Log loss小幅降低，Brier反而略升。较早窗口Log loss周区间跨0，设施概率增量不能概括为稳定全面改善。',
        '3. D相对近期比例：2020Q4的Log loss更低、Brier更高；2021两项点估计均更差，其中Log loss差的周区间跨0。特征对照有增量不等于超过强简单基线。',
        '4. 两窗口所有A/B/C/D一级TP均0；2021四级召回约7.82%—10.52%。本轮没有修复稀有等级识别。',
        '5. D的Macro-F1在四组中两窗最高；B的Brier在四组中两窗最低。不能只按单项指标选最终版本；后续需冻结概率与逐类代价的选择规则。',
        '', '一、旧实验复用审查',inventory[['experiment','reuse_decision','limitation']].to_string(index=False),
        '', '完整明细和协议哈希：experiment_inventory.csv。旧设施对照、地理消融、校准、来源门控因样本、参数、窗口或输入不同，不合成统一排行榜。',
        '', '二、公平对照设计',
        'A=时间+地点(含Day/Night，13列)；B=A+天气及缺失标志(28列)；C=A+12设施(25列)；D=B+12设施(40列)。',
        '同一窗口四组使用完全相同训练/评价记录和标签。保留既有天气合格队列，A/C只是去掉天气输入，不能推断其对额外无天气样本的覆盖。',
        '训练起止时间均早于截止，移除与评价相连的疑似事件组；约0.001度位置、连续24小时间隔分组可能错合并/漏关联，不代表真实事件身份。',
        '2020Q4训练1726203/评价179942；2021训练1905582/评价670915。D和比例预测复用严格时序诊断缓存，A/B/C共补6次训练。',
        '全部固定LightGBM274轮、31叶、learning_rate=.05、min_child_samples=300、seed=20261205等原参数，无早停、权重、校准或阈值搜索。',
        '天气与类别词表仅训练期拟合，保留列的值不变。类别索引按子集重新映射。特征抽样=.9，故差值是固定学习流程的特征集增量，不是单独变量的因果效应。',
        '基线：训练多数类(硬预测，概率0按指标实现裁剪)、训练等级比例、训练截止前90天等级比例(各类0.5平滑)。分来源90天比例只作已知来源诊断。',
        '', '三、总体结果', overall[columns].round(6).to_string(index=False),
        '', 'Brier为四类平方误差之和的样本均值，越低越好；Log loss越低越好；Macro-F1不是准确率。多数类硬预测的Log loss高度依赖零概率裁剪，不用于概率版本选择。',
        '', '四、特征增量（candidate-reference，损失负值为改善）',deltas.round(6).to_string(index=False),
        '', '配对日历周块重采样95%区间（500次，开发数据描述，不是独立确认）：']
    for r in intervals:
        lines.append(f"{r['fold']} {r['candidate']}-{r['reference']}: Log loss {r['ll']}; Brier {r['br']}")
    lines += ['', '逐项解读：']
    for cand,ref,label in [('B','A','无设施时加入天气'),('D','C','已有设施时加入天气'),('C','A','无天气时加入设施'),('D','B','已有天气时加入设施')]:
        rows=deltas.loc[deltas.candidate.eq(cand)&deltas.reference.eq(ref)].set_index('fold')
        # D-C is present in intervals, add its exact point estimates directly.
        if len(rows)!=2:
            rows=pd.DataFrame([{ 'fold':fold, **{k:float(overall.loc[overall.fold.eq(fold)&overall.method.eq(cand),k].iloc[0]-overall.loc[overall.fold.eq(fold)&overall.method.eq(ref),k].iloc[0]) for k in ['log_loss','brier','macro_f1']}} for fold in ['2020Q4','2021']]).set_index('fold')
        lines.append(label+'：'+'；'.join(f"{fold} ΔLogloss={r.log_loss:+.6f}, ΔBrier={r.brier:+.6f}, ΔMacro-F1={r.macro_f1:+.6f}" for fold,r in rows.iterrows()))
    lines += ['', '五、逐类表现与来源变化']
    for fold in ['2020Q4','2021']:
        sub=overall.loc[overall.fold.eq(fold)&overall.method.isin(['A','B','C','D'])]
        lines.append(fold+'：')
        for k in [1,2,3,4]:
            lines.append(sub[['method',f'class{k}_n',f'class{k}_precision',f'class{k}_recall',f'class{k}_f1',f'class{k}_tp',f'class{k}_fn',f'class{k}_fp']].round(6).to_string(index=False))
    lines += ['分来源A-D结果（来源只是分组元数据）：',scores.loc[scores.scope.str.startswith('source:')&scores.method.isin(['A','B','C','D']),['fold','method','scope','n','log_loss','brier','macro_f1','class1_tp','class4_recall']].round(6).to_string(index=False),
        '完整逐月、逐来源结果见scores.csv；每种方法混淆矩阵另存。缺类分组的F1仍按四类等权并给缺类0分，AP缺类为空；小样本结果不能作为可靠验收。',
        '', '六、来源已知实验单列']
    source=pd.read_csv(ROOT/'Analysis/severity_source_probability/scores.csv')
    source=source.loc[source.scope.eq('all')&source.method.isin(['raw','global_bias','source_bias','source_prior'])]
    source.to_csv(OUT/'source_known_reference.csv',index=False)
    lines += [source[columns].round(6).to_string(index=False),
        '此表的fold2020Q4实际评价2020年12月，fold2021实际评价2021H2，样本66047/359700；不同于本轮完整Q4/2021，不能横向混排。',
        '来源偏置在较早修正段拟合，来源比例也用该段；与本轮最近90天训练来源比例不是同一基线。',
        '来源修正大幅改善总体损失，但四级召回下降；所有一级TP为0，Source3退化。匿名来源映射和线上可得性未确认，保留为诊断。',
        '', '七、核验与结论边界',
        '重建严格训练/评价队列；评价行ID/标签/疑似组ID逐条一致；原模型和缓存哈希保持；训练/评价编码抽查各50条一致；比例基线逐条一致；新模型保存重载及原始记录编码预测一致；所有概率有限且和为1。',
        'A/B/C/D完全不使用Source列；位置、天气等仍可能代理来源，去掉来源列不代表来源不变性。相同队列使特征比较公平，但天气质量筛选本身造成适用范围限制。',
        '2020Q4、2021均已反复用于开发，274轮曾在2020Q4选定；本轮只补固定预算对照，单种子结果不证明算法最优，也不是部署验收。',
        '保留2022/2023最终测试未读取或预测；本轮没有替换默认接口。下一步（方案步骤3）固定修正/门控/评价的独立时间段和选择规则，再考虑最终测试。',
        '', '复现与文件',
        'python -u severity_feature_comparison.py（完成后拒绝覆盖；仅允许同协议中断续跑）',
        'python -m severity_reports feature_comparison',
        'protocol.json:训练前协议与输入哈希；overall_scores.csv/scores.csv:完整指标；feature_deltas.csv:点估计增量；paired_week_intervals.json:区间；fit_times.csv:耗时；verification.json:核验。',
        'A/B/C研究包包含full_inputs、weather、columns、model；须先按完整编码器编码后选columns，其用途为本轮离线对照，不是已替换的SeverityRuntime服务包。D使用原severity_diagnostic12模型。']
    (OUT/'report.txt').write_text('\n'.join(lines),encoding='utf-8')
    print(overall[columns].round(6).to_string(index=False))


def separated_evaluation():
    """Rebuild the separated_evaluation report from saved experiment outputs."""
    import json
    import numpy as np
    import pandas as pd
    from sklearn.metrics import confusion_matrix, log_loss
    from severity_separated_evaluation import OUT, CANDIDATES, BASELINES
    
    verification=json.loads((OUT/'verification.json').read_text())
    assert verification['selection_locked_before_evaluation_scoring'] and not verification['test_rows_loaded']
    outcomes=json.loads((OUT/'outcomes.json').read_text())
    cohorts=json.loads((OUT/'cohort_audit.json').read_text())
    parameters=json.loads((OUT/'calibration_parameters.json').read_text())
    intervals=json.loads((OUT/'paired_week_intervals.json').read_text())
    scores=pd.read_csv(OUT/'scores.csv')
    overall=scores.loc[scores.scope.eq('all')]
    cols=['fold','role','method','n','log_loss','brier','macro_f1','accuracy','class1_tp','class1_fp','class3_recall','class4_recall','class4_fp']
    # Replay saved evaluation arrays, independently checking reported metrics.
    for r in outcomes:
        fold=r['fold'];z=np.load(OUT/f'{fold}_evaluation.npz');y=z['true']
        for name in CANDIDATES+BASELINES:
            p=z[name];c=confusion_matrix(y,p.argmax(1)+1,labels=[1,2,3,4])
            row=overall.loc[overall.fold.eq(fold)&overall.role.eq('evaluation')&overall.method.eq(name)].iloc[0]
            assert c.sum()==row['n']
            np.testing.assert_allclose([log_loss(y,p,labels=[1,2,3,4]),np.trace(c)/c.sum()], [row.log_loss,row.accuracy],atol=1e-13)
            for j in range(4):
                assert c[j,j]==row[f'class{j+1}_tp']
                assert c[j].sum()-c[j,j]==row[f'class{j+1}_fn']
                assert c[:,j].sum()-c[j,j]==row[f'class{j+1}_fp']
            pd.DataFrame(c,index=[1,2,3,4],columns=[1,2,3,4]).to_csv(OUT/f'{fold}_{name}_confusion.csv')
    lines=['等级预测步骤3：分段修正、选模与后续开发评价（2026-12-08）','',
        '结论：本轮已完成训练/修正拟合/规则选择/后续评价分段，执行了训练前冻结的候选、保护和排序规则。',
        '本轮为来源未知主任务，B/D原版及全局温度缩放共4候选。推理不需要Source，分来源检查仅离线否决整个修正版。',
        '协议先于本轮拟合和评分写入；每窗选择快照先于该窗后续评价评分写入，评价后哈希不变。默认接口保留。',
        '这些时期此前已被反复查看，分段不能使旧数据重新成为独立确认。2022—2023最终测试未读取或预测。',
        '', '一、分段及排除记录']
    for c in cohorts:
        lines += [c['fold']+'：',json.dumps(c,ensure_ascii=False,indent=2)]
    lines += ['评价成员仅按开始时间，不使用真实持续时间筛选。跨段关联采用既有近似事件组，存在错合并/漏关联；结束时间仅代理标签已知，不证明首次报告可用。',
        '', '二、固定规则',
        '完整中文协议见根目录Severity_Evaluation_Plan.txt，机读协议见protocol.json。',
        '2020：模型训练<10月，10月拟合T，11月选择，12月评价；2021：模型训练<1月，上半年拟合T，Q3选择，Q4评价。',
        '温度候选必须保持自身原版逐条argmax，总体及n>=200来源的Logloss/Brier均不退化；小来源和稀有类标记不足。',
        '增量候选还必须在选择段对训练比例、训练前90天比例、修正段比例和修正段后90天比例的两种损失均不退化。',
        '排序按Logloss、Brier、特征数、原版优先、名称。无合格候选则明确increment_candidate=null，仅锁定研究参照。',
        '后续评价不改变选择；两窗均通过点估计与描述区间要求才允许继续确认增量。这是保守研究筛查，不是使用方商定业务阈值。',
        '本轮两窗都锁定B_raw为研究参照，均无增量候选通过全部基线筛查。B/D温度版本均因选择段Source2退化而未通过保护；即使后续评价总体概率指标更好，也不据此反向启用。',
        '', '三、温度参数',json.dumps(parameters,ensure_ascii=False,indent=2),
        '', '四、选择锁及原因']
    for r in outcomes:
        lock=json.loads((OUT/f"{r['fold']}_selection_lock.json").read_text())
        lines += [r['fold']+'：',json.dumps(r,ensure_ascii=False,indent=2)]
        for name,g in lock['gate_results'].items():
            failed=[s['source'] for s in g['source_checks'] if s['assessed'] and not s['passed']]
            insufficient=[s['source'] for s in g['source_checks'] if not s['assessed']]
            lines.append(f"{name}:自身保护={g['correction_pass']},基线筛查={g['baseline_pass']},来源退化={failed},未充分评估来源={insufficient}")
    lines += ['', '五、同一选择段与评价段总体结果（评价段不能用于重排选择）',overall[cols].round(6).to_string(index=False),
        '', '六、锁定参照后续评价的配对周块95%区间（candidate-reference）']
    for r in intervals:
        lines.append(f"{r['fold']} {r['candidate']} - {r['reference']}: LL={r['ll']}, Brier={r['br']}")
    lines += ['区间来自500次日历周块重采样；较早窗仅一个月，块数少。多组结果为开发描述，非独立显著性或上线验收。',
        '', '七、锁定研究参照的逐类表现']
    for r in outcomes:
        row=overall.loc[overall.fold.eq(r['fold'])&overall.role.eq('evaluation')&overall.method.eq(r['research_reference'])].iloc[0]
        lines.append(f"{r['fold']} {r['research_reference']}：")
        for k in range(1,5):
            lines.append(f"等级{k}: n={row[f'class{k}_n']}, precision={row[f'class{k}_precision']:.6f}, recall={row[f'class{k}_recall']:.6f}, F1={row[f'class{k}_f1']:.6f}, TP={row[f'class{k}_tp']}, FN={row[f'class{k}_fn']}, FP={row[f'class{k}_fp']}")
    lines += ['', '八、下一步边界',
        '每窗研究参照是按较早选择段锁定的流程输出，不自动成为最终网站模型；详见outcomes.json中的增量筛查与reference_only标记。',
        '若没有预选增量候选通过全部要求，应保留无稳定增量的结论。步骤4可决定保留哪个研究参照及展示方式，不因后续评价好看而更换本轮锁定选择。',
        '最终测试需在步骤4固定一套方案及哈希后再执行；不根据2022/2023结果重选或重校准。同一冻结方案分别报告两个年份及合并指标。',
        '稀有等级与来源适用性尚未验收，任何研究参照均research_only，概率不能直接称为可靠事故预警。',
        '', '九、核验与复现',json.dumps(verification,ensure_ascii=False,indent=2),
        '5项行为测试覆盖时间边界和组隔离、排序并列、无增量候选、来源局部退化、argmax变化拒绝。',
        '执行：python -u severity_separated_evaluation.py（完成目录拒绝覆盖）；python -m severity_reports separated_evaluation。',
        '角色清单不含等级；完整分来源/月指标见scores.csv；选择快照、输入/代码哈希、校准器及后续预测均已保存。',
        '独立重放16组后续预测：Logloss/准确率与逐类TP/FN/FP均与表格一致；16份混淆矩阵已导出。']
    (OUT/'report.txt').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(outcomes,ensure_ascii=False,indent=2))
    print(overall.loc[overall.role.eq('evaluation'),cols].round(6).to_string(index=False))


def runtime():
    """Rebuild the runtime report from saved experiment outputs."""
    import json
    from pathlib import Path
    import pandas as pd
    from severity_runtime import ROOT,WEATHER,LIMITS
    from severity_stage234 import FACILITIES
    OUT=ROOT/'Analysis/severity_runtime'
    
    r=pd.read_csv(OUT/'development_comparison.csv'); original=r.loc[r.model.eq('original_tuned')].set_index('source')
    rows=[]
    for _,row in r.loc[r.model.eq('runtime_frozen_region_v1')].iterrows():
        ref=original.loc[row.source]
        changes={m:row[m]-ref[m] for m in ['log_loss','brier','macro_f1','class3_recall','class4_recall']}
        # Conservative development screening, not user-agreed operational utility thresholds.
        tested=['log_loss','brier','macro_f1']+[f'class{k}_recall' for k in [3,4] if row[f'class{k}_n']>0]
        pass_metrics={m:changes[m]<=0 if m in ['log_loss','brier'] else changes[m]>=0 for m in tested}
        rows.append({'source':row.source,'n':int(row.n),'class1_n':int(row.class1_n),'class1_tp':int(row.class1_tp),
          **{'delta_'+k:v for k,v in changes.items()},'observed_no_regression_screen_passed':all(pass_metrics.values()),
          'regressed_metrics':','.join(k for k,v in pass_metrics.items() if not v),'operational_acceptance':'pending_target_source_and_independent_confirmation'})
    pd.DataFrame(rows).to_csv(OUT/'source_acceptance_screen.csv',index=False)
    policy={'scope':'conditional_on_reported_accident;historical2016to2021mixed_anonymous_sources','production_accepted':False,
       'source_name_mapping_verified':False,'target_platform_source':'not specified;manual scenario inputs are not a traffic report provider',
       'technical_gates':'frozen input handling, row-independent fill, raw/offline parity, error rejection and HTTP contract verified',
       'development_screen':'No observed regression in logloss/Brier/MacroF1 and supported grade3/4 recall vs original same cohort; conservative diagnostic only, not negotiated tolerance or statistical significance',
       'confirmation_gates':'Define target source/region/time and acceptable precision/recall/probability losses first; use untouched later data; document support for each grade; limited support cannot pass by absence of failures',
       'unsupported_claims':['injury/fatality prediction','accident occurrence probability','grade1 reliable discrimination','calibrated true-frequency guarantee','nationwide or new-provider generalization']}
    (OUT/'scope_policy.json').write_text(json.dumps(policy,ensure_ascii=False,indent=2),encoding='utf-8')
    schema={'timestamps':['start_time','weather_timestamp'],'timezone':'IANA zone;ISO offsets accepted;naive ambiguous DST times rejected',
      'location':['start_lat','start_lng','state','county','city','zipcode'],'daylight':'sunrise_sunset=Day|Night',
      'weather_si':LIMITS,'weather_text':['weather_condition','wind_direction'],'facility_observed_integer_0_1':FACILITIES,
      'weather_window_minutes':[0,30],'max_missing_weather_fields':1,'max_records':100,'unknown_facility':'rejected',
      'median_reference':'training-only frozen county/state by month;no cross-request values','category_fallback':'Unknown and frozen model vocabulary pooling;unseen categories returned in response',
      'probability_classes':['1','2','3','4'],'probability_calibrated':False}
    (OUT/'input_contract.json').write_text(json.dumps(schema,ensure_ascii=False,indent=2),encoding='utf-8')
    note='''统一离线/在线候选与本地研究服务（2026-12-07）

已完成：统一天气预处理、同一特征编码和274轮模型包、本地JSON CLI与HTTP入口、输入/错误校验、分来源开发筛查及版本追踪。没有发布公网或接入真实天气/地图/道路设施供应商。服务测试完成后已关闭，不在后台常驻。

为什么单独训练候选：原WeatherImputer.transform会借同一批其他观测，单条请求可能不同。runtime_frozen_region_v1只用训练拟合的地区月份中位数补单项数值缺失，类别缺失填Unknown；不借其他请求/当前批记录，保留训练原缺失标记。没有将新填补器无验证地装到原模型前面，而是同40字段词表、相同训练/验证ID、274轮配置重训一个独立候选。与原版的差异是天气填补策略（未知类别同样经原词表池化），非新增现场信息。

比较结果：完整2021验证原主力Macro-F1=0.350095/Log loss=0.429009；新候选0.349911/0.428362。1级TP均0，误报1003→993；新候选3级召回49.62%→49.38%、4级8.11%→8.02%。Source2/3的Log loss略升，均未通过保守的“观察值不退化”筛查；此筛查没有置信区间或业务容差，不等于完成正式验收。沿用既有跨截止回流训练约定和已反复查看的2021验证，属于回顾开发比较，不能称严格历史部署评估。详见development_comparison.csv、source_acceptance_screen.csv。

范围与决策：当前是历史混合报告来源、以发生事故为前提的交通影响预测。Source1/2/3品牌映射未证实，不能称为Bing或MapQuest专用模型，也不能把网站手动输入视为某个Source。原severity_probability.py及默认模型不替换；本候选独立提供。当前不采用全局校准，因为此前Source2/3退化。输出probability_calibrated=false、status=research_only及来源验收未通过标志。

运行（项目根目录）：
python severity_runtime.py --input Analysis/severity_runtime/request_example.json --output prediction_new.json
python severity_local_service.py --port 8765
GET http://127.0.0.1:8765/health
POST http://127.0.0.1:8765/predict  Content-Type:application/json
请求体为request_example.json的{"records":[...]}，输出示例response_example.json。HTTP只绑定本机127.0.0.1；Ctrl+C关闭。Python直接调用：SeverityRuntime().predict(records)。

输入契约：input_contract.json。气温摄氏、气压hPa、能见度km、风速km/h、湿度百分数。需要地点/州县城市/五位或ZIP+4邮编、IANA时区、昼夜、12个已知设施0/1及七项天气值。天气时间必须在事故前0—30分钟，最多一个天气字段null；设施null不默认为0。UTC或带偏移时间转换到指定当地时区，日光节约时间含糊的无偏移时间拒绝。区域/月份查不到数值统计时回退训练全局中位数；未知文字类别回退词表池化并返回提示，不代表通过覆盖验收。
州代码仅作格式检查；未进行地理编码、经纬度与州县/时区的一致性核验；数字坐标边界检查不是全国有效覆盖证明。调用方仍须从可靠位置服务获得正确地点、时区、设施和天气。拒绝未知设施的当前接口不能保证任意用户地点均可预测。

验收路径：先明确接入平台的实际字段供应商、目标地区与时期；预设每来源/等级可接受的概率损失和召回取舍，再用未用于选择的后续数据确认。当前开发对比不使用最终测试；缺少明确适用范围和预设条件时不提前消耗最终测试集。

验证：30条真实准备记录离线缓存→新天气处理→原始JSON接口一致；单条/批量/排列/单项缺失填补一致；UTC/本地时间等价；字段缺失、未来天气、越界数值与未知设施拒绝；标签/结束时刻/来源等无关输入不影响结果；CLI和HTTP健康/预测/400检查通过。温度版校准未接入。原始构建代码快照与运行时诊断包装修正的哈希说明保留protocol.json中。
'''
    (OUT/'README.txt').write_text(note,encoding='utf-8')
    progress=ROOT/'进度记录.md'
    section='''

## 2026-12-07 统一预处理、分来源开发验收与本地预测服务

按用户授权继续平台路径。发现原天气transform依赖当前批其他观测，建立单独候选runtime_frozen_region_v1：只用训练期冻结的地区/月份统计填补最多一个天气缺失，类别填Unknown，不借当前批或其他请求。保留原40字段词表、全部1907547训练与669802验证ID、主力274轮配置；新策略重训，不将旧模型和新预处理强行拼接。项目真实天气/地图/设施供应商尚未接入，来源适用范围仍为混合匿名历史报告，未自行指认Source品牌。

模型包Analysis/severity_runtime/runtime.joblib包含冻结天气统计、输入编码与模型；入口severity_runtime.py（JSON CLI/Python）、severity_local_service.py（仅127.0.0.1的HTTP研究接口）。输入单位、IANA时间、天气先后、七项天气最多一项缺失、真实设施0/1、邮编等校验已实现，返回四级概率、未知类别/填补信息和research_only/未校准/来源未验收标志。实际位置与行政区/时区核验及动态天气获取仍需外部适配器，数字范围检查不是覆盖证明。

验证完整2021：原主力Macro-F1 0.350095、Log loss0.429009，新候选0.349911、0.428362；1级正确仍0，误报1003→993；3/4级召回略降。按相同验证来源比较，Source2/3概率损失略升。source_acceptance_screen.csv采用保守“不观察到相对原版退化”的开发筛查，非用户商定业务阈值或统计显著性验收；全部来源正式接入仍待明确目标与独立确认。不替换原severity_probability.py默认模型，不在新候选上沿用之前已观察退化的全局校准器，测试集未使用。

30条真实记录离线/在线概率一致，批次排列及单条/批量/单项缺失处理一致，UTC时间等价，9种无效输入被拒绝；CLI与实际本地HTTP健康/预测/400检查通过，测试服务已关闭。本地socket在默认沙箱受限，经自动批准的本机访问提权完成核验。修复了SubsetInputs包装下读取词表的诊断属性访问，模型与填补转换未变；构建快照及修正哈希独立记录。成果README.txt、request_example.json/response_example.json、input_contract.json、scope_policy.json、development_comparison.csv、source_acceptance_screen.csv、verification.json及协议。
'''
    if '## 2026-12-07 统一预处理、分来源开发验收与本地预测服务' not in progress.read_text(encoding='utf-8'):
        with progress.open('a',encoding='utf-8') as out: out.write(section)
    print('Documentation and source screens ready')


