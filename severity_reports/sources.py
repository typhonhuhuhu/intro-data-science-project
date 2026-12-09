"""Saved-output reports grouped by research stage."""
from pathlib import Path

ROOT_DIRECTORY = Path(__file__).resolve().parent.parent


def source_audit():
    """Rebuild the source_audit report from saved experiment outputs."""
    import json
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import joblib
    from severity_stage234 import sha256
    ROOT=ROOT_DIRECTORY
    OUT=ROOT/'Analysis/severity_source_audit'
    
    a=json.loads((OUT/'audit_verification.json').read_text())
    fuzzy=json.loads((OUT/'fuzzy_summary.json').read_text())
    chain=pd.read_csv(OUT/'chain_by_source_severity.csv')
    for n,d in [('clean','raw'),('weather_0_30','clean'),('task_expected','weather_0_30')]: chain[n+'_retention_pct']=100*chain[n]/chain[d]
    chain.to_csv(OUT/'chain_retention_summary.csv',index=False)
    month=pd.read_csv(OUT/'chain_by_month_source_severity.csv')
    rates=[]
    for stage in ['raw','clean','weather_0_30','task_expected']:
        table=month.pivot_table(index=['month','source'],columns='severity',values=stage,aggfunc='sum',fill_value=0)
        table['total']=table.sum(axis=1); table['class1_pct']=table.get(1,0)/table.total*100
        rates.append(table.reset_index().assign(stage=stage))
    pd.concat(rates).to_csv(OUT/'monthly_class1_rates.csv',index=False)
    r=pd.read_csv(OUT/'source_control_results.csv'); r['class1_ap_lift']=r.class1_ap/r.class1_prevalence.replace(0,np.nan)
    r.to_csv(OUT/'source_control_results_with_lift.csv',index=False)
    changes=[]
    for _,row in r.loc[r.train_source.ne('mixed')].iterrows():
        base=r.loc[r.fold.eq(row['fold']) & r.train_source.eq('mixed') & r.validation_source.eq(row.validation_source)].iloc[0]
        item={'fold':row['fold'],'train_source':row.train_source,'validation_source':row.validation_source,'class1_n':row.class1_n}
        for m in ['macro_f1','log_loss','class1_tp','class1_fp','class1_ap','class3_recall','class4_recall']: item['delta_'+m]=row[m]-base[m]
        changes.append(item)
    pd.DataFrame(changes).to_csv(OUT/'source_control_deltas.csv',index=False)
    duplicates=pd.read_csv(OUT/'exact_duplicate_label_matrix.csv')
    matrices=duplicates.groupby(['severity','survivor_severity']).n.sum().unstack(fill_value=0)
    matrices.to_csv(OUT/'removed_to_survivor_matrix.csv')
    lines=['来源与清洗链路审计（2026-12-07）','', '一、边界与结论解释',
      '诊断标签限定开始时间至2021；2022/2023仅参与原始/清洗全表总行数计数，不作分级分析、选模或预测。',
      'Source1/2/3提供商映射仍未核实。跨来源等级差异不是错标证明；空间时间相近不是同事件证明。',
      '所有原始标签、清洗数据和已有基线保持原文件。新模型不登记为正式基线。','',
      '二、逐条审计核验',json.dumps(a,ensure_ascii=False,indent=2),'',
      '来源×等级链路统计及阶段保留率：',chain.to_string(index=False),'',
      '精确事件键被删除记录的原标签→首条保留标签矩阵：',matrices.to_string(),'',
      '这是同秒、六位小数坐标事件键内的不同报告，不等同人工确认的同一事故；清洗按输入顺序保留首条，可能形成标签选择偏差。',
      '辅助抽查82对冲突上下文（exact_conflict_review_pairs.csv及exact_conflict_context.csv）：Source1有同时间位置2/4级记录，文本分别为Accident/Open与Road closed，结束时间亦不同。例如A-3456869与A-3456867、A-3463099与A-3463085。支持存在事件状态或报告版本差异的可能，不证明标签随机错误；CSV顺序不能当作更新时间。',
      '23875条分歧涉及21441个不同保留ID，其中23498条来自Source1、364条Source2、13条Source3；涉及任一端为1级的仅37条。因此去重的2/4级分歧重要，但不能单独解释1级失效。',
      '逐条已校验保留记录Severity未改变、所有历史删除记录能在清洗表找到精确键保留项；天气窗口和缺失过滤预期成员与原行级trace一致。','',
      '三、标签一致性候选与人工工作',json.dumps(fuzzy,ensure_ascii=False,indent=2),
      'blind_review_A.csv、blind_review_B.csv为两位审核者独立填写；review_key.csv仅由组织者保管。随机化采用ID哈希优先级的分层抽样，非总体比例样本。',
      '先判断证据是否足够，再给等级或等级范围；允许无法判断。原Description可能包含后续更新，只作历史审计，不作初始预测输入。',
      '首轮隐藏原等级和Source，降低锚定；完成后揭示来源检查口径。没有统一标注规则时不强制四级重标。',
      'fuzzy_class1_candidates.csv需结合fuzzy_candidate_context.csv检查同道路、方向与文本，确认前不能计算为真实标签冲突率。',
      '人工未填写前，不计算虚构一致率或Kappa，不将模型分歧当作错标。','',
      '四、固定配置来源对照',
      '两个窗口：既有内部2020Q4严格截止窗口，以及既有2021回顾验证。每窗固定原40字段200轮LightGBM、同一种子、不加权、不调参。',
      '分别训练混合、Source1、Source2、Source3、去Source1。2021混合参照直接重用原设施基线；其余9个新拟合。',
      '每窗保持相同冻结的词表/天气处理以隔离训练样本来源构成；词表和天气统计使用整个训练窗口，因此并非完全独立的单来源端到端系统。',
      '内部与完整窗口天气处理模式不同、完整数据保留跨边界归训练约定；跨窗结果不解释为纯时间因果效应。',
      '固定四级Macro-F1含零支持类别；必须同时看每个验证来源的样本数、1级数量及AP相对占比的lift。',
      r[['fold','train_source','validation_source','train_n','train_class1','class1_n','macro_f1','log_loss','class1_tp','class1_fp','class1_ap','class1_ap_lift','class3_recall','class4_recall']].to_string(index=False),'',
      '收益/损失：source_control_deltas.csv的差值均针对相同时间窗口与相同验证来源的mixed，不比较各模型各自来源上的原始分数。',
      '分来源同时改变样本量、地域覆盖、类别比例，结果只是来源训练构成敏感性，不足以单独证明标签噪声因果；未做等样本量匹配或多种子显著性检验。','',
      '五、后续判断原则',
      '若来源内仍弱且AP接近占比：继续核查信息不足与等级边界；若来源内明显改善而跨来源失败：重点补目标来源数据及核对映射。',
      '若去重删除大量相冲突报告：先保留事件组和多份原标签供核查，未来采用事件分组切分，避免直接以多数票或模型预测改标签。缺少lastModified/首次报告快照时，无法确定初始、峰值或最终等级，应明确现目标是保留报告等级。',
      '三分类/分层是后续独立方案；需先将原四分类预测映射到相同目标作公平比较。当前不合并标签。']
    (OUT/'report.txt').write_text('\n'.join(lines),encoding='utf-8')
    checks={'audit_code_matches_protocol':sha256(ROOT/'severity_source_audit.py')==json.loads((OUT/'protocol.json').read_text())['code_sha256'],
      'original_facility_model_sha256':sha256(ROOT/'Analysis/severity_facilities/lightgbm_full_none_facilities.joblib'),
      'original_base_model_sha256':sha256(ROOT/'Analysis/severity_class1/lightgbm_full_none.joblib'),
      'control_metric_rows':len(r),'human_review_pending':True}
    assert checks['audit_code_matches_protocol']
    assert checks['original_facility_model_sha256']=='562241838f5d41babf69c8be1989c43d4460b1a05cf8cb07f2dd5868659ddd92'
    assert checks['original_base_model_sha256']=='7e751796ede969d5dbf11864ae249c48af621288e40138fe7302ffbb2002eb04'
    for path in OUT.glob('*_validation.npz'):
        v=np.load(path); p=v['probabilities']; assert np.isfinite(p).all() and np.allclose(p.sum(axis=1),1)
        fold=path.name.split('_')[0]
        bundle=OUT/(path.name.removesuffix('_validation.npz')+'.joblib')
        if bundle.exists():
            pack=joblib.load(bundle)
            cache=ROOT/('Analysis/severity_priority123/inner_val_features.npy' if fold=='2020Q4' else 'Analysis/severity_facilities/val_features.npy')
            x=np.load(cache,mmap_mode='r'); ix=np.linspace(0,len(p)-1,20,dtype=int)
            pp=pack['model'].predict_proba(pd.DataFrame(x[ix],columns=pack['inputs'].columns))
            aligned=np.zeros((len(ix),4)); aligned[:,pack['model'].classes_.astype(int)-1]=pp
            assert np.allclose(aligned,p[ix],atol=1e-12)
            del pack,x
    checks['reloaded_model_cached_feature_parity']='20 validation rows per new model; preprocessing inherited from previously verified cache'
    (OUT/'verification.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
    print('REPORT READY',flush=True)


def source_probability():
    """Rebuild the source_probability report from saved experiment outputs."""
    import json
    import pandas as pd
    from severity_source_probability import OUT,ROOT
    def table(df):
        rows=[df.columns.tolist(),['---']*len(df.columns),*df.itertuples(index=False,name=None)]
        return '\n'.join('| '+' | '.join(str(v).replace('|','/') for v in row)+' |' for row in rows)
    
    verify=json.loads((OUT/'verification.json').read_text())
    assert verify['protected_hashes_unchanged'] and verify['no_test_loaded'] and verify['code_hash_matches']
    assert all(all(c[k] for k in ['group_and_row_disjoint','reload_batch_and_unknown_source_fallback','finite_normalized']) for c in verify['checks'])
    s=pd.read_csv(OUT/'scores.csv'); allrows=s.loc[s.scope.eq('all')]
    fields=['fold','method','n','log_loss','brier','macro_f1','class1_tp','class1_fp','class3_recall','class4_recall']
    deltas=[]; screens=[]
    for (fold,scope),g in s.groupby(['fold','scope']):
        ref=g.loc[g.method.eq('raw')].iloc[0]
        for _,r in g.loc[~g.method.eq('raw')].iterrows():
            d={k:r[k]-ref[k] for k in ['log_loss','brier','macro_f1','class1_ap','class3_recall','class4_recall']}
            deltas.append({'fold':fold,'scope':scope,'method':r.method,**d})
    for (fold,method),g in s.loc[s.method.ne('raw')].groupby(['fold','method']):
        checks={}
        for _,r in g.loc[g.scope.isin(['all','source1','source2','source3'])].iterrows():
            ref=s.loc[s.fold.eq(fold)&s.method.eq('raw')&s.scope.eq(r.scope)].iloc[0]
            checks[r.scope]=bool(r.log_loss<=ref.log_loss and r.brier<=ref.brier and r.macro_f1>=ref.macro_f1 and (ref.class3_n==0 or r.class3_recall>=ref.class3_recall) and (ref.class4_n==0 or r.class4_recall>=ref.class4_recall))
        screens.append({'fold':fold,'method':method,'all_scopes_no_observed_regression':all(checks.values()),**checks})
    pd.DataFrame(deltas).to_csv(OUT/'deltas_vs_raw.csv',index=False)
    pd.DataFrame(screens).to_csv(OUT/'development_screen.csv',index=False)
    puzzles=[
      {'puzzle':'来源修正提升是否来自可迁移事故信息？','evidence':'2021H2总体Logloss0.398143→0.211376，Source1约占70%；Source2也0.490911→0.466337，但Source3退化0.326949→0.360848。','interpretation':'既有来源构成收益，也有Source2条件概率收益；不能把整体改善归为更准确的统一物理事故等级。','next':'先确定平台真实供应商与等级口径；按目标来源独立确认。'},
      {'puzzle':'为何概率指标改善，四级却几乎不再被选中？','evidence':'来源修正四级正确327→8，召回5.56%→0.136%；平均P4由2.95%降至0.952%，真实1.636%；P4 AP也0.0892→0.0741。','interpretation':'当前均值概率修正压低少数类，概率损失与最大概率决策目标有冲突，且不只是阈值变化，排序也退化。','next':'有明确代价/警报预算后独立拟合决策规则；概率修正需加分来源与四级保护约束，不直接推广。'},
      {'puzzle':'一级AP略升是否表示一级已可识别？','evidence':'2021H2来源修正AP lift约1.42，Source2内仅1.04；所有方法一级TP均0，修正后一级前1000名仍0命中，前5000名1条。','interpretation':'部分AP改善可能只是来源排序；44条真一级不足以稳定确认；纯来源比例的AP较高也没有来源内个体排序。','next':'补目标来源近期一级/二级及可复现规则，不能仅凭总体AP挑选版本。'},
      {'puzzle':'如果线上不知道Source，来源条件修正还能用吗？','evidence':'程序对未知来源回退全局偏置，但全局偏置H2三级召回42.46%→6.22%，四级5.56%→0.34%。','interpretation':'代码可回退不代表业务可接受；手动场景不能自然映射为匿名Source。','next':'来源未知的路径继续保留原版研究输出；不得从原标签或预测推断来源。'},
      {'puzzle':'来源偏差、时期变化和标签定义变化如何区分？','evidence':'训练一级集中Source1且多数在2020年；同来源县月匹配仍失效；历史报告缺首次快照和可靠更新时间链。','interpretation':'当前对照支持迁移问题，但不能唯一确定成因，也不能据此批量改标。','next':'需要供应商版本说明、首次报告快照、明确的等级时间目标；最终测试只能确认冻结方案表现，不能补足标签语义。'}]
    (OUT/'puzzles.json').write_text(json.dumps(puzzles,ensure_ascii=False,indent=2),encoding='utf-8')
    cohort=json.loads((OUT/'cohorts.json').read_text(encoding='utf-8')); readiness=json.loads((OUT/'data_readiness.json').read_text(encoding='utf-8'))
    report='''来源条件概率修正与固定混合实验（2026-12-07）

已完成三步：
1. 在严格时间/事件候选组隔离模型上，比较全局类别偏置与向全局收缩的来源类别偏置。
2. 比较修正段来源比例及固定25%/50%比例混合，拆分总体、来源、月份和等级的收益/代价。
3. 完成平台目标、真实来源、初始快照、现场字段及在线适配的数据准备度清单，明确puzzle与下一步证据。

协议：较早2020年10—11月拟合→12月评估；2021上半年拟合→下半年评估。修正记录end早于评估起点，并剔除出现在评估中的候选事件组。上游模型、天气、词表均冻结。新修正只读严格模型的开发预测；不接触最终测试。
来源偏置每来源3个零和自由参数，L2=0.01，样本至少200；以n/(n+5000)向全局偏置收缩。来源比例以5000个全局伪样本收缩；混合权重固定0.25/0.50，未搜索或据后续效果选权重。2020修正段Source3仅21条，使用全局偏置回退。未知来源同样回退全局，但无上线验收。
'''+json.dumps(cohort,ensure_ascii=False,indent=2)+'\n\n相同评估人群比较（本轮H2/Dec，不能与旧全年度分数直接比较）：\n'+allrows[fields].to_string(index=False)+'''

主要收益：来源收缩修正两窗总体Logloss/Brier/Macro-F1均改善；2021H2三级召回42.46%→50.34%。相较修正段来源比例，来源偏置仍提供额外概率信息（2021H2 Logloss0.275160→0.211376）。
主要代价：2021H2四级召回5.56%→0.136%（327→8），较早窗口8.94%→0；Source3概率和决策退化。所有一级TP仍0。固定25%混合虽改善总体概率损失，但三级/四级召回均下降；50%代价更大。没有版本通过本轮保守开发筛查。
筛查要求总体及有支持的各来源Logloss/Brier/Macro-F1、三级四级召回均不观察到退化，见development_screen.csv。该筛查仅用于暴露权衡，不等同约定业务容差、独立统计检验或上线标准。

一级AP与TopK：见scores.csv、class1_topk.csv。来源内AP应相对该来源占比比较；来源比例在来源内给出相同分数，其TopK受并列顺序影响，不能解释为个体识别能力或宣称高排名稳定。来源偏置的多类归一可能改变某一级的排序，不能当作只移动阈值。

不确定性：两个后续时期此前均被开发查看。按周配对500次重采样区间只描述当前数据，不是独立确认；四级/一级、Source3支持少时尤其不稳定。没有根据本次效果反向搜正则、收缩强度或混合权重。所有结果不能确立来源差异的因果解释或错标比例。

待解问题与建议证据：
'''
    for p in puzzles: report+='\n'+p['puzzle']+'\n证据：'+p['evidence']+'\n解释：'+p['interpretation']+'\n下一步：'+p['next']+'\n'
    report+='\n数据/平台准备度：\n'+json.dumps(readiness,ensure_ascii=False,indent=2)+'''

结论：暂不替换默认概率API与runtime，不把新增来源条件模型描述成已经解决一级问题。首先固定平台目标和来源可用性；后续可在训练/修正段设计保留四级能力的受约束概率/决策方案，然后在独立数据验证。需要新增供应商或现场信息时，先有字段可用时间证据。
验证：训练模型哈希保持；修正/评估base_row与候选事件组互斥；概率有限归一；修正器保存重载、单条/批量一致、未知来源回退一致通过；没有启动服务或改原数据。
'''
    (OUT/'report.txt').write_text(report,encoding='utf-8')
    progress=ROOT/'进度记录.md'; text=progress.read_text(encoding='utf-8'); heading='## 2026-12-07 来源条件概率修正、混合对照与平台数据准备度'
    if heading not in text:
        entry='\n\n'+heading+'\n\n完成severity_source_probability.py及汇总，详见Analysis/severity_source_probability/report.txt、protocol.json、scores.csv、deltas_vs_raw.csv、development_screen.csv、puzzles.json、data_readiness.json与配对周区间。先写入启动复盘后再实验。\n\n'+table(allrows[fields])+'\n\n来源修正L2=.01，收缩n/(n+5000)，来源至少200，比例伪样本5000；混合25%/50%固定不搜索。严格模型冻结；2020Oct-Nov修正→Dec，2021H1修正→H2，end早于评估截止且移除跨段候选事件组。\n\n来源偏置两窗总体概率与Macro-F1改善，但2021H2四级正确327→8、Source3退化；所有一级TP0。混合也牺牲三级四级召回。没有版本通过保守不观察到退化筛查，不替换默认模型。Source身份未核实、平台来源可用性与标签时点待明确；未知来源代码回退不代表业务接受。一级AP部分改善可能来自来源排序，来源内提升微弱，比例TopK有并列顺序影响。\n\n'
        for p in puzzles: entry+='- Puzzle：'+p['puzzle']+' '+p['evidence']+' 下一步：'+p['next']+'\n'
        entry+='\n两个后续时期仍是已查看开发数据；保护哈希、概率归一、修正/评估行与候选组隔离、保存重载/批次一致和未知来源回退验证通过。最终测试未读，服务未启动。\n'
        progress.write_text(text+entry,encoding='utf-8')
    print('Report, progress, tradeoffs and puzzles saved')
    print(pd.DataFrame(screens).to_string(index=False))


def protected_decision():
    """Rebuild the protected_decision report from saved experiment outputs."""
    import json
    import numpy as np
    import pandas as pd
    from severity_protected_decision import OUT,ROOT,REF
    def table(df):
        rows=[df.columns.tolist(),['---']*len(df.columns),*df.itertuples(index=False,name=None)]
        return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)
    
    p=pd.read_csv(OUT/'probability_scores.csv'); d=pd.read_csv(OUT/'decision_scores.csv'); alerts=pd.read_csv(OUT/'grade4_alerts.csv')
    gp=pd.read_csv(OUT/'gated/probability_scores.csv'); gd=pd.read_csv(OUT/'gated/decision_scores.csv')
    gates=pd.read_csv(OUT/'gated/calibration_gates.csv')
    full=pd.concat([d,gd],ignore_index=True); overall=full.loc[full.scope.eq('all')]
    prob=pd.concat([p,gp],ignore_index=True)
    v=json.loads((OUT/'verification.json').read_text()); vg=json.loads((OUT/'gated/verification.json').read_text())
    assert v['protected_hashes_unchanged'] and v['no_test_used'] and v['code_hash_matches'] and vg['code_hash_matches'] and not vg['test_used']
    assert all(c['P4_and_grade4_flags_identical'] for c in vg['checks'])
    diffs=[]; uncertainty=[]
    for fold in ['2020Q4','2021']:
        a=overall.loc[overall.fold.eq(fold)&overall.rule.eq('raw_argmax')].iloc[0]
        for _,b in overall.loc[overall.fold.eq(fold)&overall.rule.ne('raw_argmax')].iterrows():
            diffs.append({'fold':fold,'rule':b.rule,**{c:b[c]-a[c] for c in ['accuracy','macro_f1','class1_recall','class2_recall','class3_recall','class4_recall','class4_fp']}})
        z=np.load(OUT/f'{fold}_evaluation.npz'); g=np.load(OUT/f'gated/{fold}_evaluation.npz'); assert np.array_equal(z['base_row'],g['base_row'])
        meta=pd.read_csv(ROOT/f'Analysis/severity_source_probability/{fold}_evaluation_rows.csv.gz',parse_dates=['start_time'])
        assert np.array_equal(g['base_row'],meta.base_row)
        y=g['true']; new=g['decision_grade']; old=z['raw_grade']
        data=pd.DataFrame({'week':meta.start_time.dt.to_period('W').astype(str),'acc':(new==y).astype(int)-(old==y).astype(int),'rec3':((new==3)&(y==3)).astype(int)-((old==3)&(y==3)).astype(int),'n':1,'n3':(y==3).astype(int)}).groupby('week').sum()
        rng=np.random.default_rng(20261205); ix=rng.integers(len(data),size=(500,len(data)))
        uncertainty.append({'fold':fold,'comparison':'gated decision minus raw','accuracy_interval':np.quantile(data.acc.to_numpy()[ix].sum(axis=1)/data.n.to_numpy()[ix].sum(axis=1),[.025,.975]).tolist(),
             'recall3_interval':np.quantile(data.rec3.to_numpy()[ix].sum(axis=1)/data.n3.to_numpy()[ix].sum(axis=1),[.025,.975]).tolist(),'decision_differs_from_probability_argmax':int((new!=(g['probability'].argmax(axis=1)+1)).sum())})
    pd.DataFrame(diffs).to_csv(OUT/'decision_deltas.csv',index=False)
    (OUT/'decision_week_intervals.json').write_text(json.dumps(uncertainty,indent=2),encoding='utf-8')
    fields=['fold','rule','accuracy','macro_f1','class1_tp','class3_recall','class4_recall','class4_fp']
    explanation='''准确度解释：
总体accuracy为全部样本预测正确比例；Macro-F1是四类F1的等权均值，不是样本正确比例，也不是概率校准准确率。2021H2原模型accuracy83.43%，此前完整来源偏置91.86%，本轮门控决策91.62%；Macro-F1分别0.3381、0.3901、0.4116。
H2二级占88.48%，全判二级accuracy88.48%，但一级/三级/四级召回全0，Macro-F1仅0.2347。因此accuracy高不能证明每级都好；原模型低于多数类accuracy说明其为识别其他等级付出误报代价，也提示目前决策效率不足。
本轮门控决策二级召回97.76%，三级召回50.99%、精确率74.87%；一级召回0、四级召回5.56%、精确率18.47%。四级仍漏掉约94.44%，预测四级仍有1443条误报；新的总体提升并未解决四级识别。
一级和四级F1较低会拉低等权Macro-F1；一级F1为0时，即使另外三类完美，四类Macro-F1上限也只有0.75。
成因证据：训练一级集中2020年Source1，未来一级来自其他Source；来源和时间分布变动明显。现40字段主要为环境背景，缺预测时可得的占道/通行影响。等级边界与标签时点未统一，不能将现有分歧直接当错标。训练/未来匹配排序落差支持过拟合/迁移风险，但不能确定各成因贡献。持续时间不作为输入。
'''
    report='''保留四级概率、显式分类决策及来源门控实验（2026-12-07）

一、实验与结果
冻结严格时序模型，在原较早修正段拟合，后续Dec2020/H2-2021评估。保持原P4逐条完全不变，只修正P(1/2/3 | 非4)。固定正则.01、来源收缩5000，无调参搜索。
若仍使用修正后概率的argmax，四级召回仍下降，因为其他等级概率上升后会超过P4。故单独测试显式decision_grade：保留原模型全部四级标志，其余按修正后的1—3级条件概率分类；probability与most_likely_grade保持各自定义，不把decision_grade伪称最大概率等级。
'''+overall[fields].to_string(index=False)+'\n\n概率质量（显式决策不会改变概率损失）：\n'+prob.loc[prob.scope.eq('all'),['fold','method','log_loss','brier','class1_ap','class4_ap']].to_string(index=False)+'''

相对原模型：2021H2门控后accuracy83.43%→91.62%（+8.19个百分点），Macro-F1 .3381→.4116，三级召回42.46%→50.99%，Logloss .398143→.209806。四级正确327、误报1443均原样保留，一级正确仍0。Source2二级召回有下降（94.22%→91.50%），对应三级召回提升；不能称所有等级都改善。
相对上轮来源偏置：accuracy91.86%→91.62%（-0.24个百分点），Macro-F1 .3901→.4116，四级正确8→327，误报29→1443。恢复四级以更多误报为代价，并非额外发现了事故信息。
较早窗口门控accuracy81.53%→81.72%、Macro-F1 .3364→.3431，远小于H2收益，效果明显依赖来源/时期构成。

二、来源门控
门控规则在计算前写入gated/protocol.json：仅用较早修正段检查来源n>=200、Logloss/Brier不高于原模型、Macro-F1与有支持三级召回不低于原模型；四级按结构保持。失败或未知来源回退原概率/原分类。门控和修正用同一段数据会有选择乐观偏差，未来应拆分拟合与门控段。
'''+gates.to_string(index=False)+'''
2021接受Source1/2，Source3退回原版；2020较早窗口Source1因少量三级召回条件失败而回退，只有Source2接受，展示保守门控会损失整体改善机会。200仅为研究最低支持，非业务批准的验收数。
门控在观察到之前来源退化后提出，两个后续时期均被反复查看，因此是开发修正，不是独立确认。不能宣称通过正式上线验收，也不能猜测匿名Source的真实供应商。

三、四级独立警报规则
每种分数只在修正段选择阈值，使负例误报数不超过原argmax四级误报数；评估段不反向调整阈值。警报与四分类decision_grade不同，不相互替换。
'''+alerts.loc[alerts.scope.eq('all')].to_string(index=False)+'''
H2原P4阈值警报正确350、误报1504，相对原argmax正确327、误报1443，多找23条并多误报61条；召回仍仅5.95%。来源修正P4在相同修正段预算下后续正确280、误报1480，未显示更好的四级警报排序。预算来自历史开发对照，不是已确定业务允许的误报率；未来误报预算不保证不漂移。

'''+explanation+'''

新的puzzle与下一步证据：
1. 保住原四级不等于提升四级，需补预测时的交通影响信息；单靠重分配1—3概率无法改变P4排序。
2. 来源2三级改善同时降低二级召回；应根据真实用途确定二级误报、四级漏报代价，不能只最大化总体accuracy。
3. 源内校准收益不等于统一物理等级更准确；Source身份/供应商与标签时点仍未明确，来源未知走原版研究路径。
4. 门控用修正集自身验收偏乐观、对稀有类别也不稳定；需要嵌套时间划分和独立后续数据，冻结候选后再用最终测试确认。
5. 一级仍TP0，不能通过保留/调整分类规则制造有效识别；目标来源近期一级、可复现1/2边界仍是重点。

验证与交付：原模型哈希不变、概率归一、P4与四级标志逐条相同、失败来源完整回退、修正段与评估候选事件组隔离、重载/单批一致通过。发现此前SourceProbability研究包保存为__main__入口类，修正了跨入口读取兼容，并保存为带模块名的独立副本；原包未覆盖，预测概率未改。新保护与门控包在独立Python入口重载验证。未修改默认API、未启动服务、未读取最终测试。
'''
    (OUT/'report.txt').write_text(report,encoding='utf-8')
    progress=ROOT/'进度记录.md'; text=progress.read_text(encoding='utf-8'); heading='## 2026-12-07 四级概率保护、显式决策与来源门控'
    if heading not in text:
        progress.write_text(text+'\n\n'+heading+'\n\n完成severity_protected_decision.py、severity_gated_decision.py与汇总。详见Analysis/severity_protected_decision/report.txt及各protocol/verification。\n\n'+table(overall[fields])+'\n\n'+explanation+'\n收益：门控H2 accuracy+8.19个百分点、Macro-F1+.0735、三级召回+8.54个百分点，四级标志保持原版；相对上轮来源偏置恢复四级正确8→327，但四级误报29→1443，总体accuracy下降约0.24个百分点。概率Logloss .398143→.209806。较早窗口门控accuracy仅+0.19个百分点，收益不稳定。\n\n明确probability/most_likely_grade与显式decision_grade不同。来源门控只用较早修正段，失败或未知来源回原版；同段拟合与门控存在乐观偏差，不算独立验收。四级警报阈值也只在修正段选，H2原P4警报比argmax多找23条、多误报61条，召回仍低。原P4保持不是增加识别信息；一级仍TP0。下一步须明确来源/时点和代价，并获得可用时点的现场数据；最终测试保留。\n\n验证逐条P4/四级决策保护、失败来源回退、概率和隔离通过。旧研究包__main__类的跨入口读取问题已通过兼容迁移保存独立副本；原模型包哈希保留。未替换默认API或启动服务。\n',encoding='utf-8')
    print('Report and progress updated')


