"""End-to-end parity and API contract checks; summarize fixed experiments."""
import json
import subprocess
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from severity_stage234 import sha256
from severity_probability import SeverityProbabilityPredictor, PATHS

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'Analysis/severity_conflict_probability'

def main():
    plan=json.loads((OUT/'protocol.json').read_text())
    assert sha256(ROOT/'severity_conflict_probability.py')==plan['code_sha256']
    assert sha256(PATHS['baseline_four'])==plan['reference_sha256']
    ids=np.load(ROOT/'Analysis/severity_class1/val_rowids.npy')
    ix=np.linspace(0,len(ids)-1,30,dtype=int); chosen=ids[ix]; parts=[]
    for ch in pd.read_csv(ROOT/'Data_Preparation/08_Severity_Data.csv',chunksize=100000,dtype={'zipcode':'string'}):
        selected=ch.index.isin(chosen)
        if selected.any(): parts.append(ch.loc[selected])
        if ch.index.max()>=chosen.max(): break
    raw=pd.concat(parts).sort_index(); assert np.array_equal(raw.index,chosen) and raw.split.eq('val').all()
    mapping={'baseline_four':'A_full','filtered_four':'B_remove_conflicts','random_four':'C_matched_random','direct_three':'D_direct_three'}
    tested=[]; examples=[]
    for version in PATHS:
        predictor=SeverityProbabilityPredictor(version); result=predictor.predict(raw)
        if version=='tuned_four': path=ROOT/'Analysis/severity_priority123/step1_tuned_full_validation.npz'
        else: path=OUT/f'{mapping.get(version,"A_full")}_validation.npz'
        with np.load(path) as saved: p=saved['probabilities'][ix]
        if version=='merged_three': p=np.column_stack([p[:,0]+p[:,1],p[:,2],p[:,3]])
        actual=np.array([list(r['probabilities'].values()) for r in result])
        np.testing.assert_allclose(actual,p,rtol=1e-9,atol=1e-12)
        assert all(not r['probability_calibrated'] and abs(sum(r['probabilities'].values())-1)<1e-10 for r in result)
        assert all(r['most_likely_grade']==max(r['probabilities'],key=r['probabilities'].get) for r in result)
        # Metadata and removed post-event values cannot alter model probabilities.
        changed=raw.assign(severity=99,source='arbitrary',duration_min=999999,end_time='invalid',description='arbitrary')
        assert predictor.predict(changed)==result
        assert predictor.predict(raw.iloc[:0])==[]
        for invalid in [raw.drop(columns=['amenity']),raw.assign(amenity=np.nan),raw.assign(amenity=2)]:
            try: predictor.predict(invalid)
            except ValueError: pass
            else: raise AssertionError('Invalid/missing facility accepted')
        examples.append({'task_row':int(chosen[0]),**result[0]}); tested.append(version)
    raw.to_csv(OUT/'prepared_input_examples.csv',index=False)
    (OUT/'probability_examples.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2),encoding='utf-8')
    target=OUT/'cli_verified_predictions.jsonl'
    if not target.exists(): subprocess.run([sys.executable,str(ROOT/'severity_probability.py'),'--input',str(OUT/'prepared_input_examples.csv'),'--output',str(target)],check=True)
    cli=[json.loads(line) for line in target.read_text(encoding='utf-8').splitlines()]
    assert cli==SeverityProbabilityPredictor().predict(raw)
    flags=pd.read_csv(OUT/'training_removal_flags.csv.gz')
    assert int(flags.conflict_removed_B.sum())==int(flags.matched_random_removed_C.sum())
    strata=pd.read_csv(OUT/'matched_deletion_counts.csv'); assert strata.B_removed.eq(strata.C_removed).all()
    four=pd.read_csv(OUT/'four_and_subset_results.csv'); three=pd.read_csv(OUT/'same_target_three_comparison.csv')
    base=four.loc[four.version.eq('A_full')].set_index('subset')
    changes=[]
    for _,row in four.loc[four.target.eq('four') & four.version.ne('A_full')].iterrows():
        ref=base.loc[row['subset']]
        changes.append({'version':row.version,'subset':row['subset'],**{'delta_'+k:row[k]-ref[k] for k in ['macro_f1','accuracy','log_loss','multiclass_brier','class1_tp','class1_fp','class3_recall','class4_recall']}})
    pd.DataFrame(changes).to_csv(OUT/'conflict_gains_losses.csv',index=False)
    lines=['分歧敏感性实验、三分类和概率接口（2026-12-07）','',
      'A为原200轮40字段不加权模型；B删除训练中有等级分歧的保留事件；C按来源×月份×等级匹配删除同样数量的记录。训练词表和天气值保持相同，不重新拟合预处理。单一种子探索，不构成显著性结论。',
      (OUT/'cohorts.json').read_text(encoding='utf-8'),
      'C随机删除可碰巧包含分歧记录；本轮773条。此设计检验相同来源/月份/等级删减预算下的针对性效应，并非强制完全无分歧的随机对照。分歧只代表原报告不同，不证明错标。',
      '完整验证集及分组：',four.to_string(index=False),'',
      '相同三类目标比较；先合并四分类概率P1+P2，再argmax，三分类标签2表示1-2组：',three.to_string(index=False),
      '三分类与四分类指标不可直接比较；详见three_predictions_by_original_grade.csv，保留原1级与2级的去向。直接三分类采用全量训练，不同时删除分歧，隔离目标变化。','',
      '概率接口severity_probability.py：默认tuned_four，另外baseline_four/filtered_four/random_four/direct_three/merged_three。所有版本输出概率字典、最大概率等级和未校准标志。三类概率不能再拆成四类；不伪造组内1/2概率。',
      '模型原本已有predict_proba；此次提供可重用接口及JSONL CLI，不将改输出格式称作识别能力改善。四分类1级预测能力未因此改善，概率也非经过验证的真实频率。',
      '输入为已有天气准备后的项目字段（prepared_input_examples.csv），摄氏度/公里等原单位、缺失标记和真实0/1设施；不能把原CSV或仅地点天气直接喂入。天气处理和在线字段服务尚未打通。',
      '使用：python severity_probability.py --input Analysis/severity_conflict_probability/prepared_input_examples.csv --output 新文件.jsonl --version tuned_four',
      'Python调用：SeverityProbabilityPredictor("tuned_four").predict(prepared_dataframe)。输入中的severity/source/end_time/description/duration_min不影响概率。',
      '未拟合校准或调阈值：2021开发验证被反复查看，不在同一数据上拟合校准再汇报校准后效果；未来需独立时序校准及确认。可靠性分箱和Brier仅描述本验证集。',
      '测试未预测或用于选择；不自动提升新候选，原数据和基线保留。分歧报告缺少更新时间，历史冲突标记可能来自后续更新，不能解释为当时可获得的在线特征。']
    (OUT/'report.txt').write_text('\n'.join(lines),encoding='utf-8')
    (OUT/'verification.json').write_text(json.dumps({'protocol_code_hash_matches':True,'baseline_hash_unchanged':True,'matched_deletion_strata_exact':True,'raw_prepared_row_parity_versions':tested,'rows_per_version':30,'CLI_parity':True,'empty_batch_and_invalid_facilities_checked':True,'metadata_invariance':True,'probability_calibrated':False,'probability_interface_sha256':sha256(ROOT/'severity_probability.py')},indent=2),encoding='utf-8')
    print('PASS',tested)
    print(four.loc[four['subset'].eq('all'),['version','target','macro_f1','log_loss','class1_tp','class1_fp']].to_string(index=False))
    print(three[['version','macro_f1','log_loss','class3_recall','class4_recall']].to_string(index=False))

if __name__=='__main__': main()
