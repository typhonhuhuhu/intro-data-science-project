"""One fixed Source1 grade2/4 comparison with existing binary and historical scores."""
from severity import ROOT, source_path
import gc
import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from severity_binary import choose_threshold, calibrated, metrics, historical
from severity_retrain import fit_inputs, encode, CACHE, DATA, HOLDOUT
from severity_final_holdout import COLUMNS
from severity_stage234 import ROOT, sha256
from severity_workflow import cached_history, cleaned_rows, calibrated_bundle

OUT = ROOT/'Analysis/severity_source1'
PREVIOUS = ROOT/'Analysis/severity_binary'


def write(name, value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,
        default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')


def score_bundle(bundle, rows):
    p = bundle['model'].predict_proba(encode(rows,bundle['weather'],bundle['encoder']))[:,1]
    return calibrated(bundle['calibrator'],p) if bundle['probability_version']=='sigmoid' else p


def matched_metrics(rows,p,n):
    order = np.lexsort((rows.base_row.to_numpy(),-p))[:n]
    four = rows.severity.eq(4).to_numpy()
    return dict(alerts=n,precision=float(four[order].mean()) if n else 0.,
        recall=float(four[order].sum()/four.sum()) if four.any() else None)


def main():
    OUT.mkdir(exist_ok=True)
    old_lock = json.loads((PREVIOUS/'selection_lock.json').read_text())
    old_path = PREVIOUS/f"{old_lock['selected']}_model.joblib"
    index = json.loads((CACHE/'cache_index.json').read_text())
    inputs = [PREVIOUS/'roles.csv.gz',PREVIOUS/'label_audit.csv',old_path,
        HOLDOUT/'rows.csv.gz',HOLDOUT/'predictions.npz',DATA,source_path('severity_binary.py'),source_path('severity_retrain.py'),source_path('severity_workflow.py')]
    inputs += [CACHE/'raw_cache'/name for year in ['2020','2021'] for name in index[year]]
    params = json.loads((ROOT/'Analysis/severity_diagnostic12/protocol.json').read_text())['params']
    params.update(objective='binary',scale_pos_weight=2)
    protocol = dict(code_sha256=sha256(Path(__file__)),inputs={str(p.relative_to(ROOT)):sha256(p) for p in inputs},
        scope='Historical Source1 and grades2/4 only; source used for eligibility, not a feature',
        params=params,train='2020Oct-2021Sep using previous train_A IDs; previously purged against all future periods',
        calibration='2021Oct sigmoid on model logits; LogisticRegression C1e6 max_iter1000',
        threshold='2021Nov raw/sigmoid chosen if both probability losses improve; recall>=.6 then max precision then largest threshold',
        comparison='Source1-specific binary, existing A2, county/six-hour prior with100 pseudocounts. Each uses same November Source1 grade2/4 threshold rule. Existing original threshold also reported.',
        evaluation='2021Dec plus 2022Q1-Q4 and2023Q1, same Source1 grade2/4 IDs for all methods; no future tuning',
        additional='Matched alert count and fixed100 reviews per local day/quarter; latter are offline ranking diagnostics; optimistic threshold60 and500 week block intervals',
        decision='precision>=.3 and recall>=.6 in two consecutive2022 quarters plus outperform historical at equal alerts. Course target, not deployment acceptance.',
        status='Source-limited exploratory follow-up, all historical evaluation periods previously viewed; source mapping and label definitions unverified')
    if (OUT/'protocol.json').exists():
        assert json.loads((OUT/'protocol.json').read_text())==protocol,'Resume protocol mismatch'
    else:
        write('protocol.json',protocol)
    if (OUT/'verification.json').exists():
        raise FileExistsError('Completed comparison preserved')
    audit = pd.read_csv(PREVIOUS/'label_audit.csv')
    audit[audit.source.str.upper().eq('SOURCE1')].to_csv(OUT/'monthly_label_audit.csv',index=False)
    roles = pd.read_csv(PREVIOUS/'roles.csv.gz',usecols=['base_row','role','event_group'])
    history = cached_history()
    history['source'] = history.source.astype('string').str.strip().str.upper()
    history = history[history.source.eq('SOURCE1') & history.severity.isin([2,4])].copy()
    history = history.merge(roles,on='base_row',validate='one_to_one')
    for column in ['state','county']:
        history[column] = history[column].astype('string').str.strip().str.upper().fillna('UNKNOWN')
    stages = {role:history[history.role.eq(role)].reset_index(drop=True) for role in ['train_A','calibration','threshold','selection']}
    cohorts = [dict(role=role,n=len(g),grade2=int(g.severity.eq(2).sum()),grade4=int(g.severity.eq(4).sum())) for role,g in stages.items()]
    write('cohorts.json',cohorts)
    history[history.role.isin(stages)][['base_row','role','event_group','severity']].to_csv(OUT/'development_roles.csv.gz',index=False)
    print('Source1 cohorts',cohorts,flush=True)
    train = stages['train_A']
    path = OUT/'model.joblib'
    if path.exists():
        bundle = joblib.load(path)
        assert bundle['protocol_sha256']==sha256(OUT/'protocol.json')
    else:
        weather,encoder = fit_inputs(train)
        x = encode(train,weather,encoder)
        model = lgb.LGBMClassifier(**params)
        start = time.perf_counter()
        model.fit(x,train.severity.eq(4).astype(int),categorical_feature=encoder.categorical)
        bundle = calibrated_bundle(model,weather,encoder,stages['calibration'],stages['threshold'])
        bundle.update(protocol_sha256=sha256(OUT/'protocol.json'),fit_seconds=time.perf_counter()-start,
            status='source1_grade24_research')
        joblib.dump(bundle,path,compress=3)
        del x,model,weather,encoder
        gc.collect()
    old = joblib.load(old_path)
    nov = stages['threshold']
    thresholds = {name:choose_threshold(nov.severity.eq(4),p) for name,p in {
        'source1_specific':score_bundle(bundle,nov),'existing_A2':score_bundle(old,nov),'historical':historical(train,nov)}.items()}
    thresholds['existing_original_threshold'] = old['threshold']
    lock = dict(thresholds=thresholds,model_sha256=sha256(path),protocol_sha256=sha256(OUT/'protocol.json'),
        probability_version=bundle['probability_version'],train_source='SOURCE1',supported_grades=[2,4],research_only=True)
    if (OUT/'lock.json').exists():
        assert json.loads((OUT/'lock.json').read_text())==lock
    else:
        write('lock.json',lock)
    lock_hash = sha256(OUT/'lock.json')
    print('Model and all thresholds locked before later evaluation',thresholds,flush=True)
    held_meta = pd.read_csv(HOLDOUT/'rows.csv.gz')
    with np.load(HOLDOUT/'predictions.npz') as saved:
        np.testing.assert_array_equal(held_meta.base_row,saved['base_row'])
        held_meta['severity'] = saved['true']
    wanted = held_meta[held_meta.source.str.upper().eq('SOURCE1') & held_meta.severity.isin([2,4])].base_row
    evaluation = cleaned_rows(wanted,list(dict.fromkeys([*COLUMNS,'severity','source'])))
    evaluation = evaluation.set_index('base_row').loc[wanted].reset_index()
    evaluation['start_time'] = pd.to_datetime(evaluation.start_time,format='mixed')
    for column in ['state','county']:
        evaluation[column] = evaluation[column].astype('string').str.strip().str.upper().fillna('UNKNOWN')
    np.testing.assert_array_equal(evaluation.severity,held_meta.set_index('base_row').loc[wanted,'severity'])
    assert not set(train.event_group) & set(roles.set_index('base_row').loc[wanted,'event_group'])
    rows = pd.concat([stages['selection'],evaluation],ignore_index=True)
    rows['period'] = rows.start_time.dt.to_period('Q').astype(str)
    rows.loc[rows.start_time.lt('2022-01-01'),'period'] = '2021Dec'
    methods = {'source1_specific':score_bundle(bundle,rows),'existing_A2':score_bundle(old,rows),'historical':historical(train,rows)}
    methods['existing_original_threshold'] = methods['existing_A2']
    np.savez_compressed(OUT/'predictions.npz',base_row=rows.base_row.to_numpy(),true=rows.severity.to_numpy(),**methods)
    rows[['base_row','period','start_time','state','county']].to_csv(OUT/'evaluation_rows.csv.gz',index=False)
    scores,matched,fixed100,optimistic,intervals = [],[],[],[],[]
    for period,g in rows.groupby('period',sort=True):
        indices = g.index.to_numpy()
        count = int((methods['source1_specific'][indices]>=thresholds['source1_specific']).sum())
        for name,p in methods.items():
            prob = p[indices]
            scores.append(dict(period=period,method=name,scope='all',value='all',**metrics(g,prob,thresholds[name])))
            matched.append(dict(period=period,method=name,**matched_metrics(g,prob,count)))
            fixed100.append(dict(period=period,method=name,**matched_metrics(g,prob,min(100,len(g)))))
            for day,sub in g.groupby(g.start_time.dt.date):
                fixed100.append(dict(period=period,day=str(day),method=name,**matched_metrics(sub,p[sub.index],min(100,len(sub)))))
            for state,positions in g.groupby('state').indices.items():
                scores.append(dict(period=period,method=name,scope='state',value=state,**metrics(g.iloc[positions],prob[positions],thresholds[name])))
            precision,recall,t = precision_recall_curve(g.severity.eq(4),prob)
            eligible = np.flatnonzero(recall[:-1]>=.6)
            best = max(eligible,key=lambda i:(precision[i],t[i]))
            optimistic.append(dict(period=period,method=name,precision_at_recall60=precision[best],recall=recall[best],threshold=t[best]))
            positive = g.severity.eq(4).to_numpy()
            flag = prob>=thresholds[name]
            blocks = pd.DataFrame(dict(week=g.start_time.dt.to_period('W').astype(str),tp=(positive&flag).astype(int),
                alerts=flag.astype(int),positive=positive.astype(int))).groupby('week').sum()
            samples = np.random.default_rng(20261208).integers(0,len(blocks),size=(500,len(blocks)))
            sums = blocks.to_numpy()[samples].sum(axis=1)
            for metric,denom in [('precision',1),('recall',2)]:
                valid = sums[:,denom]>0
                low,high = np.quantile(sums[valid,0]/sums[valid,denom],[.025,.975])
                intervals.append(dict(period=period,method=name,metric=metric,low=low,high=high))
        print('Evaluated',period,flush=True)
    scores = pd.DataFrame(scores)
    scores.to_csv(OUT/'scores.csv',index=False)
    overall = scores[scores.scope.eq('all')]
    overall.to_csv(OUT/'overall_scores.csv',index=False)
    pd.DataFrame(matched).to_csv(OUT/'matched_alerts.csv',index=False)
    pd.DataFrame(fixed100).to_csv(OUT/'fixed100_reviews.csv',index=False)
    pd.DataFrame(optimistic).to_csv(OUT/'optimistic_thresholds.csv',index=False)
    pd.DataFrame(intervals).to_csv(OUT/'week_intervals.csv',index=False)
    selected = overall[overall.method.eq('source1_specific')]
    later = selected[selected.period.str.startswith('2022')].sort_values('period')
    passes = later.precision.ge(.3)&later.recall.ge(.6)
    two_pass = bool((passes.to_numpy()[:-1]&passes.to_numpy()[1:]).any())
    write('decision.json',dict(two_consecutive_quarters_pass=two_pass,course_targets=dict(precision=.3,recall=.6),
        research_only=True,source_scope='Source1 historical grades2/4',independent_confirmation=False))
    (OUT/'report.txt').write_text('\n'.join(['Source1二级与四级专用模型对照','',
        '单来源、仅二级/四级，训练窗口2020Oct–2021Sep，权重2、274轮、B28特征固定，10月校准、11月确定阈值。',
        '来源为样本资格限定；预测特征不包含Source。匿名来源的实际供应商与版本映射仍缺证据。',
        'existing_A2保留既有评分并在相同11月Source1样本重新确定60%召回阈值；existing_original_threshold另保留原阈值。',
        '所有阈值在评价12月与2022/2023之前锁定，各方法使用相同评价行。既有事件组清除与天气筛选边界沿用。',
        '月度原始/清洗/天气等级分布见monthly_label_audit.csv。训练/校准/阈值/评价样本见cohorts.json。',
        '所有年份均曾被查看，本次为探索性来源限定研究。训练范围和目标改变，不单独识别其各自因果贡献。','',
        overall.round(5).to_string(index=False),'','同提示量比较',pd.DataFrame(matched).round(5).to_string(index=False),'',
        f'2022两个连续季度同时达到精确率30%、召回60%目标={two_pass}。',
        '固定100条核实见fixed100_reviews.csv，其中day为空为季度前100，有day为各当地日的前100。离线排序未考虑接报时序与辖区能力。',
        'optimistic_thresholds.csv使用评价标签寻找召回60%时的最佳精确率，只作事后诊断，不用于运行阈值。',
        '分州与周重采样区间分别见scores.csv和week_intervals.csv。30%/60%为课程目标建议。',
        '若仍持续误报，应优先核查Source1等级含义、首报可得性，补充占道、封闭车道及车辆可移动字段，再评价增量。',
        '复现 python severity_source1.py，已完成运行保留。模型中保存天气/编码器/校准器，阈值与来源范围见lock.json。']),encoding='utf-8')
    reloaded = joblib.load(path)
    np.testing.assert_allclose(score_bundle(reloaded,rows.iloc[:25]),methods['source1_specific'][:25],atol=1e-12)
    assert sha256(OUT/'lock.json')==lock_hash
    assert sha256(Path(__file__))==protocol['code_sha256']
    assert all(sha256(ROOT/p)==digest for p,digest in protocol['inputs'].items())
    write('verification.json',dict(inputs_unchanged=True,model_and_thresholds_locked=True,source_not_feature=True,
        same_evaluation_ids=True,candidate_event_overlap=0,reload_probability_parity=True,exploratory=True))
    print(selected.to_string(index=False))


if __name__=='__main__':
    main()
