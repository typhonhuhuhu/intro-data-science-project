"""Train six fixed binary severity candidates, lock one, and evaluate later periods."""
from severity import ROOT, source_path
import argparse
import gc
import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve

from prepare_model import weather_lag
from severity_diagnostic12 import event_groups
from severity_retrain import load_recent, fit_inputs, encode, CACHE, DATA, HOLDOUT
from severity_runtime import WEATHER, validate_record
from severity_stage234 import ROOT, sha256

OUT = ROOT / 'Analysis/severity_binary'


def write(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False,
        default=lambda x: x.item() if isinstance(x, np.generic) else str(x)), encoding='utf-8')


def probability_metrics(y, p):
    y = np.asarray(y, dtype=bool)
    p = np.clip(p, 1e-15, 1-1e-15)
    return dict(log_loss=float(-(y*np.log(p)+(1-y)*np.log1p(-p)).mean()),
                brier=float(((p-y)**2).mean()))


def metrics(frame, p, threshold):
    y = frame.severity.to_numpy() >= 3
    predicted = p >= threshold
    tp = int((y & predicted).sum())
    four = frame.severity.to_numpy() == 4
    return dict(n=len(y), positive_n=int(y.sum()), tp=tp, fp=int((~y & predicted).sum()),
        fn=int((y & ~predicted).sum()), precision=tp/int(predicted.sum()) if predicted.any() else 0.,
        recall=tp/int(y.sum()) if y.any() else None, alert_fraction=float(predicted.mean()),
        grade4_n=int(four.sum()), grade4_recall=float(predicted[four].mean()) if four.any() else None,
        ap=float(average_precision_score(y, p)) if y.any() else None, **probability_metrics(y, p))


def choose_threshold(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    eligible = np.flatnonzero(recall[:-1] >= .6)
    # Highest precision, then highest threshold (fewest alerts).
    index = max(eligible, key=lambda i: (precision[i], thresholds[i]))
    return float(thresholds[index])


def logits(p):
    p = np.clip(p, 1e-8, 1-1e-8)
    return np.log(p/(1-p)).reshape(-1, 1)


def calibrated(calibrator, p):
    return calibrator.predict_proba(logits(p))[:, 1]


def historical(train, rows):
    keys = ['state', 'county', 'slot']
    prior = (train.severity.ge(3).sum()+.5)/(len(train)+1)
    left = train.assign(slot=train.start_time.dt.hour//6, positive=train.severity.ge(3).astype(int))
    stats = left.groupby(keys, observed=True).positive.agg(['sum', 'count'])
    rates = (stats['sum']+100*prior)/(stats['count']+100)
    right = rows.assign(slot=rows.start_time.dt.hour//6)
    return rates.reindex(pd.MultiIndex.from_frame(right[keys])).fillna(prior).to_numpy(float)


def audit_labels():
    tables = []
    for stage, path, names in [('raw', ROOT/'US_Accidents_March23.csv', ['Start_Time', 'Source', 'Severity']),
                                ('cleaned', DATA, ['start_time', 'source', 'severity'])]:
        for chunk in pd.read_csv(path, usecols=names, chunksize=250000):
            chunk.columns = chunk.columns.str.lower()
            chunk['month'] = chunk.start_time.str[:7]
            tables.append(chunk.groupby(['month', 'source', 'severity']).size().rename('n').reset_index().assign(stage=stage))
    # Weather eligibility on cleaned records, independently of cached train/evaluation roles.
    for chunk in pd.read_csv(DATA, usecols=['start_time', 'source', 'severity', 'weather_timestamp', *WEATHER], chunksize=250000):
        keep = chunk.severity.isin([1, 2, 3, 4]) & weather_lag(chunk).between(0, 30) & chunk[WEATHER].isna().sum(axis=1).le(1)
        chunk = chunk.loc[keep].assign(month=chunk.loc[keep, 'start_time'].str[:7])
        tables.append(chunk.groupby(['month', 'source', 'severity']).size().rename('n').reset_index().assign(stage='weather_eligible'))
    result = pd.concat(tables).groupby(['stage', 'month', 'source', 'severity'], as_index=False).n.sum()
    result.to_csv(OUT/'label_audit.csv', index=False)


def evaluate_methods(rows, methods, phase, scores):
    for name, (p, threshold) in methods.items():
        scores.append(dict(phase=phase, method=name, scope='all', value='all', **metrics(rows, p, threshold)))
        for column in ['source', 'state']:
            for key, indices in rows.groupby(column, observed=True).indices.items():
                scores.append(dict(phase=phase, method=name, scope=column, value=str(key),
                    **metrics(rows.iloc[indices], p[indices], threshold)))


def main():
    OUT.mkdir(exist_ok=True)
    params = json.loads((ROOT/'Analysis/severity_diagnostic12/protocol.json').read_text())['params']
    params.update(objective='binary', class_weight=None)
    index = json.loads((CACHE/'cache_index.json').read_text())
    protected = [DATA, ROOT/'US_Accidents_March23.csv', HOLDOUT/'predictions.npz', HOLDOUT/'rows.csv.gz',
        ROOT/'Analysis/severity_feature_comparison/2021_B_predictions.npz', source_path('severity_retrain.py'),
        source_path('severity_runtime.py'), source_path('severity_class1.py'), ROOT/'weather_processing.py']
    protected += [CACHE/'raw_cache'/name for year in ['2020', '2021'] for name in index[year]]
    protocol = dict(code_sha256=sha256(Path(__file__)), inputs={str(p.relative_to(ROOT)):sha256(p) for p in protected},
        params=params, candidates={f'{window}{weight}':dict(start=start, positive_weight=weight)
            for window, start in [('A','2020-10-01'), ('B','2021-04-01')] for weight in [1,2,4]},
        roles='train through Sep2021, calibration Oct, threshold Nov, selection Dec, evaluation 2022Q1-Q4 and 2023Q1',
        target='severity>=3', sigmoid='LogisticRegression on clipped binary logits, C=1e6, max_iter1000, calibration October only',
        probability_choice='Use sigmoid only if November LL and Brier both <= raw, otherwise raw',
        threshold='November recall>=.6 then highest precision then largest threshold',
        acceptance='December precision>=.3,recall>=.6; same-alert-count precision beats training county/6h prior; grade4 recall >= old four-class sum with its November threshold',
        selection='Eligible candidates first, then precision desc, grade4 recall desc, logloss asc, name; if none eligible research reference only',
        purge='Earlier stage end before next stage and remove candidate event groups of all later nominal windows; train purged through available2023. Location rounded3 decimals and consecutive24h sessions.',
        historical='Training county/six-hour positive rates, 100 pseudocounts toward global prior; source excluded',
        uncertainty='500 paired local-calendar-week resamples for selected model vs baselines',
        status='Previously inspected historical data, exploratory; 60%/30% course targets, not operational acceptance')
    if (OUT/'protocol.json').exists():
        assert json.loads((OUT/'protocol.json').read_text()) == protocol, 'Protocol mismatch'
    else:
        write('protocol.json', protocol)
    if (OUT/'verification.json').exists():
        raise FileExistsError('Completed run preserved')
    print('Protocol frozen. Auditing original, cleaned and weather-eligible labels.', flush=True)
    if not (OUT/'label_audit.csv').exists():
        audit_labels()
    recent = load_recent()
    earlier = pd.concat(pd.read_pickle(CACHE/'raw_cache'/name) for name in index['2020'])
    frame = pd.concat([earlier, recent], ignore_index=True)
    del recent, earlier
    for column in ['start_time','end_time']:
        frame[column] = pd.to_datetime(frame[column], format='mixed')
    for column in ['state','source','county']:
        frame[column] = frame[column].astype('string').str.strip().str.upper().fillna('UNKNOWN')
    assert frame.base_row.is_unique
    frame['event_group'] = event_groups(frame)
    frame['role'] = 'unused'
    for role, start, end in [('calibration','2021-10-01','2021-11-01'), ('threshold','2021-11-01','2021-12-01'), ('selection','2021-12-01','2022-01-01')]:
        nominal = frame.start_time.ge(start) & frame.start_time.lt(end)
        future_groups = frame.loc[frame.start_time.ge(end), 'event_group']
        keep = nominal & frame.end_time.lt(end) & ~frame.event_group.isin(future_groups)
        frame.loc[keep, 'role'] = role
    future_groups = frame.loc[frame.start_time.ge('2021-10-01'), 'event_group']
    frame.loc[frame.start_time.ge('2020-10-01') & frame.start_time.lt('2021-10-01') & frame.end_time.lt('2021-10-01') & ~frame.event_group.isin(future_groups), 'role'] = 'train_A'
    stages = {role:frame[frame.role.eq(role)].reset_index(drop=True) for role in ['calibration','threshold','selection','train_A']}
    stages['train_B'] = stages['train_A'][stages['train_A'].start_time.ge('2021-04-01')].reset_index(drop=True)
    roles = frame[['base_row','start_time','end_time','event_group','role','severity','source','state']]
    roles.to_csv(OUT/'roles.csv.gz', index=False)
    for a, b in [('train_A','calibration'),('calibration','threshold'),('threshold','selection')]:
        assert not set(stages[a].event_group) & set(stages[b].event_group)
    cohorts = [dict(role=role,n=len(rows), positives=int(rows.severity.ge(3).sum()), grade4=int(rows.severity.eq(4).sum())) for role,rows in stages.items()]
    write('cohorts.json', cohorts)
    old = {}
    for path, key in [(ROOT/'Analysis/severity_feature_comparison/2021_B_predictions.npz','probabilities'),(HOLDOUT/'predictions.npz','probabilities')]:
        with np.load(path) as saved:
            old.update(zip(saved['base_row'].tolist(), saved[key][:,2:].sum(axis=1).tolist()))
    old_threshold = choose_threshold(stages['threshold'].severity.ge(3), np.array([old[i] for i in stages['threshold'].base_row]))
    old_selection = metrics(stages['selection'],np.array([old[i] for i in stages['selection'].base_row]),old_threshold)
    candidates, scores = [], []
    for window in ['A','B']:
        train = stages['train_'+window]
        print('Preparing window', window, len(train), flush=True)
        weather, encoder = fit_inputs(train)
        x = encode(train, weather, encoder)
        encoded = {role:encode(stages[role],weather,encoder) for role in ['calibration','threshold','selection']}
        h_selection = historical(train, stages['selection'])
        for weight in [1,2,4]:
            name = window+str(weight)
            path = OUT/f'{name}_model.joblib'
            if path.exists():
                bundle = joblib.load(path)
                assert bundle['protocol_sha256'] == sha256(OUT/'protocol.json')
            else:
                model = lgb.LGBMClassifier(**params, scale_pos_weight=weight)
                start = time.perf_counter()
                model.fit(x, train.severity.ge(3).astype(int), categorical_feature=encoder.categorical)
                p = {role:model.predict_proba(values)[:,1] for role,values in encoded.items()}
                calibrator = LogisticRegression(C=1e6,max_iter=1000).fit(logits(p['calibration']),stages['calibration'].severity.ge(3))
                adjusted = calibrated(calibrator,p['threshold'])
                raw_metrics = probability_metrics(stages['threshold'].severity.ge(3),p['threshold'])
                adjusted_metrics = probability_metrics(stages['threshold'].severity.ge(3),adjusted)
                version = 'sigmoid' if all(adjusted_metrics[k] <= raw_metrics[k] for k in raw_metrics) else 'raw'
                threshold = choose_threshold(stages['threshold'].severity.ge(3),adjusted if version=='sigmoid' else p['threshold'])
                bundle = dict(model=model,weather=weather,encoder=encoder,calibrator=calibrator,
                    probability_version=version,threshold=threshold,name=name,fit_seconds=time.perf_counter()-start,
                    protocol_sha256=sha256(OUT/'protocol.json'))
                joblib.dump(bundle,path,compress=3)
            p = bundle['model'].predict_proba(encoded['selection'])[:,1]
            if bundle['probability_version']=='sigmoid':
                p = calibrated(bundle['calibrator'],p)
            record = metrics(stages['selection'],p,bundle['threshold'])
            n_alerts = int((p>=bundle['threshold']).sum())
            baseline_order = np.lexsort((stages['selection'].base_row.to_numpy(),-h_selection))[:n_alerts]
            baseline_precision = float(stages['selection'].severity.iloc[baseline_order].ge(3).mean()) if n_alerts else 0.
            eligible = record['precision']>=.3 and record['recall']>=.6 and record['precision']>baseline_precision and record['grade4_recall']>=old_selection['grade4_recall']
            candidates.append(dict(name=name,eligible=bool(eligible),threshold=bundle['threshold'],probability_version=bundle['probability_version'],historical_matched_precision=baseline_precision,**record))
            evaluate_methods(stages['selection'],{name:(p,bundle['threshold'])},'selection',scores)
            np.savez_compressed(OUT/f'{name}_selection.npz',base_row=stages['selection'].base_row.to_numpy(),probabilities=p)
            pd.DataFrame(candidates).to_csv(OUT/'candidates.csv',index=False)
            print(name,record['precision'],record['recall'],bundle['probability_version'],flush=True)
        del x,encoded,weather,encoder,bundle
        gc.collect()
    chosen = sorted(candidates,key=lambda r:(not r['eligible'],-r['precision'],-r['grade4_recall'],r['log_loss'],r['name']))[0]
    lock = dict(selected=chosen['name'],increment_candidate=chosen['name'] if chosen['eligible'] else None,
        research_only=True,selected_metrics=chosen,old_selection=old_selection,old_threshold=old_threshold,
        model_sha256=sha256(OUT/f"{chosen['name']}_model.joblib"),protocol_sha256=sha256(OUT/'protocol.json'))
    if (OUT/'selection_lock.json').exists():
        assert json.loads((OUT/'selection_lock.json').read_text()) == lock
    else:
        write('selection_lock.json',lock)
    lock_hash = sha256(OUT/'selection_lock.json')
    print('Selected',chosen['name'],'eligible',chosen['eligible'],'before future scoring',flush=True)
    bundle = joblib.load(OUT/f"{chosen['name']}_model.joblib")
    train = stages['train_'+chosen['name'][0]]
    recent_train = train[train.start_time.ge(pd.Timestamp('2021-10-01')-pd.Timedelta(days=90))]
    rows = frame.set_index('base_row').loc[pd.read_csv(HOLDOUT/'rows.csv.gz').base_row].reset_index()
    assert not set(train.event_group) & set(rows.event_group)
    values = encode(rows,bundle['weather'],bundle['encoder'])
    raw_p = bundle['model'].predict_proba(values)[:,1]
    p = calibrated(bundle['calibrator'],raw_p) if bundle['probability_version']=='sigmoid' else raw_p
    sample = encode(rows.iloc[:20],bundle['weather'],bundle['encoder'])
    np.testing.assert_allclose(bundle['model'].predict_proba(sample)[:,1],raw_p[:20],atol=1e-12)
    np.savez_compressed(OUT/'evaluation.npz',base_row=rows.base_row.to_numpy(),true=rows.severity.to_numpy(),probabilities=p)
    base = {'training_prior':np.full(len(rows),(train.severity.ge(3).sum()+.5)/(len(train)+1)),
        'recent90_prior':np.full(len(rows),(recent_train.severity.ge(3).sum()+.5)/(len(recent_train)+1)),
        'historical':historical(train,rows),'old_four_sum':np.array([old[i] for i in rows.base_row])}
    thresholds = {}
    for name in base:
        nov = stages['threshold']
        if name=='historical':
            nov_p = historical(train,nov)
        elif name=='old_four_sum':
            nov_p = np.array([old[i] for i in nov.base_row])
        else:
            nov_p = np.full(len(nov),base[name][0])
        thresholds[name] = choose_threshold(nov.severity.ge(3),nov_p)
    intervals = []
    for period in ['2022Q1','2022Q2','2022Q3','2022Q4','2023Q1']:
        mask = rows.start_time.dt.to_period('Q').astype(str).eq(period).to_numpy()
        sub = rows.loc[mask].reset_index(drop=True)
        methods = {chosen['name']:(p[mask],chosen['threshold'])}
        methods.update({name:(q[mask],thresholds[name]) for name,q in base.items()})
        evaluate_methods(sub,methods,period,scores)
        for name,q in base.items():
            work = pd.DataFrame(dict(week=sub.start_time.dt.to_period('W').astype(str),
                ll=-(sub.severity.ge(3)*np.log(np.clip(p[mask],1e-15,1))+(~sub.severity.ge(3))*np.log(np.clip(1-p[mask],1e-15,1)))+
                    sub.severity.ge(3)*np.log(np.clip(q[mask],1e-15,1))+(~sub.severity.ge(3))*np.log(np.clip(1-q[mask],1e-15,1)),
                br=(p[mask]-sub.severity.ge(3))**2-(q[mask]-sub.severity.ge(3))**2,n=1)).groupby('week').sum()
            indices = np.random.default_rng(20261208).integers(0,len(work),size=(500,len(work)))
            intervals.append(dict(period=period,comparator=name,**{k:np.quantile(work[k].to_numpy()[indices].sum(axis=1)/work.n.to_numpy()[indices].sum(axis=1),[.025,.975]).tolist() for k in ['ll','br']}))
    table = pd.DataFrame(scores)
    table.to_csv(OUT/'scores.csv',index=False)
    overall = table[table.scope.eq('all')]
    overall.to_csv(OUT/'overall_scores.csv',index=False)
    write('paired_week_intervals.json',intervals)
    (OUT/'report.txt').write_text('\n'.join(['两档事故等级预测实验','',
        '目标为历史Severity1–2与3–4。六候选训练/校准/阈值/选模按2021年9月底、10月、11月、12月分段，后续2022逐季及2023Q1固定评价。',
        '标签审计见label_audit.csv，分角色样本见cohorts.json，逐条划分见roles.csv.gz。',
        '全流程使用天气合格队列，开始与结束限制及近似候选事件清除。缺首报快照与真实标签发布时间，历史数据此前已查看，属于探索性研究。',
        '60%召回与30%精确率为课程原型建议目标。原四分类与概率接口、所有历史结果有独立记录。',
        '候选',pd.DataFrame(candidates).round(5).to_string(index=False),'',
        f"选择{chosen['name']}，通过选择门槛={chosen['eligible']}。锁定在后续评价之前，未达标时保留研究参照。",'',
        overall.round(5).to_string(index=False),'',
        '所有阈值在11月确定并固定。比例基线阈值可能提示所有事故，需结合alert_fraction理解精确率与召回。',
        '来源、州分解见scores.csv。四级召回单列。周重采样区间只描述已查看历史数据。',
        '单次预测 python severity_binary.py --predict 请求JSON路径。请求格式沿用records数组、时间地点天气字段。',
        '复现 python severity_binary.py。完成运行保留，中断可复用保存候选。']),encoding='utf-8')
    assert sha256(OUT/'selection_lock.json') == lock_hash
    assert all(sha256(ROOT/path)==digest for path,digest in protocol['inputs'].items())
    assert sha256(Path(__file__))==protocol['code_sha256']
    write('verification.json',dict(inputs_unchanged=True,code_hash_matches=True,selection_locked_before_future=True,
        role_event_overlap=0,reload_prediction_parity=True,exploratory=True))
    print(overall.to_string(index=False),flush=True)


def predict(path):
    lock = json.loads((OUT/'selection_lock.json').read_text())
    model_path = OUT/f"{lock['selected']}_model.joblib"
    assert sha256(model_path)==lock['model_sha256']
    bundle = joblib.load(model_path)
    payload = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    raw = pd.DataFrame([validate_record(record,facilities=()) for record in payload['records']])
    p = bundle['model'].predict_proba(encode(raw,bundle['weather'],bundle['encoder']))[:,1]
    if bundle['probability_version']=='sigmoid':
        p = calibrated(bundle['calibrator'],p)
    print(json.dumps(dict(model=lock['selected'],research_only=True,accepted=lock['increment_candidate'] is not None,
        predictions=[dict(high_impact_probability=float(q),threshold=bundle['threshold'],predicted_group='3–4' if q>=bundle['threshold'] else '1–2') for q in p]),ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predict')
    args = parser.parse_args()
    predict(args.predict) if args.predict else main()
