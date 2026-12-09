"""Controlled weight comparison and one frozen simpler-model follow-up."""
from severity import ROOT, source_path
import gc
import json
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from severity_binary import choose_threshold, metrics
from severity_retrain import fit_inputs, encode
from severity_final_holdout import COLUMNS
from severity_source1 import score_bundle, matched_metrics
from severity_followup import queue_metric
from severity_queue_replay import simulate
from severity_stage234 import ROOT, sha256
from severity_workflow import cached_history, cleaned_rows, rolling_roles, linear_model, calibrated_bundle

OUT = ROOT/'Analysis/severity_simplification'
SOURCE = ROOT/'Analysis/severity_source1'
FOLLOWUP = ROOT/'Analysis/severity_followup'


def write(name, value):
    (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False,
        default=lambda x: x.item() if isinstance(x,np.generic) else str(x)), encoding='utf-8')


def make_model(family, weight, encoder):
    if family=='logistic':
        return linear_model(encoder,class_weight={0:1,1:weight})
    params = json.loads((SOURCE/'protocol.json').read_text())['params']
    params['scale_pos_weight'] = weight
    if family=='shallow':
        params.update(num_leaves=15,n_estimators=150)
    return lgb.LGBMClassifier(**params)


def fit_model(model, x, rows, family, encoder):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        if family=='logistic':
            model.fit(x,rows.severity.eq(4).astype(int))
        else:
            model.fit(x,rows.severity.eq(4).astype(int),categorical_feature=encoder.categorical)
    assert not any(isinstance(w.message,ConvergenceWarning) for w in caught)


def rolling(history):
    saved = pd.read_csv(FOLLOWUP/'model_scores.csv')
    saved = saved[saved.model.isin(['logistic','shallow','current'])].copy()
    saved['weight'] = saved.model.map({'logistic':1,'shallow':2,'current':2})
    saved['family'] = saved.model
    saved['candidate'] = saved.family+'_w'+saved.weight.astype(str)
    saved['reused'] = True
    results = saved.to_dict('records')
    for month in ['2021-04','2021-07','2021-10']:
        roles = rolling_roles(history,month)
        train,threshold_rows,evaluation = (roles[name] for name in ['train','threshold','evaluation'])
        weather,encoder = fit_inputs(train)
        xs = {role:encode(rows,weather,encoder) for role,rows in roles.items()}
        for family,weight in [('logistic',2),('shallow',1),('current',1)]:
            model = make_model(family,weight,encoder)
            fit_model(model,xs['train'],train,family,encoder)
            probabilities = {role:model.predict_proba(x)[:,1] for role,x in xs.items()}
            threshold = choose_threshold(threshold_rows.severity.eq(4),probabilities['threshold'])
            for role,rows in roles.items():
                p = probabilities[role]
                oracle = choose_threshold(rows.severity.eq(4),p)
                results.append(dict(fold=month,family=family,weight=weight,candidate=f'{family}_w{weight}',
                    role=role,threshold=threshold,reused=False,
                    diagnostic_precision60=metrics(rows,p,oracle)['precision'],**metrics(rows,p,threshold)))
            print('Controlled comparison',month,family,weight,flush=True)
        del xs,model,weather,encoder
        gc.collect()
    table = pd.DataFrame(results)
    table.to_csv(OUT/'rolling_scores.csv',index=False)
    selection = table[table.role.eq('evaluation')].groupby(['candidate','family','weight'],as_index=False).agg(
        mean_ap=('ap','mean'),mean_precision=('precision','mean'),mean_recall=('recall','mean'),
        mean_precision60=('diagnostic_precision60','mean'))
    selection = selection.sort_values(['mean_ap','mean_precision60','candidate'],ascending=[False,False,True])
    selection.to_csv(OUT/'development_selection.csv',index=False)
    return selection.iloc[0]


def queue_check(rows, probabilities):
    old = pd.read_csv(FOLLOWUP/'2023Q1_queue.csv.gz')
    fifo = old[old.service_minutes.eq(15)&old.policy.eq('fifo')].copy()
    meta = rows.set_index('base_row').loc[fifo.base_row]
    fifo['state'] = meta.state.to_numpy()
    fifo['county'] = meta.county.to_numpy()
    fifo['timezone'] = meta.timezone.to_numpy()
    fifo['shift'] = meta.start_time.dt.floor('8h').to_numpy()
    mapping = pd.Series(probabilities,index=rows.base_row)
    fifo['priority'] = mapping.loc[fifo.base_row].to_numpy()
    completion = np.full(len(fifo),np.nan)
    fifo = fifo.reset_index(drop=True)
    for _,g in fifo.groupby(['state','county','timezone','shift']):
        assert g.stop.nunique()==1
        result,_,_ = simulate(g.arrival.to_numpy(),g.priority.to_numpy(),g.base_row.to_numpy(),15,float(g.stop.iloc[0]))
        assert np.isfinite(result).sum()==g.completion.notna().sum()
        completion[g.index] = result
    selected = fifo.assign(completion=completion)
    selected[['base_row','arrival','stop','completion','grade']].to_csv(OUT/'2023Q1_queue.csv.gz',index=False)
    baselines = pd.read_csv(FOLLOWUP/'queue_scores.csv')
    baselines = baselines[baselines.period.eq('2023Q1')&baselines.service_minutes.eq(15)]
    pd.concat([baselines,pd.DataFrame([dict(period='2023Q1',service_minutes=15,policy='simplified',**queue_metric(selected))])]).to_csv(OUT/'queue_scores.csv',index=False)
    four = fifo.grade.eq(4).to_numpy()
    write('queue_changes.json',dict(earlier=int((four&(completion<fifo.completion)).sum()),
        later=int((four&(completion>fifo.completion)).sum()),
        rescued=int((four&fifo.completion.isna()&np.isfinite(completion)).sum()),
        displaced=int((four&fifo.completion.notna()&~np.isfinite(completion)).sum())))


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'protocol.json').exists():
        raise FileExistsError('Preserve completed or interrupted experiment')
    source_protocol = json.loads((SOURCE/'protocol.json').read_text())
    inputs = {**source_protocol['inputs'],str((FOLLOWUP/'model_scores.csv').relative_to(ROOT)):sha256(FOLLOWUP/'model_scores.csv'),
        str((SOURCE/'model.joblib').relative_to(ROOT)):sha256(SOURCE/'model.joblib'),
        'severity_workflow.py':sha256(source_path('severity_workflow.py'))}
    write('protocol.json',dict(code_sha256=sha256(Path(__file__)),inputs=inputs,
        comparison='Same Source1 grade2/4 rows, frozen B28 and Apr/Jul/Oct threshold folds; logistic/shallow/current each weight1 and2',
        reuse='Reuse previous identical logistic weight1 and tree weight2 scores; train missing3 per fold, nine new fits',
        selection='Highest unweighted mean AP across three next-month evaluation folds, tie mean diagnostic precision60 then candidate name; exploratory, previously viewed labels',
        final='Fresh train_A model and preprocessing, October sigmoid calibration, November raw/sigmoid choose both LL/Brier improved then threshold recall60 rule; lock before December and2022/2023 evaluation',
        queue='2023Q1 only, same saved county/local8h shifts, arrivals and15min capacity as prior replay, start-time arrival proxy and incomplete source/weather subset',
        status='No independent untouched test; source mapping and first snapshots unavailable; research only'))
    roles = pd.read_csv(ROOT/'Analysis/severity_binary/roles.csv.gz',usecols=['base_row','role','event_group'])
    history = cached_history()
    history = history[history.source.str.upper().eq('SOURCE1')&history.severity.isin([2,4])]
    history = history.merge(roles[roles.role.isin(['train_A','calibration','threshold','selection'])],on='base_row',validate='one_to_one')
    chosen = rolling(history)
    train = history[history.role.eq('train_A')].copy()
    october = history[history.role.eq('calibration')].copy()
    november = history[history.role.eq('threshold')].copy()
    weather,encoder = fit_inputs(train)
    model = make_model(chosen.family,int(chosen.weight),encoder)
    fit_model(model,encode(train,weather,encoder),train,chosen.family,encoder)
    bundle = calibrated_bundle(model,weather,encoder,october,november)
    version = bundle['probability_version']
    threshold = choose_threshold(november.severity.eq(4),score_bundle(bundle,november))
    bundle['threshold'] = threshold
    joblib.dump(bundle,OUT/'model.joblib',compress=3)
    bundle = joblib.load(OUT/'model.joblib')
    lock = dict(candidate=chosen.candidate,threshold=threshold,probability_version=version,
        model_sha256=sha256(OUT/'model.joblib'),protocol_sha256=sha256(OUT/'protocol.json'),research_only=True)
    write('selection_lock.json',lock)
    lock_hash = sha256(OUT/'selection_lock.json')
    print('Locked candidate',lock,flush=True)
    ids = pd.read_csv(SOURCE/'evaluation_rows.csv.gz')
    wanted = set(ids.loc[~ids.period.eq('2021Dec'),'base_row'])
    later = cleaned_rows(wanted,list(dict.fromkeys([*COLUMNS,'severity','source'])))
    later['start_time'] = pd.to_datetime(later.start_time,format='mixed')
    rows = pd.concat([history[history.role.eq('selection')],later],ignore_index=True).set_index('base_row').loc[ids.base_row].reset_index()
    rows['period'] = ids.period.to_numpy()
    for column in ['state','county']:
        rows[column] = rows[column].astype('string').str.strip().str.upper().fillna('UNKNOWN')
    with np.load(SOURCE/'predictions.npz') as previous:
        np.testing.assert_array_equal(rows.base_row,previous['base_row'])
        np.testing.assert_array_equal(rows.severity,previous['true'])
        old_p = previous['source1_specific']
        historical_p = previous['historical']
    p = score_bundle(bundle,rows)
    np.testing.assert_allclose(p[:5],score_bundle(bundle,rows.iloc[:5]),rtol=0,atol=1e-12)
    np.savez_compressed(OUT/'predictions.npz',base_row=rows.base_row.to_numpy(),true=rows.severity.to_numpy(),simplified=p)
    old_threshold = json.loads((SOURCE/'lock.json').read_text())['thresholds']['source1_specific']
    scores,matched = [],[]
    for period,g in rows.groupby('period',sort=True):
        positions = g.index.to_numpy()
        count = int((p[positions]>=threshold).sum())
        for name,prob,t in [('simplified',p[positions],threshold),('current',old_p[positions],old_threshold)]:
            scores.append(dict(period=period,method=name,**metrics(g,prob,t)))
            matched.append(dict(period=period,method=name,**matched_metrics(g,prob,count)))
        matched.append(dict(period=period,method='historical',**matched_metrics(g,historical_p[positions],count)))
    pd.DataFrame(scores).to_csv(OUT/'scores.csv',index=False)
    pd.DataFrame(matched).to_csv(OUT/'matched_alerts.csv',index=False)
    queue_check(rows,p)
    assert sha256(OUT/'selection_lock.json')==lock_hash
    assert all(sha256(ROOT/k)==v for k,v in inputs.items())
    assert sha256(Path(__file__))==json.loads((OUT/'protocol.json').read_text())['code_sha256']
    write('verification.json',dict(inputs_unchanged=True,code_hash_matches=True,selection_locked=True,
        same_evaluation_rows=True,batch_independent=True,queue_capacity_equal=True,reloaded_model_used=True))
    print(pd.DataFrame(scores).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
