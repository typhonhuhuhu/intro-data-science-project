"""Fixed rolling model diagnosis, first-report audit and county/shift replay."""
from severity import ROOT, source_path
import gc
import json
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from severity_binary import choose_threshold, metrics
from severity_retrain import fit_inputs, encode
from severity_queue_replay import simulate, timestamps, metric
from severity_stage234 import ROOT, sha256
from severity_workflow import cached_history, cleaned_rows, rolling_roles, linear_model

OUT = ROOT / 'Analysis/severity_followup'
SOURCE = ROOT / 'Analysis/severity_source1'


def write(name, value):
    (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
        default=lambda x: x.item() if isinstance(x, np.generic) else str(x), allow_nan=False), encoding='utf-8')


def diagnosis(history):
    params = json.loads((SOURCE/'protocol.json').read_text())['params']
    results, cohorts, cases = [], [], []
    for threshold_month in ['2021-04', '2021-07', '2021-10']:
        roles = rolling_roles(history,threshold_month)
        train,threshold_rows,evaluation = (roles[name] for name in ['train','threshold','evaluation'])
        for name, rows in roles.items():
            cohorts.append(dict(fold=threshold_month, role=name, n=len(rows), four=int(rows.severity.eq(4).sum())))
        assert not set(train.event_group) & set(pd.concat([threshold_rows, evaluation]).event_group)
        weather, encoder = fit_inputs(train)
        xs = {name: encode(rows, weather, encoder) for name, rows in roles.items()}
        linear = linear_model(encoder)
        models = {'logistic': linear,
            'current': lgb.LGBMClassifier(**params),
            'shallow': lgb.LGBMClassifier(**{**params, 'num_leaves': 15, 'n_estimators': 150}),
            'deeper': lgb.LGBMClassifier(**{**params, 'num_leaves': 63, 'min_child_samples': 100, 'n_estimators': 400})}
        for name, model in models.items():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', ConvergenceWarning)
                if name == 'logistic':
                    model.fit(xs['train'], train.severity.eq(4).astype(int))
                else:
                    model.fit(xs['train'], train.severity.eq(4).astype(int), categorical_feature=encoder.categorical)
            probabilities = {role: model.predict_proba(x)[:, 1] for role, x in xs.items()}
            threshold = choose_threshold(threshold_rows.severity.eq(4), probabilities['threshold'])
            for role, rows in roles.items():
                p = probabilities[role]
                oracle = choose_threshold(rows.severity.eq(4), p)
                oracle_metrics = metrics(rows, p, oracle)
                results.append(dict(fold=threshold_month, model=name, role=role, threshold=threshold,
                    diagnostic_precision60=oracle_metrics['precision'], diagnostic_recall=oracle_metrics['recall'],
                    convergence_warning=any(isinstance(w.message, ConvergenceWarning) for w in caught),
                    **metrics(rows, p, threshold)))
            if name == 'current':
                # Find observable near-neighbours for deterministic error examples.
                evaluation = evaluation.assign(probability=probabilities['evaluation'])
                fp = evaluation[evaluation.severity.eq(2) & evaluation.probability.ge(threshold)]
                fn = evaluation[evaluation.severity.eq(4) & evaluation.probability.lt(threshold)]
                for row in fp.sort_values(['probability', 'base_row'], ascending=[False, True]).head(30).itertuples():
                    matches = fn[fn.state.eq(row.state) & fn.county.eq(row.county)]
                    if matches.empty:
                        continue
                    distance = ((matches.start_lat-row.start_lat)**2 + (matches.start_lng-row.start_lng)**2)**.5
                    hours = (matches.start_time-row.start_time).abs().dt.total_seconds()/3600
                    candidate = matches.loc[(distance <= .02) & (hours <= 168)]
                    if candidate.empty:
                        continue
                    other = candidate.loc[(distance.loc[candidate.index] + hours.loc[candidate.index]/168).idxmin()]
                    for kind, record in [('false_positive', pd.Series(row._asdict())), ('false_negative', other)]:
                        cases.append(dict(fold=threshold_month, pair=len(cases)//2, kind=kind,
                            **{c: record[c] for c in ['base_row','severity','probability','start_time','state','county',
                                'start_lat','start_lng','temperature_c','visibility_km','weather_condition']}))
                    if sum(c['fold']==threshold_month for c in cases) >= 10:
                        break
            print('Finished', threshold_month, name, flush=True)
        pd.DataFrame(results).to_csv(OUT/'model_scores.csv', index=False)
        pd.DataFrame(cohorts).to_csv(OUT/'rolling_cohorts.csv', index=False)
        pd.DataFrame(cases).to_csv(OUT/'error_pairs.csv', index=False)
        del xs, models, model, train, weather, encoder
        gc.collect()


def queue_metric(frame):
    """Use relative times rounded to 0.6 microseconds for deadline comparisons."""
    relative = frame.assign(
        completion=(frame.completion-frame.arrival).round(8),
        stop=(frame.stop-frame.arrival).round(8),
        arrival=0.)
    return metric(relative)


def replay():
    rows = pd.read_csv(SOURCE/'evaluation_rows.csv.gz', parse_dates=['start_time'])
    with np.load(SOURCE/'predictions.npz') as saved:
        np.testing.assert_array_equal(rows.base_row, saved['base_row'])
        rows['severity'] = saved['true']
        rows['model'] = saved['source1_specific']
        rows['historical'] = saved['historical']
    rows = rows.merge(cleaned_rows(rows.base_row,['timezone'],300000),on='base_row',validate='one_to_one')
    utc = timestamps(rows)
    write('queue_cohort.json', dict(before=len(rows), invalid_clock=int(utc.isna().sum()),
        after=int(utc.notna().sum())))
    rows = rows.loc[utc.notna()].copy()
    rows['utc'] = utc.loc[rows.index]
    # Local shifts 00-08, 08-16, 16-24. UTC arithmetic preserves DST elapsed time.
    rows['shift'] = rows.start_time.dt.floor('8h')
    scores, changes, counties = [], [], []
    for period, period_rows in rows.groupby('period', sort=True):
        period_rows = period_rows.reset_index(drop=True)
        arrivals = np.empty(len(period_rows))
        stops = np.empty(len(period_rows))
        completed = {(m,p): np.full(len(period_rows), np.nan) for m in [5,15,30] for p in ['fifo','historical','model']}
        for (state, county, zone, shift), group in period_rows.groupby(['state','county','timezone','shift']):
            start = pd.Timestamp(shift).tz_localize(zone, ambiguous='NaT', nonexistent='NaT')
            end = (pd.Timestamp(shift)+pd.Timedelta(hours=8)).tz_localize(zone, ambiguous='NaT', nonexistent='NaT')
            assert not pd.isna(start) and not pd.isna(end)
            arrival = (group.utc-start.tz_convert('UTC')).dt.total_seconds().to_numpy()/60
            stop = (end-start).total_seconds()/60
            assert (arrival >= 0).all() and (arrival < stop).all()
            positions = group.index.to_numpy()
            arrivals[positions] = arrival
            stops[positions] = stop
            for minutes in [5,15,30]:
                counts = []
                for policy in ['fifo','historical','model']:
                    priority = np.zeros(len(group)) if policy=='fifo' else group[policy].to_numpy()
                    completion, pending, contested = simulate(arrival, priority, group.base_row.to_numpy(), minutes, stop)
                    completed[minutes,policy][positions] = completion
                    counts.append(int(np.isfinite(completion).sum()))
                    counties.append(dict(period=period, state=state, county=county, timezone=zone, shift=shift,
                        service_minutes=minutes, policy=policy, contested=contested, peak_pending=pending,
                        n=len(group), completed=int(np.isfinite(completion).sum()),
                        verified_grade4=int((np.isfinite(completion) & group.severity.eq(4).to_numpy()).sum())))
                assert len(set(counts))==1
        base = pd.DataFrame(dict(base_row=period_rows.base_row, grade=period_rows.severity, arrival=arrivals, stop=stops))
        record = pd.concat([base.assign(completion=value, service_minutes=m, policy=p)
            for (m,p),value in completed.items()], ignore_index=True)
        record.to_csv(OUT/f'{period}_queue.csv.gz', index=False)
        for (minutes, policy), group in record.groupby(['service_minutes','policy']):
            scores.append(dict(period=period, service_minutes=minutes, policy=policy, **queue_metric(group)))
        for minutes in [5,15,30]:
            selected = record[record.service_minutes.eq(minutes)]
            pivot = selected.pivot(index='base_row', columns='policy', values='completion')
            meta = selected[selected.policy.eq('fifo')].set_index('base_row').loc[pivot.index]
            four = meta.grade.eq(4)
            for policy in ['model','historical']:
                changes.append(dict(period=period, service_minutes=minutes, policy=policy,
                    earlier=int((four & pivot[policy].lt(pivot.fifo)).sum()),
                    later=int((four & pivot[policy].gt(pivot.fifo)).sum()),
                    rescued=int((four & pivot.fifo.isna() & pivot[policy].notna()).sum()),
                    displaced=int((four & pivot.fifo.notna() & pivot[policy].isna()).sum())))
        print('Replayed',period,flush=True)
    pd.DataFrame(scores).to_csv(OUT/'queue_scores.csv',index=False)
    pd.DataFrame(changes).to_csv(OUT/'queue_changes.csv',index=False)
    pd.DataFrame(counties).to_csv(OUT/'shift_scores.csv.gz',index=False)


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'protocol.json').exists():
        raise FileExistsError('Preserve existing follow-up experiment')
    protected = [SOURCE/'predictions.npz', SOURCE/'model.joblib', SOURCE/'lock.json',
        ROOT/'Analysis/severity_binary/roles.csv.gz',source_path('severity_workflow.py')]
    hashes = {str(p.relative_to(ROOT)): sha256(p) for p in protected}
    write('protocol.json', dict(code_sha256=sha256(Path(__file__)), inputs=hashes,
        folds='Train expanding from 2020Oct, cutoff Apr/Jul/Oct2021; cutoff month threshold, next month evaluation',
        roles='Inherited train_A/calibration/threshold/selection IDs, future event purge retained; end before train/threshold cutoff; cross-role group purge',
        models='Logistic C1 standard numeric and onehot categorical, unweighted; current LGBM274/leaves31; shallow150/15; deeper400/63/minchild100. Tree weights2. No tuning or promotion.',
        preprocessing='Fresh training-only frozen weather and 28-feature vocabulary per fold; common to all models',
        metrics='AP, locked previous-month threshold; diagnostic optimal precision at recall60 on each role separately, in-sample values optimistic; weighted raw probabilities not comparable calibration claims',
        queue='Frozen Source1 model and historical scores, identical eligible arrivals; one virtual reviewer per state/county/timezone per local8h shift, empty queue each shift, unfinished discarded, fixed5/15/30min; start_time proxies arrival, no travel',
        limits='Exploratory already viewed historical data; incomplete weather/source subset; no actual report snapshots/personnel; no staffing recommendation'))
    roles = pd.read_csv(ROOT/'Analysis/severity_binary/roles.csv.gz', usecols=['base_row','role','event_group'])
    history = cached_history()
    history = history[history.source.str.upper().eq('SOURCE1') & history.severity.isin([2,4])]
    history = history.merge(roles[roles.role.isin(['train_A','calibration','threshold','selection'])],on='base_row',validate='one_to_one')
    diagnosis(history)
    del history
    gc.collect()
    replay()
    assert all(sha256(ROOT/path)==digest for path,digest in hashes.items())
    write('verification.json',dict(inputs_unchanged=True, code_hash_matches=sha256(Path(__file__))==json.loads((OUT/'protocol.json').read_text())['code_sha256'],
        event_roles_disjoint=True, capacity_equal=True, arrival_aware=True, independent_test=False))


if __name__=='__main__':
    main()
