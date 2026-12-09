"""Continuous verification-queue sensitivity and timestamped first-report intake audit."""
from severity import ROOT, source_path
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from severity_followup import queue_metric
from severity_queue_replay import simulate, timestamps
from severity_retrain import DATA
from severity_stage234 import ROOT, sha256
from severity_workflow import cleaned_rows

OUT = ROOT/'Analysis/severity_operational'
SOURCE = ROOT/'Analysis/severity_source1'
SIMPLE = ROOT/'Analysis/severity_simplification'


def write(name, value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,
        default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')


def validate_first_report(record):
    """Return actionable issues while preserving explicit unknown incident states."""
    required = ['provider','schema_version','incident_id','snapshot_id','first_received_at',
        'snapshot_received_at','prediction_at','target_grade','target_published_at','label_definition_version',
        'blocked_lanes','total_lanes','road_closed','vehicle_movable']
    issues = [f'missing {key}' for key in required if key not in record or record[key] is None or record[key]=='']
    if issues:
        return issues
    times = {}
    for key in ['first_received_at','snapshot_received_at','prediction_at','target_published_at']:
        try:
            value = pd.Timestamp(record[key])
            if pd.isna(value) or value.tzinfo is None:
                raise ValueError('UTC offset required')
            times[key] = value.tz_convert('UTC')
        except (ValueError,TypeError):
            issues.append(f'invalid timestamp or missing UTC offset {key}')
    if len(times)==4:
        if times['first_received_at']>times['snapshot_received_at']:
            issues.append('snapshot predates first receipt')
        if times['snapshot_received_at']>times['prediction_at']:
            issues.append('input snapshot received after prediction')
        if times['target_published_at']<times['first_received_at']:
            issues.append('target published before first receipt, verify target provenance')
    for key,minimum in [('blocked_lanes',0),('total_lanes',1)]:
        value = record[key]
        if value!='unknown' and (isinstance(value,bool) or not isinstance(value,int) or value<minimum):
            issues.append(f'invalid {key}, use integer or unknown')
    blocked,total = record['blocked_lanes'],record['total_lanes']
    if type(blocked) is int and type(total) is int and blocked>total:
        issues.append('blocked lanes exceed total lanes')
    if record['road_closed'] not in ['yes','no','unknown']:
        issues.append('invalid road_closed')
    if record['vehicle_movable'] not in ['all','some','none','unknown']:
        issues.append('invalid vehicle_movable')
    if type(record['target_grade']) is not int or record['target_grade'] not in [2,4]:
        issues.append('target_grade must be2 or4 for this comparison')
    return issues


def audit_file(path):
    records = [json.loads(line) for line in Path(path).read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    results = []
    seen = set()
    for number,record in enumerate(records,1):
        issues = validate_first_report(record)
        identity = tuple(str(record.get(key,'')) for key in ['provider','schema_version','incident_id','snapshot_id'])
        if identity in seen:
            issues.append('duplicate provider/event/snapshot identity')
        seen.add(identity)
        results.append(dict(line=number,incident_id=record.get('incident_id'),issues=issues))
    print(json.dumps(dict(records=len(records),valid=sum(not r['issues'] for r in results),results=results),ensure_ascii=False,indent=2))


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'protocol.json').exists():
        raise FileExistsError('Preserve existing operational experiment')
    inputs = [SOURCE/'evaluation_rows.csv.gz',SOURCE/'predictions.npz',SIMPLE/'predictions.npz',DATA,source_path('severity_workflow.py')]
    hashes = {str(p.relative_to(ROOT)):sha256(p) for p in inputs}
    write('protocol.json',dict(code_sha256=sha256(Path(__file__)),inputs=hashes,
        period='2021Dec01 through2023Mar31, continuous across local shifts and quarter boundaries, December provides warmup',
        policies=['fifo','historical','current','simplified'],service_minutes=[5,15,30],
        assumptions='One hypothetical reviewer continuously available per state/county/timezone; nonpreemptive; no travel; empty initial queue; backlog persists; fixed capacity, local Apr01 endpoint',
        evaluation='Previously frozen scores and weather-eligible Source1 grade2/4 rows only; no retraining; no actual arrival/personnel data; start_time arrival proxy',
        metrics='Metrics grouped by arrival quarter, followup allowed until local Apr01; relative waits rounded1e-8min; paired earlier/later and unfinished',
        status='Exploratory sensitivity check, incomplete eligible subset, supports no actual staffing estimate'))
    rows = pd.read_csv(SOURCE/'evaluation_rows.csv.gz',parse_dates=['start_time'])
    with np.load(SOURCE/'predictions.npz') as old,np.load(SIMPLE/'predictions.npz') as new:
        np.testing.assert_array_equal(rows.base_row,old['base_row'])
        np.testing.assert_array_equal(rows.base_row,new['base_row'])
        rows['grade'] = old['true']
        rows['current'] = old['source1_specific']
        rows['historical'] = old['historical']
        rows['simplified'] = new['simplified']
    rows = rows.merge(cleaned_rows(rows.base_row,['timezone'],300000),on='base_row',validate='one_to_one')
    utc = timestamps(rows)
    invalid = int(utc.isna().sum())
    rows['utc'] = utc
    rows = rows[utc.notna()].reset_index(drop=True)
    epoch = pd.Timestamp('2021-12-01',tz='UTC')
    rows['arrival'] = (rows.utc-epoch).dt.total_seconds()/60
    completions = {(minutes,policy):np.full(len(rows),np.nan) for minutes in [5,15,30]
        for policy in ['fifo','historical','current','simplified']}
    stops = np.empty(len(rows))
    county_results = []
    for (state,county,zone),g in rows.groupby(['state','county','timezone']):
        stop = (pd.Timestamp('2023-04-01').tz_localize(zone).tz_convert('UTC')-epoch).total_seconds()/60
        stops[g.index] = stop
        for minutes in [5,15,30]:
            counts = []
            for policy in ['fifo','historical','current','simplified']:
                priority = np.zeros(len(g)) if policy=='fifo' else g[policy].to_numpy()
                completed,pending,contested = simulate(g.arrival.to_numpy(),priority,g.base_row.to_numpy(),minutes,stop)
                assert (completed[np.isfinite(completed)]>=g.arrival.to_numpy()[np.isfinite(completed)]+minutes-1e-8).all()
                completions[minutes,policy][g.index] = completed
                counts.append(int(np.isfinite(completed).sum()))
                county_results.append(dict(state=state,county=county,timezone=zone,service_minutes=minutes,
                    policy=policy,n=len(g),completed=counts[-1],peak_pending=pending,contested=contested))
            assert len(set(counts))==1
    rows['stop'] = stops
    scores,changes = [],[]
    for period,g in rows.groupby('period',sort=True):
        positions = g.index.to_numpy()
        saved = {'base_row':g.base_row.to_numpy(),'grade':g.grade.to_numpy(),'arrival':g.arrival.to_numpy(),'stop':g.stop.to_numpy()}
        for minutes in [5,15,30]:
            fifo = completions[minutes,'fifo'][positions]
            four = g.grade.eq(4).to_numpy()
            for policy in ['fifo','historical','current','simplified']:
                completion = completions[minutes,policy][positions]
                scores.append(dict(period=period,service_minutes=minutes,policy=policy,**queue_metric(g.assign(completion=completion))))
                saved[f'{minutes}_{policy}'] = completion
                if policy!='fifo':
                    changes.append(dict(period=period,service_minutes=minutes,policy=policy,
                        earlier=int((four&(completion<fifo)).sum()),later=int((four&(completion>fifo)).sum()),
                        rescued=int((four&~np.isfinite(fifo)&np.isfinite(completion)).sum()),
                        displaced=int((four&np.isfinite(fifo)&~np.isfinite(completion)).sum())))
        np.savez_compressed(OUT/f'{period}_completion.npz',**saved)
        print('Continuous replay',period,flush=True)
    pd.DataFrame(scores).to_csv(OUT/'scores.csv',index=False)
    pd.DataFrame(changes).to_csv(OUT/'paired_changes.csv',index=False)
    pd.DataFrame(county_results).to_csv(OUT/'county_capacity.csv',index=False)
    write('cohort.json',dict(n=len(rows),invalid_clock=invalid,jurisdictions=rows.groupby(['state','county','timezone']).ngroups))
    assert all(sha256(ROOT/k)==v for k,v in hashes.items())
    assert sha256(Path(__file__))==json.loads((OUT/'protocol.json').read_text())['code_sha256']
    write('verification.json',dict(inputs_unchanged=True,code_hash_matches=True,identical_arrivals=True,
        same_total_capacity=True,backlog_retained_across_shifts=True,backlog_retained_across_quarters=True,
        independent_evaluation=False,real_staffing=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-first-reports',metavar='JSONL')
    args = parser.parse_args()
    audit_file(args.audit_first_reports) if args.audit_first_reports else main()
