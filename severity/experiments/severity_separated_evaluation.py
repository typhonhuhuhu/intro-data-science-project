"""Step 3: freeze, fit calibration, select on a later block, evaluate once later.

python -u severity_separated_evaluation.py
Only historical development caches are read. Completed output cannot be overwritten.
"""
from severity import ROOT, source_path
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from severity_stage234 import ROOT, sha256
from severity_calibration import ProbabilityCalibrator
from severity_feature_comparison import details
from severity_diagnostic12 import prior, block_interval
from severity_source_probability import ends_for_history

OUT=ROOT/'Analysis/severity_separated_evaluation'
REF=ROOT/'Analysis/severity_diagnostic12'
FEATURE=ROOT/'Analysis/severity_feature_comparison'
EPS=1e-12
CANDIDATES=['B_raw','B_temperature','D_raw','D_temperature']
BASELINES=['training_prior','recent90_training_prior','calibration_prior','recent90_calibration_prior']
SCHEDULE=[dict(fold='2020Q4',train_before='2020-10-01',selection_start='2020-11-01',evaluation_start='2020-12-01',stop='2021-01-01'),
          dict(fold='2021',train_before='2021-01-01',selection_start='2021-07-01',evaluation_start='2021-10-01',stop='2022-01-01')]


def dump(name,value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,
        default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')


def partition(meta,ends,schedule):
    """Ends affect only earlier fit/selection rows; evaluation membership is start-only."""
    first,sel,ev,stop=[pd.Timestamp(schedule[k]) for k in ['train_before','selection_start','evaluation_start','stop']]
    times=pd.to_datetime(meta.start_time)
    assert times.ge(first).all() and times.lt(stop).all()
    ready=pd.to_datetime(ends)
    evaluation=times.ge(ev).to_numpy()
    selection_window=(times.ge(sel)&times.lt(ev)).to_numpy()
    selection=selection_window&ready.lt(ev).to_numpy()&~meta.event_group.isin(meta.loc[evaluation,'event_group']).to_numpy()
    # Purge calibration against both later nominal windows, including discarded rows.
    future=times.ge(sel).to_numpy()
    calibration_window=times.lt(sel).to_numpy()
    calibration=calibration_window&ready.lt(sel).to_numpy()&~meta.event_group.isin(meta.loc[future,'event_group']).to_numpy()
    masks=dict(calibration=calibration,selection=selection,evaluation=evaluation)
    for i,(name,mask) in enumerate(masks.items()):
        assert mask.any(),name+' empty'
        for other in list(masks)[i+1:]:
            assert not (mask&masks[other]).any()
            assert not set(meta.loc[mask,'event_group'])&set(meta.loc[masks[other],'event_group'])
    return masks


def loss_pair(y,p):
    assert len(y)>0 and p.shape==(len(y),4)
    assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1)
    # Same clipping semantics as sklearn multinomial log_loss for float64.
    return dict(log_loss=float(-np.log(np.clip(p[np.arange(len(y)),y-1],np.finfo(float).eps,1)).mean()),
                brier=float(np.mean(np.sum((p-(y[:,None]==np.arange(1,5)))**2,axis=1))))


def freeze_selection(y,probabilities,baselines,sources):
    """No calibration or evaluation labels are accepted by this selector."""
    assert set(probabilities)==set(CANDIDATES) and set(baselines)==set(BASELINES)
    scores={name:loss_pair(y,p) for name,p in {**probabilities,**baselines}.items()}
    gates={}; eligible=[]; admissible=[]
    for name,p in probabilities.items():
        raw=probabilities[name.split('_')[0]+'_raw']
        group_checks=[]
        for source in sorted(set(sources)):
            m=sources==source
            if m.sum()<200:
                group_checks.append(dict(source=source,n=int(m.sum()),assessed=False,passed=None))
                continue
            r,c=loss_pair(y[m],raw[m]),loss_pair(y[m],p[m])
            group_checks.append(dict(source=source,n=int(m.sum()),assessed=True,
                passed=bool(c['log_loss']<=r['log_loss']+EPS and c['brier']<=r['brier']+EPS)))
        preserve=bool(np.array_equal(p.argmax(1),raw.argmax(1)))
        no_regression=all(scores[name][k]<=loss_pair(y,raw)[k]+EPS for k in ['log_loss','brier'])
        correction_pass=preserve and no_regression and all(g['passed'] for g in group_checks if g['assessed'])
        baseline_pass=all(scores[name][k]<=scores[b][k]+EPS for b in BASELINES for k in ['log_loss','brier'])
        if correction_pass: admissible.append(name)
        if correction_pass and baseline_pass: eligible.append(name)
        gates[name]=dict(correction_pass=correction_pass,preserves_own_raw_argmax=preserve,
            baseline_pass=baseline_pass,source_checks=group_checks)
    def order(name):
        return (scores[name]['log_loss'],scores[name]['brier'],28 if name.startswith('B') else 40,
                0 if name.endswith('_raw') else 1,name)
    # Exact lexicographic ordering: no hidden practically-equivalent margin.
    ranking=sorted(admissible,key=order)
    winner=sorted(eligible,key=order)[0] if eligible else None
    reference=winner or ranking[0]
    return dict(increment_candidate=winner,research_reference=reference,ranking=ranking,
        gate_results=gates,selection_losses=scores,
        status='baseline_screen_passed_on_selection_only' if winner else 'no_increment_candidate_on_selection;reference_only',
        production_accepted=False)


def protocol(protected):
    return dict(date='2026-12-08',version='separated_development_v1',scope='source_unknown_report_grade',
        schedule=SCHEDULE,candidates=CANDIDATES,baselines=BASELINES,
        candidate_reason='B best Brier;D best MacroF1 in step2. A/C remain feature diagnostics. Development-informed shortlist, not preregistration before all prior observations.',
        model_training='reuse frozen B/D274-round LightGBM bundles; train-only weather/vocabulary; no retraining after calibration/selection',
        calibration='one global temperature per B/D on calibration only;T in[.1,10],L-BFGS-B max200 ftol1e-11; no hyperparameter search; failure becomes identity with recorded reason',
        split='calibration end<selection_start, purge groups in either later nominal window;selection end<evaluation_start,purge evaluation groups; evaluation uses start only; inherited base-training purge retained',
        availability='end time is only historical label-ready proxy; no actual publication chain; retrospective purge uses future unlabeled time/location metadata, not online event identification',
        correction_gate='selection only; require same argmax as own raw for every row; overall LL/Brier<=own raw and each observed source n>=200 LL/Brier<=own raw; numeric epsilon1e-12 only. Source checks are global offline veto, never Source-conditional inference.',
        sparse_support='source n<200 flagged unassessed; grade positive counts<30 flagged sparse (reporting convention, not power/acceptance threshold). No deployment/rare-class reliability assertion.',
        increment_gate='selection LL and Brier no worse than EACH of four probability baselines; no arbitrary loss/recall business tolerance. Unmet gate gives no_increment_candidate, never promote a convenient score.',
        ranking='eligible: ascending LL,Brier,feature_count,raw_before_temperature,name; no epsilon ranking tie. If none: reference by same order among correction-admissible candidates, labelled reference_only.',
        baselines_information='training/recent90_training priors use base-train labels only;calibration/recent90_calibration priors use only eligible calibration labels;all frozen before selection/evaluation;0.5 per-class smoothing;no source priors in primary comparison',
        evaluation='write per-fold locked selection JSON and hash BEFORE scoring evaluation labels;freeze candidate/calibrator/baselines;evaluate all candidates diagnostically but never reselect by evaluation;report LL/Brier/MacroF1,per-class TP/FN/FP/precision/recall/F1/AP,sources,months,coverage,500 paired calendar-week intervals',
        continuation='only if a preselected increment candidate has LL/Brier nonregression vs every baseline on evaluation in BOTH windows and is supported by descriptive paired intervals may it proceed as an incremental research candidate; otherwise retain reference-only outcome. Even pass is not deployment or independent proof.',
        confirmation='2020Q4/2021 repeatedly inspected; temporal separation fixes within-run fit/selection reuse but cannot unsee prior outcomes; do not load/score2022/2023 in step3. Final test only after step4 locks one recipe and snapshot;score2022 and2023 separately and pooled with same frozen model, no test-label updates/reselection. Failure closes this iteration or requires new confirmation data.',
        changes='no class-bias/source correction, thresholds, oversampling,weights or class merges; no default API replacement',
        code_sha256=sha256(Path(__file__)),protected=protected)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists(): raise FileExistsError('Preserve frozen run; never overwrite/revise protocol after results')
    refs=[ROOT/'Analysis/severity_runtime/runtime.joblib',FEATURE/'protocol.json',FEATURE/'verification.json',
          source_path('severity_calibration.py'),source_path('severity_feature_comparison.py'),source_path('severity_diagnostic12.py'),
          source_path('severity_source_probability.py'),ROOT/'Analysis/severity_rolling/cache_index.json']
    for fold in ['2020Q4','2021']:
        refs += [REF/f'{fold}_predictions.npz',REF/f'{fold}_evaluation_rows.csv.gz',REF/f'{fold}_model.joblib',
                 FEATURE/f'{fold}_B_predictions.npz',FEATURE/f'{fold}_B_model.joblib',FEATURE/f'{fold}_train_base_rows.npy']
    frozen={str(p.relative_to(ROOT)):sha256(p) for p in refs}
    dump('protocol.json',protocol(frozen)); protocol_hash=sha256(OUT/'protocol.json')
    print('Protocol frozen before calibration, selection and evaluation',flush=True)
    index=json.loads((ROOT/'Analysis/severity_rolling/cache_index.json').read_text())
    assert all(int(year)<=2021 for year in index)
    ends=ends_for_history(); records=[]; audits=[]; intervals=[]; parameters=[]; outcomes=[]
    for schedule in SCHEDULE:
        fold=schedule['fold']
        meta=pd.read_csv(REF/f'{fold}_evaluation_rows.csv.gz',parse_dates=['start_time'])
        original=np.load(REF/f'{fold}_predictions.npz'); b=np.load(FEATURE/f'{fold}_B_predictions.npz')
        for z in [original,b]:
            np.testing.assert_array_equal(z['base_row'],meta.base_row)
            np.testing.assert_array_equal(z['true'],meta.severity)
        trainids=np.load(FEATURE/f'{fold}_train_base_rows.npy')
        assert not np.isin(meta.base_row,trainids).any()
        rowends=ends.reindex(meta.base_row).reset_index(drop=True)
        assert rowends.notna().all()
        masks=partition(meta,rowends,schedule)
        yc=meta.loc[masks['calibration'],'severity'].to_numpy(dtype=int)
        ys=meta.loc[masks['selection'],'severity'].to_numpy(dtype=int)
        raw={'B':b['probabilities'],'D':original['model']}
        probabilities={}; calibration_states={}
        for feature,p in raw.items():
            name=feature+'_raw'; probabilities[name]=p
            try:
                fit=ProbabilityCalibrator('temperature').fit(p[masks['calibration']],yc)
                q=fit.transform(p); reason=None
            except RuntimeError as exc:
                fit=None; q=p.copy(); reason=str(exc)
            assert np.array_equal(q.argmax(1),p.argmax(1))
            joblib.dump(fit,OUT/f'{fold}_{feature}_temperature.joblib',compress=3)
            re=joblib.load(OUT/f'{fold}_{feature}_temperature.joblib')
            sample=p[masks['selection']][:30]
            check=sample if re is None else re.transform(sample)
            np.testing.assert_allclose(check,q[masks['selection']][:30],rtol=1e-12,atol=1e-12)
            probabilities[feature+'_temperature']=q
            calibration_states[feature]=dict(temperature=float(np.exp(fit.theta_[0])) if fit else 1.,fallback_reason=reason,
                count=len(yc),calibrator_sha256=sha256(OUT/f'{fold}_{feature}_temperature.joblib'))
        calmeta=meta.loc[masks['calibration']]
        recent=calmeta.start_time.ge(pd.Timestamp(schedule['selection_start'])-pd.Timedelta(days=90)).to_numpy()
        assert recent.any()
        baselines={'training_prior':original['training_prior'], 'recent90_training_prior':original['recent90_prior'],
            'calibration_prior':np.tile(prior(yc),(len(meta),1)),
            'recent90_calibration_prior':np.tile(prior(yc[recent]),(len(meta),1))}
        selection=freeze_selection(ys,{n:p[masks['selection']] for n,p in probabilities.items()},
            {n:p[masks['selection']] for n,p in baselines.items()},meta.loc[masks['selection'],'source'].to_numpy())
        selection.update(fold=fold,protocol_sha256=protocol_hash,calibration_states=calibration_states,
            selection_rows_sha256=__import__('hashlib').sha256(meta.loc[masks['selection'],'base_row'].to_numpy().tobytes()).hexdigest())
        lock=f'{fold}_selection_lock.json';dump(lock,selection); lockhash=sha256(OUT/lock)
        print(f'{fold}: locked {selection["research_reference"]}; increment={selection["increment_candidate"]}',flush=True)
        # Evaluation labels enter scoring only AFTER the selection snapshot is written.
        manifest=meta[['base_row','task_row','event_group','source','start_time']].copy()
        manifest['end_time']=rowends; manifest['role']='excluded'
        for role,mask in masks.items(): manifest.loc[mask,'role']=role
        manifest.to_csv(OUT/f'{fold}_roles.csv.gz',index=False)
        counts={}
        for role,mask in masks.items():
            y=meta.loc[mask,'severity'].to_numpy(dtype=int)
            counts[role]=dict(n=int(mask.sum()),classes=np.bincount(y,minlength=5)[1:].tolist(),
                sparse_classes=[k for k in range(1,5) if (y==k).sum()<30],
                source_counts=meta.loc[mask,'source'].value_counts().to_dict(),
                max_end=str(rowends[mask].max()),min_start=str(meta.loc[mask,'start_time'].min()),max_start=str(meta.loc[mask,'start_time'].max()))
            if role=='calibration': continue
            for name,p in {**probabilities,**baselines}.items():
                scopes=[('all',np.ones(len(meta),bool))]
                scopes += [('source:'+s,meta.source.eq(s).to_numpy()) for s in sorted(meta.source.unique())]
                scopes += [('month:'+m,meta.start_time.dt.strftime('%Y-%m').eq(m).to_numpy()) for m in sorted(meta.start_time.dt.strftime('%Y-%m').unique())]
                for scope,submask in scopes:
                    use=mask&submask
                    if not use.any(): continue
                    records.append(dict(fold=fold,role=role,method=name,scope=scope,**details(meta.loc[use,'severity'].to_numpy(dtype=int),p[use])))
        ev=masks['evaluation']; ye=meta.loc[ev,'severity'].to_numpy(dtype=int)
        chosen=selection['research_reference']; pe=probabilities[chosen][ev]
        comparisons={n:p[ev] for n,p in baselines.items()}
        comparisons['own_raw']=probabilities[chosen.split('_')[0]+'_raw'][ev]
        fold_intervals=[]
        for name,refp in comparisons.items():
            fold_intervals.append(dict(fold=fold,candidate=chosen,reference=name,**block_interval(ye,pe,refp,meta.loc[ev,'start_time'])))
        intervals.extend(fold_intervals)
        np.savez_compressed(OUT/f'{fold}_evaluation.npz',base_row=meta.loc[ev,'base_row'].to_numpy(),true=ye,
            **{n:p[ev] for n,p in {**probabilities,**baselines}.items()})
        chosenmetrics=loss_pair(ye,pe)
        evaluation_pass=all(chosenmetrics[k]<=loss_pair(ye,baselines[n][ev])[k]+EPS for n in BASELINES for k in ['log_loss','brier'])
        interval_pass=all(r[k][1]<=EPS for r in fold_intervals if r['reference'] in BASELINES for k in ['ll','br'])
        outcome=dict(fold=fold,research_reference=chosen,increment_candidate=selection['increment_candidate'],
            locked_selection_sha256=lockhash,evaluation_baseline_screen_pass=evaluation_pass,
            descriptive_interval_screen_pass=interval_pass,
            eligible_for_increment_confirmation=bool(selection['increment_candidate'] and evaluation_pass and interval_pass),production_accepted=False)
        outcomes.append(outcome);parameters.append(dict(fold=fold,**calibration_states))
        audits.append(dict(fold=fold,counts=counts,excluded=int((manifest.role=='excluded').sum()),
            calibration_window_excluded=int((meta.start_time.lt(schedule['selection_start']).to_numpy()&~masks['calibration']).sum()),
            selection_window_excluded=int(((meta.start_time.ge(schedule['selection_start'])&meta.start_time.lt(schedule['evaluation_start'])).to_numpy()&~masks['selection']).sum()),
            groups_pairwise_disjoint=True,base_training_ids_disjoint=True))
        assert sha256(OUT/lock)==lockhash
        print(f'{fold}: evaluation complete; baseline screen={evaluation_pass}',flush=True)
    pd.DataFrame(records).to_csv(OUT/'scores.csv',index=False)
    pd.DataFrame(records).query("scope=='all'").to_csv(OUT/'overall_scores.csv',index=False)
    dump('cohort_audit.json',audits);dump('calibration_parameters.json',parameters)
    dump('paired_week_intervals.json',intervals);dump('outcomes.json',outcomes)
    assert all(sha256(ROOT/p)==h for p,h in frozen.items())
    assert sha256(Path(__file__))==json.loads((OUT/'protocol.json').read_text())['code_sha256']
    assert sha256(OUT/'protocol.json')==protocol_hash
    dump('verification.json',dict(protected_hashes_unchanged=True,protocol_hash_matches=True,code_hash_matches=True,
        roles_and_candidate_groups_disjoint=True,correction_argmax_preserved=True,reload_parity=True,
        selection_locked_before_evaluation_scoring=True,evaluation_did_not_change_lock=True,
        test_rows_loaded=False,independent_confirmation=False,default_api_replaced=False))
    print('Step3 completed',flush=True)


if __name__=='__main__': main()
