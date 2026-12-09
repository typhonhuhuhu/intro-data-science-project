"""Matched grade1/2 diagnostics and frozen-pipeline purged temporal development checks."""
from severity import ROOT, source_path
import gc
import json
from pathlib import Path
import time
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from severity_runtime import FrozenWeather, ROOT
from severity_stage234 import FACILITIES, frame_base, sha256, SEED
from severity_class1 import CompactInputs
from severity_facilities import FacilityInputs
from severity_priority123 import predict_lgb
from severity_calibration import score

OUT=ROOT/'Analysis/severity_diagnostic12'

def dump(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')

def load():
    trace=pd.read_csv(ROOT/'Analysis/severity_stage234/trace.csv.gz').set_index('task_row')
    index=json.loads((ROOT/'Analysis/severity_rolling/cache_index.json').read_text())
    parts=[pd.read_pickle(ROOT/'Analysis/severity_rolling/raw_cache'/n) for names in index.values() for n in names]
    raw=pd.concat(parts,ignore_index=True).set_index('base_row'); del parts; gc.collect()
    frames=[]
    for split in ['train','val']:
        ids=np.load(ROOT/f'Analysis/severity_class1/{split}_rowids.npy')
        f=raw.loc[trace.loc[ids].base_row].reset_index()
        assert np.array_equal(f.severity,np.load(ROOT/f'Analysis/severity_class1/{split}_labels.npy'))
        flags=np.load(ROOT/f'Analysis/severity_facilities/{split}_features.npy',mmap_mode='r')
        for j,c in enumerate(FACILITIES): f[c]=flags[:,28+j].astype('int8')
        f['old_split']=split; f['task_row']=ids
        frames.append(f)
    del raw; gc.collect()
    f=pd.concat(frames,ignore_index=True)
    assert f.base_row.is_unique and f.start_time.max()<pd.Timestamp('2022-01-01')
    for c in ['source','state','county']: f[c]=f[c].astype('string').str.strip().str.casefold().fillna('__missing__')
    f['calendar_month']=f.start_time.dt.strftime('%Y-%m')
    f['season_month']=f.start_time.dt.month
    return f

def binary_score(y,p):
    return {'n':len(y),'class1_n':int(y.sum()),'prevalence':float(y.mean()),'ap':float(average_precision_score(y,p)),
            'auc':float(roc_auc_score(y,p)),'mean_p1_given_12':float(p.mean())}

def matched_diagnostics(f,bundle):
    results=[]; coverage=[]; differences=[]; selected=[]
    rng=np.random.default_rng(SEED)
    for split in ['train','val']:
        sub=f.loc[f.old_split.eq(split)].copy().reset_index(drop=True)
        x=np.load(ROOT/f'Analysis/severity_runtime/{split}_features.npy',mmap_mode='r')
        p=predict_lgb(bundle['model'],x,bundle['inputs'].columns)
        np.savez_compressed(OUT/f'original_{split}_scores.npz',base_row=sub.base_row.to_numpy(),p1=p[:,0],p2=p[:,1])
        sub['p12']=p[:,0]/np.maximum(p[:,0]+p[:,1],1e-15)
        for level,keys in [('county',['source','calendar_month','state','county']),('state',['source','calendar_month','state'])]:
            both=sub.loc[sub.severity.isin([1,2])]
            ix=[]; used1=0; eligible1=int((both.severity==1).sum()); strata=0
            for _,g in both.groupby(keys,observed=True,sort=True):
                one=g.index[g.severity.eq(1)].to_numpy(); two=g.index[g.severity.eq(2)].to_numpy()
                if not len(one) or not len(two): continue
                chosen=rng.choice(two,size=min(5*len(one),len(two)),replace=False)
                ix.extend(one); ix.extend(chosen); used1+=len(one); strata+=1
            m=sub.loc[ix]; y=m.severity.eq(1).to_numpy()
            coverage.append({'split':split,'match':level,'eligible_class1':eligible1,'matched_class1':used1,'class1_coverage':used1/eligible1,'strata':strata,'matched_class2':int((m.severity==2).sum())})
            results.append({'split':split,'match':level,**binary_score(y,m.p12.to_numpy())})
            selected.append(m[['base_row','severity','source','calendar_month','state','county','p12']].assign(split=split,match=level))
            enc=np.asarray(x)[np.asarray(ix)]
            # Only numeric fields and observed flags; category codes have no meaningful distance.
            for j,name in enumerate(bundle['inputs'].columns):
                if j in bundle['inputs'].categorical: continue
                a=enc[y,j]; b=enc[~y,j]; scale=np.sqrt((a.var()+b.var())/2)
                differences.append({'split':split,'match':level,'feature':name,'mean1':a.mean(),'mean2':b.mean(),'smd':(a.mean()-b.mean())/scale if scale>0 else 0})
        del p,x; gc.collect()
    pd.DataFrame(results).to_csv(OUT/'matched_scores.csv',index=False)
    pd.DataFrame(coverage).to_csv(OUT/'matched_coverage.csv',index=False)
    pd.DataFrame(differences).to_csv(OUT/'matched_feature_differences.csv',index=False)
    pd.concat(selected).to_csv(OUT/'matched_rows.csv.gz',index=False)
    train=f.loc[f.old_split.eq('train') & f.severity.eq(1)]
    val=f.loc[f.old_split.eq('val') & f.severity.isin([1,2])].copy()
    rows=[]
    for name,keys in [('source',['source']),('source_state',['source','state']),('source_county',['source','state','county']),('source_county_season',['source','state','county','season_month'])]:
        support=pd.MultiIndex.from_frame(train[keys].drop_duplicates())
        seen=pd.MultiIndex.from_frame(val[keys]).isin(support)
        for grade in [1,2]:
            mask=val.severity.eq(grade).to_numpy()
            rows.append({'support':name,'grade':grade,'n':int(mask.sum()),'seen':int(seen[mask].sum()),'seen_fraction':float(seen[mask].mean())})
    pd.DataFrame(rows).to_csv(OUT/'historical_class1_coverage.csv',index=False)
    print('Matched diagnostics complete',flush=True)

def event_groups(f):
    # Conservative candidate linkage, not a claim of event identity. Source deliberately excluded.
    z=pd.DataFrame({'lat':f.start_lat.round(3),'lng':f.start_lng.round(3),'time':f.start_time,'row':np.arange(len(f))})
    z=z.sort_values(['lat','lng','time','row'])
    new=z.lat.ne(z.lat.shift())|z.lng.ne(z.lng.shift())|z.time.diff().gt(pd.Timedelta(hours=24))
    z['group']=new.cumsum().to_numpy()
    return z.sort_values('row').group.to_numpy()

def fit_encoder(weather,train):
    enc=CompactInputs(); counts={}
    for i in range(0,len(train),40000):
        frame=frame_base(weather.transform(train.iloc[i:i+40000]))
        if i==0:
            enc.columns=frame.columns.tolist()
            counts={c:pd.Series(dtype='int64') for c in frame.select_dtypes(include=['string','object']).columns}
        for c in counts: counts[c]=counts[c].add(frame[c].value_counts(),fill_value=0)
    enc.levels={c:sorted(v.index[v>=20].tolist())+['__other__'] for c,v in counts.items()}
    enc.categorical=[enc.columns.index(c) for c in counts]
    return FacilityInputs(enc)

def encode(weather,encoder,raw,path):
    x=np.lib.format.open_memmap(path,mode='w+',dtype='float64',shape=(len(raw),40))
    for i in range(0,len(raw),40000): x[i:i+40000]=encoder.encode(weather.transform(raw.iloc[i:i+40000]))
    x.flush(); return x

def prior(y): return (np.bincount(np.asarray(y,dtype=int),minlength=5)[1:]+.5)/(len(y)+2)

def block_interval(y,p,reference,dates):
    # Paired calendar-week block resampling for probability losses, descriptive only.
    yi=y-1; one=y[:,None]==np.arange(1,5)
    d=pd.DataFrame({'week':dates.dt.to_period('W').astype(str).to_numpy(),
        'll':-np.log(np.clip(p[np.arange(len(y)),yi],1e-15,1))+np.log(np.clip(reference[np.arange(len(y)),yi],1e-15,1)),
        'br':np.sum((p-one)**2,axis=1)-np.sum((reference-one)**2,axis=1),'n':1}).groupby('week').sum()
    rng=np.random.default_rng(SEED); ix=rng.integers(0,len(d),size=(500,len(d))); denom=d.n.to_numpy()[ix].sum(axis=1)
    return {k:np.quantile(d[k].to_numpy()[ix].sum(axis=1)/denom,[.025,.975]).tolist() for k in ['ll','br']}

def temporal(f,params):
    groups=event_groups(f); f=f.assign(event_group=groups)
    scores=[]; cohorts=[]; intervals=[]
    for fold,cutoff,end in [('2020Q4','2020-10-01','2021-01-01'),('2021','2021-01-01','2022-01-01')]:
        cut=pd.Timestamp(cutoff); stop=pd.Timestamp(end)
        val=f.loc[f.start_time.ge(cut)&f.start_time.lt(stop)].copy()
        before=f.start_time.lt(cut); ready=before&f.end_time.lt(cut)
        candidates=f.loc[ready]; shared=np.intersect1d(candidates.event_group.unique(),val.event_group.unique())
        train=candidates.loc[~candidates.event_group.isin(shared)].copy()
        assert not set(train.event_group)&set(val.event_group)
        assert train.end_time.max()<cut and train.start_time.max()<val.start_time.min()
        assert not set(train.base_row)&set(val.base_row)
        recent=train.loc[train.start_time.ge(cut-pd.Timedelta(days=90))]
        cohort={'fold':fold,'train_n':len(train),'val_n':len(val),'not_ready_removed':int((before&~ready).sum()),'candidate_linked_train_removed':len(candidates)-len(train),'shared_candidate_groups':len(shared),
            'train_counts':train.severity.value_counts().sort_index().to_dict(),'val_counts':val.severity.value_counts().sort_index().to_dict(),'recent90_n':len(recent),'max_training_end':str(train.end_time.max()),'group_overlap_after_purge':0}
        cohorts.append(cohort); dump('cohorts.json',cohorts)
        print(f'{fold}: train={len(train)}, validation={len(val)}, candidate-group purge={len(candidates)-len(train)}',flush=True)
        weather=FrozenWeather().fit(train); encoder=fit_encoder(weather,train)
        x=encode(weather,encoder,train,OUT/f'{fold}_train.npy'); xv=encode(weather,encoder,val,OUT/f'{fold}_val.npy')
        model=lgb.LGBMClassifier(**params); t=time.perf_counter()
        model.fit(pd.DataFrame(x,columns=encoder.columns,copy=False),train.severity,categorical_feature=encoder.categorical)
        cohort['fit_seconds']=time.perf_counter()-t
        joblib.dump({'model':model,'inputs':encoder,'weather':weather,'status':'development_only'},OUT/f'{fold}_model.joblib',compress=3)
        y=val.severity.to_numpy(dtype=int); p=predict_lgb(model,xv,encoder.columns)
        # Training fit is diagnostic and deliberately labelled in-sample.
        pt=predict_lgb(model,x,encoder.columns)
        train12=train.severity.isin([1,2]).to_numpy(); val12=np.isin(y,[1,2])
        dump(f'{fold}_binary_fit.json',{'in_sample':binary_score(train.severity.to_numpy()[train12]==1,pt[train12,0]/(pt[train12,0]+pt[train12,1])),
            'future':binary_score(y[val12]==1,p[val12,0]/(p[val12,0]+p[val12,1]))})
        del pt
        methods={'model':p,'training_prior':np.tile(prior(train.severity),(len(y),1)), 'recent90_prior':np.tile(prior(recent.severity),(len(y),1))}
        ps=methods['recent90_prior'].copy()
        for s,g in recent.groupby('source',observed=True): ps[val.source.eq(s).to_numpy()]=prior(g.severity)
        methods['recent90_source_prior']=ps
        meta=val[['base_row','task_row','event_group','source','start_time','severity']]
        meta.to_csv(OUT/f'{fold}_evaluation_rows.csv.gz',index=False)
        for method,prob in methods.items():
            assert np.isfinite(prob).all() and np.allclose(prob.sum(axis=1),1)
            for scope,mask in [('all',np.ones(len(y),bool))]+[(s,val.source.eq(s).to_numpy()) for s in sorted(val.source.unique())]+[(m,val.calendar_month.eq(m).to_numpy()) for m in sorted(val.calendar_month.unique())]:
                scores.append({'fold':fold,'method':method,'scope':scope,**score(y[mask],prob[mask])})
            if method!='model': intervals.append({'fold':fold,'comparison':'model minus '+method,**block_interval(y,p,prob,val.start_time)})
        np.savez_compressed(OUT/f'{fold}_predictions.npz',base_row=val.base_row.to_numpy(),true=y,**methods)
        # Reload verifies self-contained training vocabulary/weather/model bundle.
        re=joblib.load(OUT/f'{fold}_model.joblib'); small=val.iloc[:25]
        check=re['model'].predict_proba(pd.DataFrame(re['inputs'].encode(re['weather'].transform(small)),columns=encoder.columns))
        np.testing.assert_allclose(check,p[:25],rtol=1e-12,atol=1e-12)
        dump('cohorts.json',cohorts); pd.DataFrame(scores).to_csv(OUT/'temporal_scores.csv',index=False); dump('paired_week_intervals.json',intervals)
        del train,val,x,xv,model,methods,p,ps,weather,encoder,re; gc.collect()
        print(f'{fold} finished',flush=True)
    return cohorts

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'verification.json').exists(): raise FileExistsError('Completed output exists; preserve experiment')
    bundle=joblib.load(ROOT/'Analysis/severity_runtime/runtime.joblib'); params=bundle['model'].get_params()
    protected=[ROOT/'Analysis/severity_runtime/runtime.joblib',ROOT/'Analysis/severity_priority123/step1_tuned_full.joblib',ROOT/'Analysis/severity_class1/baseline_registry.json']
    hashes={str(p):sha256(p) for p in protected}
    dump('protocol.json',{'date':'2026-12-07','seed':SEED,'code_sha256':sha256(Path(__file__)),'protected_hashes':hashes,'params':params,
      'matching':'Source x exact YYYY-MM x county; fallback state reported separately; all eligible grade1, up to5 grade2 per grade1 per stratum; no replacement within stratum; fixed seed',
      'diagnostic_scores':'existing runtime in-sample vs historical validation; conditional P1/(P1+P2); enriched sample AP not population AP; differences descriptive, no causal claim',
      'strict_time':'train start/end < cutoff; val starts [cutoff,end); same historical task cohort; no legacy cross-boundary return to train; end proxy does not establish actual label publication',
      'event_candidate':'rounded3decimal lat/lng, consecutive gap<=24h connected sessions, source ignored; remove training sessions seen in evaluation; approximate, may overmerge or miss adjacent cells/directions; no identity assertion',
      'pipeline':'each fold refits training-only FrozenWeather and vocabulary(min_count20);40 real features;274rounds fixed; no search/early stop/weighting/calibration/threshold tuning',
      'baselines':'training prior,recent90day prior,recent90day source prior with0.5 smoothing; no evaluation labels fitted; source baseline diagnostic only',
      'uncertainty':'500 paired calendar-week block resamples for logloss/Brier differences; descriptive, not independent confirmation; no significance selection',
      'limits':'both evaluation periods previously inspected,274round config was selected on2020Q4; event linkage heuristic; not untouched validation;2022/2023 test never loaded'})
    f=load(); print(f'Loaded {len(f)} historical task rows',flush=True)
    matched_diagnostics(f,bundle); del bundle; gc.collect()
    cohorts=temporal(f,params)
    for path,digest in hashes.items(): assert sha256(Path(path))==digest
    dump('verification.json',{'protected_hashes_unchanged':True,'code_hash_matches':sha256(Path(__file__))==json.loads((OUT/'protocol.json').read_text())['code_sha256'],
       'no_test_rows_loaded':True,'no_event_candidate_overlap':all(c['group_overlap_after_purge']==0 for c in cohorts),'probabilities_and_reload_parity':True,'independent_confirmation':False})

if __name__=='__main__': main()
