"""Read-only data audit and fixed-source training controls; no test scoring."""
from severity import ROOT, source_path
import gc
import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, classification_report, log_loss
from prepare_model import WEATHER_COLUMNS, weather_lag
from severity_stage234 import sha256
from severity_priority123 import predict_lgb


OUT = ROOT / 'Analysis/severity_source_audit'
BASE = ROOT / 'Analysis/severity_class1'
FAC = ROOT / 'Analysis/severity_facilities'
PRIOR = ROOT / 'Analysis/severity_priority123'

def dump(name, obj):
    (OUT/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding='utf-8')

def ids(s):
    return s.str.removeprefix('A-').astype('int32').to_numpy()

def counts(frame, stage):
    return frame.groupby(['month','source','severity'], observed=True, dropna=False).size().rename('n').reset_index().assign(stage=stage)

def keys(f):
    return pd.util.hash_pandas_object(f[['start_time','start_lat','start_lng']],index=False).to_numpy()

def audit():
    print('STEP1 clean and weather chain',flush=True)
    tables=[]; metadata=[]; clean_rows=0; passed=0; samples=[]
    bitmap=np.zeros(8_000_000,dtype=bool)
    cols=['accident_id','source','severity','split','start_time','end_time','start_lat','start_lng','state','county','street','description','weather_timestamp',*WEATHER_COLUMNS]
    for ch in pd.read_csv(ROOT/'Data_Preparation/03_Cleaned_Data.csv',usecols=cols,chunksize=200000):
        clean_rows+=len(ch); bitmap[ids(ch.accident_id)]=True
        ch=ch.loc[ch.start_time.str[:4].le('2021')].copy()
        ch['month']=ch.start_time.str[:7]
        tables.append(counts(ch,'clean'))
        lag=weather_lag(ch); win=lag.between(0,30); miss=ch[list(WEATHER_COLUMNS)].isna().sum(axis=1)
        tables.append(counts(ch.loc[win],'weather_0_30'))
        ok=win & miss.le(1) & ch.severity.isin([1,2,3,4])
        tables.append(counts(ch.loc[ok],'task_expected'))
        ch['base_row']=ch.index; ch['weather_retained']=ok
        meta=ch[['accident_id','source','severity','start_time','start_lat','start_lng','base_row','weather_retained']].copy()
        meta['accident_id']=ids(meta.accident_id)
        for c in ['source','start_time']: meta[c]=meta[c].astype('category') if c=='source' else meta[c]
        metadata.append(meta)
        # Deterministic hash-priority sample; labels/source are hidden in reviewer files.
        ch['priority']=pd.util.hash_pandas_object(ch.accident_id,index=False)
        ch['year']=ch.start_time.str[:4]
        samples.append(ch.sort_values('priority').groupby(['year','source','severity'],observed=True).head(8)[['accident_id','source','severity','start_time','end_time','state','county','street','description','year','priority']])
        passed+=int(ok.sum())
    meta=pd.concat(metadata,ignore_index=True); del metadata; gc.collect()
    # Canonical key is exactly second timestamp + six-decimal coordinates, as in clean_data.py.
    meta['start_lat']=meta.start_lat.round(6); meta['start_lng']=meta.start_lng.round(6)
    kh=keys(meta); assert not pd.Index(kh).has_duplicates
    lookup=meta.set_index(kh)
    removed=[]; raw_total=0; raw_hist=0; unknown=0; changed=0; dup_samples=[]
    print('STEP1 raw membership and discarded exact-key label conflicts',flush=True)
    rawcols=['ID','Source','Severity','Start_Time','Start_Lat','Start_Lng']
    for raw in pd.read_csv(ROOT/'US_Accidents_March23.csv',usecols=rawcols,chunksize=250000):
        raw_total+=len(raw)
        raw=raw.rename(columns={'ID':'accident_id','Source':'source','Severity':'severity','Start_Time':'start_time','Start_Lat':'start_lat','Start_Lng':'start_lng'})
        raw['start_time']=pd.to_datetime(raw.start_time.str.replace(r'\.\d+$','',regex=True),format='%Y-%m-%d %H:%M:%S',errors='coerce').dt.strftime('%Y-%m-%d %H:%M:%S')
        raw=raw.loc[raw.start_time.notna() & raw.start_time.str[:4].le('2021')].copy(); raw_hist+=len(raw)
        raw['month']=raw.start_time.str[:7]; tables.append(counts(raw,'raw'))
        ni=ids(raw.accident_id); keep=bitmap[ni]
        for c in ['start_lat','start_lng']: raw[c]=raw[c].round(6)
        bad=(~raw.start_lat.between(17,72)) | (~raw.start_lng.between(-180,-60)); raw.loc[bad,['start_lat','start_lng']]=np.nan
        rr=raw.loc[~keep].copy()
        if len(rr):
            target=lookup.reindex(keys(rr)).reset_index(drop=True)
            rr=rr.reset_index(drop=True)
            match=target.accident_id.notna() & rr.start_time.eq(target.start_time) & rr.start_lat.eq(target.start_lat) & rr.start_lng.eq(target.start_lng)
            unknown+=int((~match).sum())
            rr['reason']=np.where(match,'exact_key_dedup','unexplained_removed')
            tables.append(counts(rr,'removed_raw_to_clean'))
            rr['survivor_id']=target.accident_id; rr['survivor_source']=target.source.astype('string'); rr['survivor_severity']=target.severity
            rr['exact_verified']=match
            removed.append(rr)
        if keep.any():
            # Check retained labels using independent ID-indexed lookup after scan below.
            dup_samples.append(raw.loc[keep,['accident_id','severity']].assign(accident_id=ni[keep]))
    retained=pd.concat(dup_samples).set_index('accident_id').severity
    assert retained.index.is_unique
    changed=int(np.sum(retained.reindex(meta.accident_id).to_numpy()!=meta.severity.to_numpy()))
    assert changed==0 and unknown==0
    discarded=pd.concat(removed,ignore_index=True)
    discarded['label_conflict']=discarded.severity.ne(discarded.survivor_severity)
    discarded['cross_source']=discarded.source.ne(discarded.survivor_source)
    discarded.to_csv(OUT/'discarded_exact_duplicates.csv.gz',index=False)
    discarded.groupby(['source','survivor_source','severity','survivor_severity'],dropna=False).size().rename('n').to_csv(OUT/'exact_duplicate_label_matrix.csv')
    chain=pd.concat(tables).groupby(['month','source','severity','stage'],dropna=False).n.sum().unstack('stage',fill_value=0)
    for stage,den in [('clean','raw'),('weather_0_30','clean'),('task_expected','weather_0_30')]: chain[stage+'_retention']=chain[stage]/chain[den].replace(0,np.nan)
    # Actual task membership is independently represented by the previously row-verified trace.
    trace=pd.read_csv(ROOT/'Analysis/severity_stage234/trace.csv.gz',usecols=['base_row','task_row','split','source','severity','year'])
    hist=trace.loc[trace.year.le(2021)]
    assert set(meta.loc[meta.weather_retained,'base_row'])==set(hist.base_row)
    chain.to_csv(OUT/'chain_by_month_source_severity.csv')
    chain.groupby(['source','severity']).sum(numeric_only=True)[['raw','clean','weather_0_30','task_expected','removed_raw_to_clean']].to_csv(OUT/'chain_by_source_severity.csv')
    sample=pd.concat(samples).sort_values('priority').groupby(['year','source','severity'],observed=True).head(8)
    sample=sample.loc[sample.severity.isin([1,2])].copy().sort_values('priority').reset_index(drop=True)
    sample['card_id']=['C%04d'%i for i in range(len(sample))]
    sample[['card_id','accident_id','source','severity','year','priority']].to_csv(OUT/'review_key.csv',index=False)
    blind=sample[['card_id','start_time','state','county','street','description']].copy()
    for col in ['evidence_sufficient','impact_grade_or_range','blocked_lanes_evidence','confidence','note']: blind[col]=''
    for reviewer in ['A','B']: blind.to_csv(OUT/f'blind_review_{reviewer}.csv',index=False,encoding='utf-8-sig')
    check={'raw_all_rows':raw_total,'clean_all_rows':clean_rows,'history_raw_rows':raw_hist,'history_clean_rows':len(meta),'history_task_expected_rows':passed,'history_trace_rows':len(hist),'retained_label_changes':changed,'unexplained_removed':unknown,'history_discarded_exact_duplicates':len(discarded),'duplicate_conflicts':int(discarded.label_conflict.sum()),'cross_source_duplicate_conflicts':int((discarded.cross_source & discarded.label_conflict).sum()),'blind_cards':len(blind),'source_name_mapping':'unverified; no inferred vendor names','human_review':'pending; no relabeling performed'}
    dump('audit_verification.json',check)
    print(check,flush=True)
    del lookup,kh,retained,dup_samples,discarded; gc.collect()
    print('STEP2 fuzzy cross-source candidates around every historical class1',flush=True)
    t=pd.to_datetime(meta.start_time).astype('int64').to_numpy(dtype=float)
    # pandas3 datetime resolution is not assumed: use explicit seconds.
    t=(pd.to_datetime(meta.start_time)-pd.Timestamp('1970-01-01')).dt.total_seconds().to_numpy()
    good=meta.start_lat.notna() & meta.start_lng.notna(); positions=np.flatnonzero(good)
    space=np.column_stack([meta.start_lat.to_numpy()[good]/.00225,meta.start_lng.to_numpy()[good]/.006,t[good]/600])
    tree=cKDTree(space); records=[]
    src=meta.source.astype(str).to_numpy(); labels=meta.severity.to_numpy(); idv=meta.accident_id.to_numpy()
    queries=np.flatnonzero(labels[positions]==1)
    for q in queries:
        i=positions[q]
        for r in tree.query_ball_point(space[q],1.05,p=np.inf):
            j=positions[r]
            if src[i]==src[j] or (labels[j]==1 and idv[i]>=idv[j]): continue
            lat1,lat2=np.radians(meta.start_lat.iloc[[i,j]].to_numpy()); dl=np.radians(meta.start_lng.iloc[j]-meta.start_lng.iloc[i])
            d=6371000*2*np.arcsin(np.sqrt(np.sin((lat2-lat1)/2)**2+np.cos(lat1)*np.cos(lat2)*np.sin(dl/2)**2))
            dt=abs(t[i]-t[j])
            if d<=250 and dt<=600: records.append((int(idv[i]),int(idv[j]),src[i],src[j],int(labels[i]),int(labels[j]),float(d),float(dt)))
    pairs=pd.DataFrame(records,columns=['id_a','id_b','source_a','source_b','label_a','label_b','distance_m','time_gap_s'])
    pairs['same_event_human']=''; pairs['note']=''
    pairs.to_csv(OUT/'fuzzy_class1_candidates.csv',index=False)
    dump('fuzzy_summary.json',{'class1_query_count':len(queries),'candidate_pairs':len(pairs),'different_label_candidates':int(pairs.label_a.ne(pairs.label_b).sum()),'warning':'candidate links only; neither conflicts nor duplicates established without road/direction/text review; cleaned data may already have removed matches'})
    # Fetch descriptions for candidate review and a small exact-discard sample from raw.
    wanted=set(pairs.id_a)|set(pairs.id_b)
    parts=[]
    for ch in pd.read_csv(ROOT/'US_Accidents_March23.csv',usecols=['ID','Description','Street','City','State'],chunksize=300000):
        take=np.isin(ids(ch.ID),list(wanted))
        if take.any(): parts.append(ch.loc[take])
    if parts: pd.concat(parts).to_csv(OUT/'fuzzy_candidate_context.csv',index=False,encoding='utf-8-sig')
    del meta,space,tree; gc.collect()

def metrics(y,p):
    pred=np.arange(1,5)[p.argmax(axis=1)]; cr=classification_report(y,pred,labels=[1,2,3,4],output_dict=True,zero_division=0)
    n1=int((y==1).sum()); order=np.argsort(-p[:,0])
    return {'n':len(y),'class1_n':n1,'macro_f1':cr['macro avg']['f1-score'],'log_loss':log_loss(y,p,labels=[1,2,3,4]),'class1_tp':int(((y==1)&(pred==1)).sum()),'class1_fp':int(((y!=1)&(pred==1)).sum()),'class1_ap':average_precision_score(y==1,p[:,0]) if n1 else None,'class1_prevalence':n1/len(y),'top1000_hits':int((y[order[:1000]]==1).sum()),'class3_recall':cr['3']['recall'],'class4_recall':cr['4']['recall']}

def controls():
    print('STEP3 fixed source controls',flush=True)
    tr=pd.read_csv(ROOT/'Analysis/severity_stage234/trace.csv.gz')
    task=tr.set_index('task_row'); bybase=tr.set_index('base_row')
    params=json.loads((FAC/'protocol.json').read_text())['params']
    summary=[]
    for fold in ['2020Q4','2021']:
        if fold=='2021':
            x=np.load(FAC/'train_features.npy',mmap_mode='r'); v=np.load(FAC/'val_features.npy',mmap_mode='r')
            y=np.load(BASE/'train_labels.npy'); z=np.load(BASE/'val_labels.npy')
            a=task.loc[np.load(BASE/'train_rowids.npy')].reset_index(); b=task.loc[np.load(BASE/'val_rowids.npy')].reset_index()
            encoder=joblib.load(FAC/'lightgbm_full_none_facilities.joblib')['inputs']
        else:
            x=np.load(PRIOR/'inner_train_features.npy',mmap_mode='r'); v=np.load(PRIOR/'inner_val_features.npy',mmap_mode='r')
            y=np.load(PRIOR/'inner_train_labels.npy'); z=np.load(PRIOR/'inner_val_labels.npy')
            a=bybase.loc[np.load(PRIOR/'inner_train_base_rows.npy')].reset_index(); b=bybase.loc[np.load(PRIOR/'inner_val_base_rows.npy')].reset_index()
            encoder=joblib.load(PRIOR/'inner_inputs.joblib')
        assert np.array_equal(a.severity,y) and np.array_equal(b.severity,z)
        for group in ['mixed','Source1','Source2','Source3','without_Source1']:
            mask=np.ones(len(a),bool) if group=='mixed' else a.source.ne('Source1').to_numpy() if group=='without_Source1' else a.source.eq(group).to_numpy()
            print(f'{fold} {group} train={mask.sum()}',flush=True)
            begin=time.perf_counter()
            if fold=='2021' and group=='mixed': model=joblib.load(FAC/'lightgbm_full_none_facilities.joblib')['model']; elapsed=0
            else:
                model=lgb.LGBMClassifier(**params)
                model.fit(pd.DataFrame(x[mask],columns=encoder.columns),y[mask],categorical_feature=encoder.categorical)
                elapsed=time.perf_counter()-begin
                joblib.dump({'model':model,'inputs':encoder,'protocol':'shared frozen cohort preprocessing; source-specific model fitting only; research'},OUT/f'{fold}_{group}.joblib',compress=3)
            pp=predict_lgb(model,v,encoder.columns); p=np.zeros((len(z),4)); p[:,model.classes_.astype(int)-1]=pp
            np.savez_compressed(OUT/f'{fold}_{group}_validation.npz',base_row=b.base_row.to_numpy(),true=z,probabilities=p)
            for target in ['all','Source1','Source2','Source3']:
                sel=np.ones(len(b),bool) if target=='all' else b.source.eq(target).to_numpy()
                if not sel.any(): continue
                summary.append({'fold':fold,'train_source':group,'validation_source':target,'train_n':int(mask.sum()),'train_class1':int((y[mask]==1).sum()),'fit_seconds':elapsed,**metrics(z[sel],p[sel])})
            pd.DataFrame(summary).to_csv(OUT/'source_control_results.csv',index=False)
            del model,p,pp; gc.collect()
    dump('training_verification.json',{'rows_and_labels_match_trace':True,'test_scoring':False,'configuration':'fixed unweighted original40-field200-round baseline; no tuning','preprocessing':'shared train-fitted vocabulary/weather per fold; NOT fully source-independent pipelines','folds':'2020Q4 strict cutoff existing inner cache;2021 existing retrospective cohort; weather modes differ','models_fitted':9,'baseline_2021_reused':True})

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    dump('protocol.json',{'date':'2026-12-07','code_sha256':sha256(Path(__file__)),'order':['cleaning_chain','label_consistency_candidates','fixed_source_controls'],'history':'through2021 only for label diagnostics; raw/clean full row totals only','no_label_changes':True,'source_mapping':'unverified','training_parameters':json.loads((FAC/'protocol.json').read_text())['params'],'selection':'no model selection or promotion','human_review_required':'two independent reviewers; no fabricated adjudication'})
    audit(); controls()

if __name__=='__main__': main()
