"""Historical-only duration semantics, heaping, tail and cleaning-policy audit."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import severity  # Saved-model module compatibility.
from severity_stage234 import sha256

ROOT=Path(__file__).resolve().parent; OUT=ROOT/'Analysis/duration_target_audit'

def dump(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist() if isinstance(x,np.ndarray) else str(x)),encoding='utf-8')

def summary(g):
    a=g.seconds.to_numpy()/60; valid=np.isfinite(a); positive=a[valid&(a>0)]; nonneg=a[valid&(a>=0)]
    out={'n':len(a),'missing':int((~valid).sum()),'negative':int((a<0).sum()),'zero':int((a==0).sum()),'gt24h':int((a>1440).sum()),'gt7d':int((a>10080).sum()),'gt30d':int((a>43200).sum())}
    for name,v in [('positive_all',positive),('positive_le24h',positive[positive<=1440]),('positive_le7d',positive[positive<=10080])]:
        out[name+'_n']=len(v)
        for stat,value in [('mean',v.mean() if len(v) else None),('median',np.median(v) if len(v) else None),('p90',np.quantile(v,.9) if len(v) else None),('p99',np.quantile(v,.99) if len(v) else None),('max',v.max() if len(v) else None)]: out[name+'_'+stat]=value
    for minute in [15,30,60,120,180,240,1440]: out[f'exact_{minute}min']=int((a==minute).sum())
    out['gt24h_rate']=out['gt24h']/len(a); out['exact120_rate']=out['exact_120min']/len(a)
    out['exact_hour_positive_rate']=float(np.mean((positive*60)%3600==0)) if len(positive) else None
    out['start_whole_minute_rate']=float(g.start_minute.mean()); out['end_whole_minute_rate']=float(g.end_minute.mean())
    out['positive_duration_sum_gt24h_fraction']=float(positive[positive>1440].sum()/positive.sum()) if positive.sum() else None
    return out

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'verification.json').exists(): raise FileExistsError('Completed audit exists')
    protected=[ROOT/'clean_data.py',ROOT/'prepare_model.py',ROOT/'Analysis/severity_runtime/runtime.joblib']
    hashes={str(p):sha256(p) for p in protected}
    dump('protocol.json',{'date':'2026-12-08','code_sha256':sha256(Path(__file__)),'protected':hashes,'scope':'only2016-2021 start-time records,raw and cleaned;2022/2023 chunks filtered before duration/label calculations;no model fitted',
        'timestamp':'replicate cleaning second truncation;recorded naive local differences,not proven elapsed UTC duration;DST/clock semantics unresolved',
        'heaping':'exact second differences;15/30/60/120/180/240/1440minutes;within120±1minute diagnostic;does not prove backfill',
        'policies':'all positive vs <=24h vs <=7days vs winsorize24h vs excluding exact120min sensitivity;never rewrite original labels',
        'limits':'raw/clean differences include previous dedup;>24h neither all correct nor all erroneous;cannot establish first awareness/all lanes open/last responder/time normal flow'})
    idx=json.loads((ROOT/'Analysis/severity_rolling/cache_index.json').read_text())
    eligible=pd.Index(np.concatenate([pd.read_pickle(ROOT/'Analysis/severity_rolling/raw_cache'/n).base_row.to_numpy() for names in idx.values() for n in names]))
    assert eligible.is_unique
    datasets={}; counts={}; checks={}; heads={}
    for stage,path in [('raw',ROOT/'US_Accidents_March23.csv'),('clean',ROOT/'Data_Preparation/03_Cleaned_Data.csv')]:
        heads[stage]=pd.read_csv(path,nrows=0).columns.tolist()
        cols=['Source','Start_Time','End_Time'] if stage=='raw' else ['source','start_time','end_time','duration_min']
        frames=[]; scanned=0; mismatch=0; fraction=0
        for chunk in pd.read_csv(path,usecols=cols,chunksize=250000):
            scanned+=len(chunk)
            if stage=='raw': chunk=chunk.rename(columns={'Source':'source','Start_Time':'start_time','End_Time':'end_time'})
            f=chunk.loc[chunk.start_time.str[:4].between('2016','2021')].copy()
            if f.empty: continue
            fraction+=int((f.start_time.str.contains(r'\.\d+',regex=True)|f.end_time.str.contains(r'\.\d+',regex=True)).sum())
            start=pd.to_datetime(f.start_time.str.replace(r'\.\d+$','',regex=True),format='%Y-%m-%d %H:%M:%S',errors='coerce')
            end=pd.to_datetime(f.end_time.str.replace(r'\.\d+$','',regex=True),format='%Y-%m-%d %H:%M:%S',errors='coerce')
            seconds=(end-start).dt.total_seconds()
            result=pd.DataFrame({'source':f.source.astype('category'),'year':start.dt.year.astype('int16'),'month':start.dt.strftime('%Y-%m'),'seconds':seconds,'start_minute':start.dt.second.eq(0),'end_minute':end.dt.second.eq(0)})
            if stage=='clean':
                expected=(seconds/60).mask((seconds<0)|(seconds>86400)).round(1)
                mismatch+=int((~np.isclose(expected,f.duration_min,atol=1e-8,equal_nan=True)).sum())
                result['task_eligible']=result.index.isin(eligible)
                result['base_row']=result.index
            frames.append(result)
        data=pd.concat(frames,ignore_index=True); datasets[stage]=data
        counts[stage]={'scanned_rows':scanned,'historical_rows':len(data),'fractional_timestamp_rows':fraction}
        checks[stage]={'duration_policy_mismatches':mismatch}
        print(f'{stage}: historical {len(data):,}; label mismatches {mismatch}',flush=True)
    output=[]; month=[]; frequencies=[]; sensitivity=[]; near=[]
    for stage,data in datasets.items():
        cohorts=[('all_history',data)]
        if stage=='clean': cohorts.append(('weather_task_history',data.loc[data.task_eligible]))
        for cohort,f in cohorts:
            output.append({'stage':stage,'cohort':cohort,'source':'all','year':'all',**summary(f)})
            for (source,year),g in f.groupby(['source','year'],observed=True): output.append({'stage':stage,'cohort':cohort,'source':source,'year':year,**summary(g)})
            for (source,mo),g in f.groupby(['source','month'],observed=True):
                a=g.seconds.to_numpy()/60
                month.append({'stage':stage,'cohort':cohort,'source':source,'month':mo,'n':len(g),'exact120_n':int((a==120).sum()),'exact120_rate':float((a==120).mean()),'gt24h_rate':float((a>1440).mean()),'positive_median_min':float(np.median(a[a>0])) if (a>0).any() else None})
            for source,g in [('all',f)]+[(str(s),g) for s,g in f.groupby('source',observed=True)]:
                a=g.seconds.to_numpy()/60; a=a[np.isfinite(a)&(a>0)]
                values,ns=np.unique(a*60,return_counts=True); order=np.argsort(-ns,kind='stable')[:20]
                for rank,i in enumerate(order): frequencies.append({'stage':stage,'cohort':cohort,'source':source,'rank':rank+1,'duration_seconds':values[i],'minutes':values[i]/60,'n':ns[i],'fraction_positive':ns[i]/len(a)})
                policies={'positive_all':a,'discard_gt24h':a[a<=1440],'discard_gt7days':a[a<=10080],'winsorize24h':np.minimum(a,1440),'exclude_exact120_diagnostic':a[a!=120]}
                for policy,v in policies.items(): sensitivity.append({'stage':stage,'cohort':cohort,'source':source,'policy':policy,'n':len(v),'coverage_positive':len(v)/len(a),'mean_min':v.mean() if len(v) else None,'median_min':np.median(v) if len(v) else None,'p90_min':np.quantile(v,.9) if len(v) else None})
                near.append({'stage':stage,'cohort':cohort,'source':source,'exact120':int((a==120).sum()),'within119_120':int(((a>=119)&(a<120)).sum()),'within120_121':int(((a>120)&(a<=121)).sum())})
    pd.DataFrame(output).to_csv(OUT/'source_year_summary.csv',index=False)
    pd.DataFrame(month).to_csv(OUT/'source_month_rates.csv',index=False)
    pd.DataFrame(frequencies).to_csv(OUT/'top_exact_durations.csv',index=False)
    pd.DataFrame(sensitivity).to_csv(OUT/'policy_sensitivity.csv',index=False)
    pd.DataFrame(near).to_csv(OUT/'two_hour_neighborhood.csv',index=False)
    dump('counts.json',counts); dump('available_columns.json',heads)
    assert checks['clean']['duration_policy_mismatches']==0
    assert datasets['clean'].task_eligible.sum()==len(eligible)
    for path,h in hashes.items(): assert sha256(Path(path))==h
    dump('verification.json',{'counts':counts,'checks':checks,'weather_task_history_n':len(eligible),'historical_eligible_members_match':True,'code_hash_matches':sha256(Path(__file__))==json.loads((OUT/'protocol.json').read_text())['code_sha256'],'protected_hashes_unchanged':True,'no_test_duration_statistics':True,'no_training_or_data_rewrite':True})
    print(pd.DataFrame(output).query("source=='all'")[['stage','cohort','n','zero','gt24h','exact120_rate','positive_all_mean','positive_all_median','positive_le24h_mean','positive_le24h_median']].to_string(index=False))

if __name__=='__main__': main()
