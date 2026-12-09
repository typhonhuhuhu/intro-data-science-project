"""Build one consistent frozen-weather candidate; compare on existing development validation."""
import json
import gc
import time
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from severity_runtime import FrozenWeather,ROOT,WEATHER
from severity_stage234 import FACILITIES,sha256
from severity_priority123 import predict_lgb
from severity_calibration import score

OUT=ROOT/'Analysis/severity_runtime'
BASE=ROOT/'Analysis/severity_class1'; PRIOR=ROOT/'Analysis/severity_priority123'; FAC=ROOT/'Analysis/severity_facilities'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    original=joblib.load(PRIOR/'step1_tuned_full.joblib'); encoder=original['inputs']; params=original['model'].get_params()
    hashes={str(p):sha256(p) for p in [ROOT/'severity_runtime.py',Path(__file__),PRIOR/'step1_tuned_full.joblib']}
    (OUT/'protocol.json').write_text(json.dumps({'date':'2026-12-07','hashes':hashes,'model_params':params,
       'weather':'frozen training region/month medians;one missing category->Unknown;no within-batch borrowing',
       'scope':'independent research candidate;source acceptance pending;no final test prediction','comparison':'same train/val IDs,40 columns,vocabulary,274-round config;only weather imputation changes'},indent=2),encoding='utf-8')
    trace=pd.read_csv(ROOT/'Analysis/severity_stage234/trace.csv.gz').set_index('task_row')
    index=json.loads((ROOT/'Analysis/severity_rolling/cache_index.json').read_text())
    parts=[]
    for names in index.values():
        for name in names: parts.append(pd.read_pickle(ROOT/'Analysis/severity_rolling/raw_cache'/name))
    raw=pd.concat(parts,ignore_index=True).set_index('base_row'); del parts; gc.collect()
    cohorts={}; labels={}; masks={}; rowids={}
    for split in ['train','val']:
        rowids[split]=np.load(BASE/f'{split}_rowids.npy'); rows=trace.loc[rowids[split]].base_row.to_numpy()
        f=raw.loc[rows].reset_index(); y=np.load(BASE/f'{split}_labels.npy')
        assert np.array_equal(f.severity,y)
        flags=np.load(FAC/f'{split}_features.npy',mmap_mode='r')
        for j,c in enumerate(FACILITIES): f[c]=flags[:,28+j].astype('int8')
        cohorts[split]=f; labels[split]=y
    del raw; gc.collect()
    print('Fit frozen training weather statistics',flush=True)
    weather=FrozenWeather().fit(cohorts['train']); arrays={}; sources=cohorts['val'].source.astype(str).to_numpy()
    examples=cohorts['val'].iloc[np.linspace(0,len(labels['val'])-1,30,dtype=int)].copy()
    examples.to_pickle(OUT/'raw_validation_examples.pkl')
    for split in ['train','val']:
        matrix=np.lib.format.open_memmap(OUT/f'{split}_features.npy',mode='w+',dtype='float64',shape=(len(labels[split]),40))
        for i in range(0,len(labels[split]),30000):
            prepared=weather.transform(cohorts[split].iloc[i:i+30000]); matrix[i:i+30000]=encoder.encode(prepared)
        matrix.flush(); arrays[split]=matrix
    del cohorts; gc.collect()
    model=lgb.LGBMClassifier(**params); begin=time.perf_counter()
    print('Fit274-round candidate with canonical weather',flush=True)
    model.fit(pd.DataFrame(arrays['train'],columns=encoder.columns,copy=False),labels['train'],categorical_feature=encoder.categorical)
    elapsed=time.perf_counter()-begin
    joblib.dump({'model':model,'inputs':encoder,'weather':weather,'status':'research_only','probability_calibrated':False},OUT/'runtime.joblib',compress=3)
    p=predict_lgb(model,arrays['val'],encoder.columns)
    np.savez_compressed(OUT/'validation.npz',task_row=rowids['val'],true=labels['val'],probabilities=p)
    old=np.load(PRIOR/'step1_tuned_full_validation.npz')['probabilities']; records=[]
    for name,prob in [('original_tuned',old),('runtime_frozen_region_v1',p)]:
        for source in ['all','Source1','Source2','Source3']:
            mask=np.ones(len(p),bool) if source=='all' else sources==source
            records.append({'model':name,'source':source,**score(labels['val'][mask],prob[mask])})
    pd.DataFrame(records).to_csv(OUT/'development_comparison.csv',index=False)
    for path,digest in hashes.items(): assert sha256(Path(path))==digest
    (OUT/'build_summary.json').write_text(json.dumps({'train_n':len(labels['train']),'val_n':len(p),'fit_seconds':elapsed,'hashes_unchanged':True,'no_test_prediction':True},indent=2),encoding='utf-8')
    print(pd.DataFrame(records)[['model','source','log_loss','macro_f1','class1_tp','class1_fp','class3_recall','class4_recall']].to_string(index=False),flush=True)

if __name__=='__main__': main()
