"""Conflict A/B/C controls, direct three-class control, probability outputs."""
from severity import ROOT, source_path
import gc
import json
import time
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, log_loss, average_precision_score
from severity_stage234 import SEED, sha256
from severity_priority123 import predict_lgb


OUT=ROOT/'Analysis/severity_conflict_probability'
BASE=ROOT/'Analysis/severity_class1'
FAC=ROOT/'Analysis/severity_facilities'
AUDIT=ROOT/'Analysis/severity_source_audit'

def dump(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')

def evaluate(y,p,labels):
    pred=np.array(labels)[p.argmax(axis=1)]
    cr=classification_report(y,pred,labels=labels,output_dict=True,zero_division=0)
    onehot=(y[:,None]==np.array(labels)).astype(float)
    d={'n':len(y),'macro_f1':cr['macro avg']['f1-score'],'accuracy':float(np.mean(y==pred)),
       'log_loss':log_loss(y,p,labels=labels),'multiclass_brier':float(np.mean(np.sum((p-onehot)**2,axis=1)))}
    for k in labels:
        for m in ['precision','recall','f1-score']: d[f'class{k}_{m}']=cr[str(k)][m]
    if labels==[1,2,3,4]:
        d.update(class1_n=int((y==1).sum()),class1_tp=int(((y==1)&(pred==1)).sum()),class1_fp=int(((y!=1)&(pred==1)).sum()),class1_ap=average_precision_score(y==1,p[:,0]) if (y==1).any() else None)
    return d

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    reference=FAC/'lightgbm_full_none_facilities.joblib'
    bundle=joblib.load(reference); encoder=bundle['inputs']; params=bundle['model'].get_params()
    assert sha256(reference)=='562241838f5d41babf69c8be1989c43d4460b1a05cf8cb07f2dd5868659ddd92'
    dump('protocol.json',{'date':'2026-12-07','seed':SEED,'code_sha256':sha256(Path(__file__)),'params':params,
      'reference_sha256':sha256(reference),'stages':['conflict_AB_C','three_class','probability_interface'],
      'conflict_definition':'retained survivor ID has any different Severity at exact second+6decimal coordinate key in raw history through2021; not truth error',
      'C_matching':'same source/calendar month/retained severity deletion counts as B; one fixed random seed; may by chance include conflict records',
      'preprocessing':'shared existing train-fitted40-feature encodings/weather; isolates removal in model fitting, not fully refitted cleaning pipelines',
      'validation':'all same669802 records; conflict subsets diagnostic only; previously repeatedly inspected2021 development validation',
      'test':'not scored, predicted or selected on','calibration':'not fitted; outputs uncalibrated estimated probabilities',
      'scope':'fixed200 rounds unweighted; single seed exploratory; original datasets/baseline registry unchanged'})
    trace=pd.read_csv(ROOT/'Analysis/severity_stage234/trace.csv.gz').set_index('task_row')
    train_ids=np.load(BASE/'train_rowids.npy'); val_ids=np.load(BASE/'val_rowids.npy')
    a=trace.loc[train_ids].reset_index(); b=trace.loc[val_ids].reset_index()
    x=np.load(FAC/'train_features.npy',mmap_mode='r'); v=np.load(FAC/'val_features.npy',mmap_mode='r')
    y=np.load(BASE/'train_labels.npy'); z=np.load(BASE/'val_labels.npy')
    assert np.array_equal(a.severity,y) and np.array_equal(b.severity,z)
    dup=pd.read_csv(AUDIT/'discarded_exact_duplicates.csv.gz')
    conflict_ids=set(dup.loc[dup.label_conflict,'survivor_id'].astype(int))
    drop=a.accident_id.str.removeprefix('A-').astype(int).isin(conflict_ids).to_numpy()
    val_conflict=b.accident_id.str.removeprefix('A-').astype(int).isin(conflict_ids).to_numpy()
    # Read only task-row time metadata; no test label inspection.
    parts=[]
    for ch in pd.read_csv(ROOT/'Data_Preparation/08_Severity_Data.csv',usecols=['split','start_time'],chunksize=200000):
        parts.append(ch.loc[ch.split.eq('train'),['start_time']])
    dates=pd.concat(parts).loc[train_ids].start_time.str[:7].to_numpy()
    a['month']=dates; a['conflict_removed']=drop
    rng=np.random.default_rng(SEED); random_drop=np.zeros(len(a),bool); checks=[]
    for key,pos in a.groupby(['source','month','severity']).indices.items():
        k=int(drop[pos].sum()); chosen=rng.choice(pos,size=k,replace=False)
        random_drop[chosen]=True; checks.append({'source':key[0],'month':key[1],'severity':key[2],'stratum_n':len(pos),'B_removed':k,'C_removed':len(chosen)})
    assert drop.sum()==random_drop.sum()
    pd.DataFrame(checks).to_csv(OUT/'matched_deletion_counts.csv',index=False)
    pd.DataFrame({'task_row':train_ids,'conflict_removed_B':drop,'matched_random_removed_C':random_drop}).to_csv(OUT/'training_removal_flags.csv.gz',index=False)
    pd.DataFrame({'task_row':val_ids,'conflict_flag':val_conflict}).to_csv(OUT/'validation_conflict_flags.csv',index=False)
    dump('cohorts.json',{'train_n':len(y),'validation_n':len(z),'B_C_removed':int(drop.sum()),'validation_conflict':int(val_conflict.sum()),'train_class_counts':a.groupby('severity').size().to_dict(),'B_removed_classes':a.loc[drop].groupby('severity').size().to_dict(),'random_removed_conflict_overlap':int((drop&random_drop).sum()),'meaning':'no observed conflict is not verified correct; report updates may postdate cutoff because update timestamps absent'})
    results=[]; probabilities={}
    for name,mask in [('A_full',np.ones(len(y),bool)),('B_remove_conflicts',~drop),('C_matched_random',~random_drop),('D_direct_three',np.ones(len(y),bool))]:
        three=name=='D_direct_three'; target=np.where(y<=2,2,y) if three else y
        labels=[2,3,4] if three else [1,2,3,4]
        print(f'Train {name}: {mask.sum()} rows',flush=True)
        begin=time.perf_counter()
        if name=='A_full': model=bundle['model']; fit=0
        else:
            model=lgb.LGBMClassifier(**params)
            model.fit(pd.DataFrame(x[mask],columns=encoder.columns),target[mask],categorical_feature=encoder.categorical)
            fit=time.perf_counter()-begin
            joblib.dump({'model':model,'inputs':encoder,'labels':labels,'status':'research_uncalibrated','probability_calibrated':False},OUT/f'{name}.joblib',compress=3)
        assert model.classes_.tolist()==labels
        p=predict_lgb(model,v,encoder.columns); probabilities[name]=p
        assert np.isfinite(p).all() and np.allclose(p.sum(axis=1),1)
        np.savez_compressed(OUT/f'{name}_validation.npz',task_row=val_ids,true=z,probabilities=p,classes=labels)
        truth=np.where(z<=2,2,z) if three else z
        for group,select in [('all',np.ones(len(z),bool)),('conflict',val_conflict),('no_observed_conflict',~val_conflict)]:
            if select.any(): results.append({'version':name,'target':'three' if three else 'four','subset':group,'fit_seconds':fit,**evaluate(truth[select],p[select],labels)})
        del model; gc.collect()
    # Same target, same validation rows, probability aggregation BEFORE argmax.
    coarse=[]
    for name,p in probabilities.items():
        q=p if name=='D_direct_three' else np.column_stack([p[:,0]+p[:,1],p[:,2],p[:,3]])
        truth=np.where(z<=2,2,z)
        coarse.append({'version':name if name=='D_direct_three' else name+'_sum12','target':'three',**evaluate(truth,q,[2,3,4])})
        pred=np.array([2,3,4])[q.argmax(axis=1)]
        for original in [1,2,3,4]:
            sel=z==original
            for outlabel in [2,3,4]:
                coarse_row={'version':name,'original_grade':original,'output_group':'1-2' if outlabel==2 else str(outlabel),'n':int((pred[sel]==outlabel).sum()),'original_n':int(sel.sum())}
                # appended separately below
                if 'original_rows' not in locals(): original_rows=[]
                original_rows.append(coarse_row)
    pd.DataFrame(results).to_csv(OUT/'four_and_subset_results.csv',index=False)
    pd.DataFrame(coarse).to_csv(OUT/'same_target_three_comparison.csv',index=False)
    pd.DataFrame(original_rows).to_csv(OUT/'three_predictions_by_original_grade.csv',index=False)
    # Descriptive calibration diagnostics, not a calibration fit or guarantee.
    calibration=[]
    for name,p in probabilities.items():
        labels=[2,3,4] if p.shape[1]==3 else [1,2,3,4]
        truth=np.where(z<=2,2,z) if p.shape[1]==3 else z
        for j,k in enumerate(labels):
            for binid in range(10):
                select=(np.minimum((p[:,j]*10).astype(int),9)==binid)
                if select.any(): calibration.append({'version':name,'grade':k,'bin':binid,'n':int(select.sum()),'mean_probability':float(p[select,j].mean()),'observed_rate':float((truth[select]==k).mean())})
    pd.DataFrame(calibration).to_csv(OUT/'probability_reliability_bins.csv',index=False)
    print('EXPERIMENTS COMPLETE',flush=True)

if __name__=='__main__': main()
