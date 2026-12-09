"""Preserve grade4 probability and test explicit classification/alert decision rules."""
from severity import ROOT, source_path
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax,logsumexp
from sklearn.metrics import classification_report,confusion_matrix
from severity_runtime import ROOT
from severity_source_probability import ends_for_history,SourceProbability
from severity_diagnostic12 import block_interval
from severity_calibration import score
from severity_stage234 import sha256

OUT=ROOT/'Analysis/severity_protected_decision'; REF=ROOT/'Analysis/severity_diagnostic12'; PREV=ROOT/'Analysis/severity_source_probability'

def dump(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')

def load_legacy_source(path):
    # Previous script-run artifacts referenced __main__; keep originals and migrate a copy.
    import __main__
    sentinel=object(); previous=getattr(__main__,'SourceProbability',sentinel)
    __main__.SourceProbability=SourceProbability
    try: return joblib.load(path)
    finally:
        if previous is sentinel: del __main__.SourceProbability
        else: __main__.SourceProbability=previous

class ProtectedThree:
    """Fit only conditional grades1-3. Original grade4 probability remains exact."""
    @staticmethod
    def offsets(p,y):
        mask=y!=4; lp=np.log(np.clip(p[mask,:3],1e-15,1)); yi=y[mask]-1
        def loss(theta):
            t=np.r_[theta,-theta.sum()]; logits=lp+t
            return float(np.mean(logsumexp(logits,axis=1)-logits[np.arange(len(yi)),yi])+.01*np.mean(t*t)/2)
        fit=minimize(loss,np.zeros(2),method='L-BFGS-B',bounds=[(-8,8)]*2,options={'maxiter':200,'ftol':1e-11})
        if not fit.success: raise RuntimeError(fit.message)
        return fit.x
    def fit(self,p,y,sources):
        self.global_=self.offsets(p,y); self.sources_={}
        for s in sorted(set(sources)):
            mask=sources==s; n=int((mask&(y!=4)).sum())
            if n>=200:
                w=n/(n+5000); self.sources_[s]=w*self.offsets(p[mask],y[mask])+(1-w)*self.global_
        return self
    def transform(self,p,sources):
        t=np.tile(self.global_,(len(p),1))
        for s,v in self.sources_.items(): t[np.asarray(sources)==s]=v
        q=np.empty_like(p); q[:,3]=p[:,3]
        q[:,:3]=softmax(np.log(np.clip(p[:,:3],1e-15,1))+np.column_stack([t,-t.sum(axis=1)]),axis=1)*(1-p[:,3,None])
        return q

def decisions(y,pred):
    cr=classification_report(y,pred,labels=[1,2,3,4],output_dict=True,zero_division=0)
    result={'n':len(y),'accuracy':float((y==pred).mean()),'macro_f1':cr['macro avg']['f1-score']}
    for grade in [1,2,3,4]:
        result.update({f'class{grade}_{key}':cr[str(grade)][key] for key in ['precision','recall','f1-score','support']})
        result[f'class{grade}_tp']=int(((y==grade)&(pred==grade)).sum())
        result[f'class{grade}_fp']=int(((y!=grade)&(pred==grade)).sum())
    return result

def threshold_for_budget(p,y,budget):
    negative=np.sort(p[y!=4])[::-1]
    if budget>=len(negative): return 0.
    return float(np.nextafter(negative[int(budget)],np.inf))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'verification.json').exists(): raise FileExistsError('Preserve completed experiment')
    paths=[ROOT/'Analysis/severity_runtime/runtime.joblib',REF/'2020Q4_model.joblib',REF/'2021_model.joblib',PREV/'2020Q4_correction.joblib',PREV/'2021_correction.joblib']
    hashes={str(p):sha256(p) for p in paths}
    dump('protocol.json',{'date':'2026-12-07','code_sha256':sha256(Path(__file__)),'protected':hashes,
       'schedule':'same earlier calibration/later evaluation IDs as source probability experiment;strict time/end/candidate-group purge',
       'probability':'freeze original P4 exactly, fit conditional1/2/3 log offsets only;2free zero-sum offsets;L2=.01;source min200non4,n/(n+5000) shrink to global;no search',
       'decisions':['raw argmax','source_bias argmax reference','protected probability argmax','raw grade4 flags unchanged; otherwise protected conditional argmax1-3','all grade2 baseline'],
       'alert':'separate binary grade4 alert; each score threshold fitted on calibration negatives to <= original calibration argmax grade4 FP count; globally fitted, no evaluation budget tuning',
       'limits':'different decision_grade and most_likely_grade explicit;grade4 classification preservation is by construction not new detection;source known only research;periods repeatedly observed;no final test/default change'})
    ends=ends_for_history(); probabilities=[]; results=[]; alerts=[]; checks=[]; thresholds=[]; intervals=[]; report_classes=[]
    for fold,cutoff in [('2020Q4','2020-12-01'),('2021','2021-07-01')]:
        meta=pd.read_csv(REF/f'{fold}_evaluation_rows.csv.gz',parse_dates=['start_time']); z=np.load(REF/f'{fold}_predictions.npz'); p=z['model']; y=z['true']; sources=meta.source.to_numpy()
        assert np.array_equal(z['base_row'],meta.base_row)
        cut=pd.Timestamp(cutoff); ev=meta.start_time.ge(cut).to_numpy()
        cal=(meta.start_time.lt(cut).to_numpy()&ends.reindex(meta.base_row).lt(cut).to_numpy()&~meta.event_group.isin(meta.loc[ev,'event_group']).to_numpy())
        oldcohort=next(c for c in json.loads((PREV/'cohorts.json').read_text()) if c['fold']==fold)
        assert cal.sum()==oldcohort['calibration_n'] and ev.sum()==oldcohort['evaluation_n']
        assert not set(meta.loc[cal,'event_group'])&set(meta.loc[ev,'event_group'])
        pc=p[cal]; yc=y[cal]; sc=sources[cal]; pe=p[ev]; ye=y[ev]; se=sources[ev]; me=meta.loc[ev].reset_index(drop=True)
        fitted=ProtectedThree().fit(pc,yc,sc); q=fitted.transform(pe,se); qc=fitted.transform(pc,sc)
        old=load_legacy_source(PREV/f'{fold}_correction.joblib'); oldp=old.transform(pe,se); oldc=old.transform(pc,sc)
        joblib.dump(old,OUT/f'{fold}_source_portable.joblib',compress=3)
        assert np.array_equal(q[:,3],pe[:,3]) and np.allclose(q.sum(axis=1),1) and np.isfinite(q).all()
        joblib.dump(fitted,OUT/f'{fold}_protected.joblib',compress=3)
        reload=joblib.load(OUT/f'{fold}_protected.joblib')
        np.testing.assert_allclose(reload.transform(pe[:25],se[:25]),q[:25],atol=1e-14)
        np.testing.assert_allclose(reload.transform(pe[:1],se[:1]),q[:1],atol=1e-14)
        rawpred=pe.argmax(axis=1)+1; protectedpred=q.argmax(axis=1)+1
        guard=np.where(rawpred==4,4,q[:,:3].argmax(axis=1)+1)
        assert np.array_equal(guard==4,rawpred==4)
        rules={'raw_argmax':rawpred,'source_bias_argmax':oldp.argmax(axis=1)+1,'protected_argmax':protectedpred,'protected_decision_keep4':guard,'all_grade2':np.full(len(ye),2)}
        scopes=[('all',np.ones(len(ye),bool))]+[(s,se==s) for s in sorted(set(se))]
        for name,prob in [('raw',pe),('source_bias',oldp),('protected',q)]:
            for scope,mask in scopes: probabilities.append({'fold':fold,'method':name,'scope':scope,**score(ye[mask],prob[mask])})
        for name,pred in rules.items():
            for scope,mask in scopes: results.append({'fold':fold,'rule':name,'scope':scope,**decisions(ye[mask],pred[mask])})
            cr=classification_report(ye,pred,labels=[1,2,3,4],output_dict=True,zero_division=0)
            for grade in [1,2,3,4]: report_classes.append({'fold':fold,'rule':name,'grade':grade,**cr[str(grade)]})
            pd.DataFrame(confusion_matrix(ye,pred,labels=[1,2,3,4]),index=[1,2,3,4],columns=[1,2,3,4]).to_csv(OUT/f'{fold}_{name}_confusion.csv')
        intervals.append({'fold':fold,'comparison':'protected minus raw',**block_interval(ye,q,pe,me.start_time)})
        budget=int(((yc!=4)&(pc.argmax(axis=1)==3)).sum())
        for name,cscore,escore in [('raw_p4',pc[:,3],pe[:,3]),('source_bias_p4',oldc[:,3],oldp[:,3])]:
            threshold=threshold_for_budget(cscore,yc,budget)
            achieved=int(((yc!=4)&(cscore>=threshold)).sum()); assert achieved<=budget
            thresholds.append({'fold':fold,'score':name,'threshold':threshold,'calibration_fp_budget':budget,'calibration_fp':achieved,'calibration_negative_n':int((yc!=4).sum())})
            for scope,mask in scopes:
                flag=escore[mask]>=threshold; truth=ye[mask]==4
                tp=int((flag&truth).sum()); fp=int((flag&~truth).sum())
                alerts.append({'fold':fold,'score':name,'scope':scope,'n':int(mask.sum()),'grade4_n':int(truth.sum()),'tp':tp,'fp':fp,'recall':tp/truth.sum() if truth.sum() else None,'precision':tp/(tp+fp) if tp+fp else 0,'false_positive_rate':fp/(~truth).sum()})
        np.savez_compressed(OUT/f'{fold}_evaluation.npz',base_row=me.base_row.to_numpy(),true=ye,probability=q,most_likely_grade=protectedpred,decision_grade=guard,raw_grade=rawpred)
        checks.append({'fold':fold,'calibration_ids_match_previous':True,'exact_P4_and_decision_preservation':True,'normalized_finite_reload_batch_parity':True})
        print(f'{fold}: probability/decision/alert comparisons completed',flush=True)
    pd.DataFrame(probabilities).to_csv(OUT/'probability_scores.csv',index=False); pd.DataFrame(results).to_csv(OUT/'decision_scores.csv',index=False)
    pd.DataFrame(alerts).to_csv(OUT/'grade4_alerts.csv',index=False); pd.DataFrame(report_classes).to_csv(OUT/'per_class.csv',index=False)
    dump('thresholds.json',thresholds); dump('paired_week_intervals.json',intervals)
    for path,h in hashes.items(): assert sha256(Path(path))==h
    dump('verification.json',{'checks':checks,'protected_hashes_unchanged':True,'no_test_used':True,'code_hash_matches':sha256(Path(__file__))==json.loads((OUT/'protocol.json').read_text())['code_sha256']})
    print(pd.DataFrame(results).query("scope=='all'")[['fold','rule','accuracy','macro_f1','class1_tp','class3_recall','class4_recall','class4_fp']].to_string(index=False))
    print(pd.DataFrame(alerts).query("scope=='all'").to_string(index=False))

if __name__=='__main__': main()
