"""Frozen temporal models: source-conditioned probability corrections, development only."""
from severity import ROOT, source_path
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.special import softmax
from severity_runtime import ROOT
from severity_calibration import ProbabilityCalibrator,score
from severity_diagnostic12 import block_interval,prior
from severity_stage234 import sha256

OUT=ROOT/'Analysis/severity_source_probability'; REF=ROOT/'Analysis/severity_diagnostic12'

def dump(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')

class SourceProbability:
    """3-offset calibration, source offsets shrunk toward global; unknown -> global."""
    def fit(self,p,y,sources):
        self.global_=ProbabilityCalibrator('class_bias',penalty=.01).fit(p,y)
        self.sources_={}; self.counts_={}; self.prior_=prior(y); self.priors_={}
        for source in sorted(set(sources)):
            mask=sources==source; n=int(mask.sum()); self.counts_[source]=n
            # Prespecified pseudo-count prevents tiny source estimates from dominating.
            self.priors_[source]=(np.bincount(y[mask],minlength=5)[1:]+5000*self.prior_)/(n+5000)
            if n>=200:
                fit=ProbabilityCalibrator('class_bias',penalty=.01).fit(p[mask],y[mask])
                weight=n/(n+5000)
                self.sources_[source]=weight*fit.theta_+(1-weight)*self.global_.theta_
        return self
    def transform(self,p,sources):
        offset=np.tile(self.global_.theta_,(len(p),1))
        for s,t in self.sources_.items(): offset[np.asarray(sources)==s]=t
        return softmax(np.log(np.clip(p,1e-15,1))+np.column_stack([offset,-offset.sum(axis=1)]),axis=1)
    def baseline(self,sources):
        q=np.tile(self.prior_,(len(sources),1))
        for s,t in self.priors_.items(): q[np.asarray(sources)==s]=t
        return q

def ends_for_history():
    idx=json.loads((ROOT/'Analysis/severity_rolling/cache_index.json').read_text())
    chunks=[]
    for year in ['2020','2021']:
        for n in idx[year]: chunks.append(pd.read_pickle(ROOT/'Analysis/severity_rolling/raw_cache'/n)[['base_row','end_time']])
    ends=pd.concat(chunks).set_index('base_row').end_time
    assert ends.index.is_unique
    return ends

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'verification.json').exists(): raise FileExistsError('Preserve completed experiment')
    protected=[ROOT/'Analysis/severity_runtime/runtime.joblib',ROOT/'Analysis/severity_priority123/step1_tuned_full.joblib',REF/'2020Q4_model.joblib',REF/'2021_model.joblib']
    hashes={str(p):sha256(p) for p in protected}
    dump('protocol.json',{'date':'2026-12-07','code_sha256':sha256(Path(__file__)),'protected':hashes,
        'folds':'strict2020Q4:Oct-Nov calibrate->Dec evaluate; strict2021:Jan-Jun calibrate->Jul-Dec evaluate',
        'time_event':'calibration end<evaluation cutoff; remove calibration candidate groups shared with evaluation; inherit strict model-training purge',
        'methods':['raw','global_bias_l2.01','source_bias_shrunk5000_l2.01','source_calibration_prior_shrunk5000','raw75_prior25','raw50_prior50'],
        'parameters':'no search; each source3free zero-sum offsets; min200rows;source shrink n/(n+5000);unknown source falls back global;prior pseudo-count5000 global',
        'uncertainty':'500 paired calendar-week resamples; differences versus raw; no performance-driven selection',
        'limits':'development periods previously inspected; source identities/production availability unresolved; no final test; no default/API replacement; external adapters and initial-report labels unavailable'})
    ends=ends_for_history(); records=[]; checks=[]; cohorts=[]; intervals=[]; top=[]; params=[]
    for fold,cutoff in [('2020Q4','2020-12-01'),('2021','2021-07-01')]:
        meta=pd.read_csv(REF/f'{fold}_evaluation_rows.csv.gz',parse_dates=['start_time']); z=np.load(REF/f'{fold}_predictions.npz'); p=z['model']; y=z['true']
        assert np.array_equal(z['base_row'],meta.base_row) and np.array_equal(y,meta.severity)
        cut=pd.Timestamp(cutoff); evaluate=meta.start_time.ge(cut).to_numpy()
        before=meta.start_time.lt(cut).to_numpy(); ready=ends.reindex(meta.base_row).lt(cut).to_numpy()
        linked=meta.event_group.isin(meta.loc[evaluate,'event_group']).to_numpy()
        calibrate=before&ready&~linked
        assert not set(meta.loc[calibrate,'event_group'])&set(meta.loc[evaluate,'event_group'])
        assert not set(meta.loc[calibrate,'base_row'])&set(meta.loc[evaluate,'base_row'])
        pc=p[calibrate]; yc=y[calibrate]; sc=meta.source.to_numpy()[calibrate]
        pe=p[evaluate]; ye=y[evaluate]; se=meta.source.to_numpy()[evaluate]; me=meta.loc[evaluate].reset_index(drop=True)
        fit=SourceProbability().fit(pc,yc,sc); joblib.dump(fit,OUT/f'{fold}_correction.joblib',compress=3)
        q=fit.baseline(se)
        methods={'raw':pe,'global_bias':fit.global_.transform(pe),'source_bias':fit.transform(pe,se),'source_prior':q,'mix25':.75*pe+.25*q,'mix50':.5*pe+.5*q}
        cohorts.append({'fold':fold,'calibration_n':int(calibrate.sum()),'evaluation_n':int(evaluate.sum()),'not_ready':int((before&~ready).sum()),'linked_calibration_removed':int((before&ready&linked).sum()),
            'calibration_counts':np.bincount(yc,minlength=5)[1:],'evaluation_counts':np.bincount(ye,minlength=5)[1:],'source_counts':fit.counts_})
        params.append({'fold':fold,'global_theta':fit.global_.theta_,'source_theta':fit.sources_,'prior':fit.prior_,'source_priors':fit.priors_})
        for method,prob in methods.items():
            assert np.isfinite(prob).all() and np.allclose(prob.sum(axis=1),1)
            scopes=[('all',np.ones(len(ye),bool))]+[(s,se==s) for s in sorted(set(se))]+[(m,me.start_time.dt.strftime('%Y-%m').eq(m).to_numpy()) for m in sorted(me.start_time.dt.strftime('%Y-%m').unique())]
            for scope,mask in scopes:
                result=score(ye[mask],prob[mask]); prev=result['class1_prevalence']; ap=result['class1_ap']
                records.append({'fold':fold,'method':method,'scope':scope,'class1_ap_lift':ap/prev if prev else None,**result})
            if method!='raw': intervals.append({'fold':fold,'comparison':method+' minus raw',**block_interval(ye,prob,pe,me.start_time)})
            ranking=np.argsort(-prob[:,0],kind='stable')
            for k in [100,1000,5000]: top.append({'fold':fold,'method':method,'k':k,'class1_hits':int((ye[ranking[:k]]==1).sum())})
        np.savez_compressed(OUT/f'{fold}_evaluation.npz',base_row=me.base_row.to_numpy(),true=ye,**methods)
        me.to_csv(OUT/f'{fold}_evaluation_rows.csv.gz',index=False)
        # Fit replay is independent of labels in evaluation; source is an explicit required metadata input.
        re=joblib.load(OUT/f'{fold}_correction.joblib')
        np.testing.assert_allclose(re.transform(pe[:30],se[:30]),methods['source_bias'][:30],atol=1e-14)
        np.testing.assert_allclose(re.transform(pe[:1],se[:1]),re.transform(pe[:30],se[:30])[:1],atol=1e-14)
        np.testing.assert_allclose(re.transform(pe[:3],np.array(['unseen']*3)),re.global_.transform(pe[:3]),atol=1e-14)
        checks.append({'fold':fold,'group_and_row_disjoint':True,'reload_batch_and_unknown_source_fallback':True,'finite_normalized':True})
        print(f'{fold} probability controls finished',flush=True)
    pd.DataFrame(records).to_csv(OUT/'scores.csv',index=False); pd.DataFrame(top).to_csv(OUT/'class1_topk.csv',index=False)
    dump('cohorts.json',cohorts); dump('parameters.json',params); dump('paired_week_intervals.json',intervals)
    for path,h in hashes.items(): assert sha256(Path(path))==h
    dump('verification.json',{'checks':checks,'protected_hashes_unchanged':True,'no_test_loaded':True,'code_hash_matches':sha256(Path(__file__))==json.loads((OUT/'protocol.json').read_text())['code_sha256']})
    print(pd.DataFrame(records).query("scope=='all'")[['fold','method','log_loss','brier','macro_f1','class1_tp','class1_fp','class3_recall','class4_recall']].to_string(index=False))

if __name__=='__main__': main()
