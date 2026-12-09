"""Temporal probability diagnostics and low-capacity calibration controls.

2021 H1(end<July)->H2; earlier fixed200-round model Oct-Nov(end<Dec)->Dec2020.
All are development experiments, not an untouched final test.
"""
from severity import ROOT, source_path
import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp
from sklearn.metrics import log_loss, classification_report, average_precision_score
from severity_stage234 import sha256


OUT=ROOT/'Analysis/severity_calibration'
PRIOR=ROOT/'Analysis/severity_priority123'
BASE=ROOT/'Analysis/severity_class1'
FAC=ROOT/'Analysis/severity_facilities'
AUDIT=ROOT/'Analysis/severity_source_audit'

class ProbabilityCalibrator:
    """Single temperature or three free zero-sum log-probability offsets."""
    def __init__(self,method='temperature',penalty=.01): self.method=method; self.penalty=penalty
    def fit(self,p,y):
        lp=np.log(np.clip(p,1e-15,1)); yi=np.asarray(y,dtype=int)-1
        initial=np.zeros(1 if self.method=='temperature' else 3)
        def loss(theta):
            if self.method=='temperature':
                logits=lp/np.exp(theta[0]); reg=0
            else:
                offset=np.r_[theta,-theta.sum()]; logits=lp+offset; reg=self.penalty*np.mean(offset**2)/2
            return float(np.mean(logsumexp(logits,axis=1)-logits[np.arange(len(yi)),yi])+reg)
        bounds=[(np.log(.1),np.log(10))] if self.method=='temperature' else [(-8,8)]*3
        fit=minimize(loss,initial,method='L-BFGS-B',bounds=bounds,options={'maxiter':200,'ftol':1e-11})
        if not fit.success: raise RuntimeError(str(fit.message))
        self.theta_=fit.x; self.optimization_success_=bool(fit.success)
        self.training_count_=len(y); self.class_counts_=np.bincount(yi,minlength=4).tolist()
        return self
    def transform(self,p):
        lp=np.log(np.clip(p,1e-15,1))
        logits=lp/np.exp(self.theta_[0]) if self.method=='temperature' else lp+np.r_[self.theta_,-self.theta_.sum()]
        return softmax(logits,axis=1)

def dump(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')

def score(y,p):
    pred=p.argmax(axis=1)+1; one=y[:,None]==np.arange(1,5)
    cr=classification_report(y,pred,labels=[1,2,3,4],output_dict=True,zero_division=0)
    out={'n':len(y),'log_loss':log_loss(y,p,labels=[1,2,3,4]),'brier':float(np.mean(np.sum((p-one)**2,axis=1))),
         'macro_f1':cr['macro avg']['f1-score'],'accuracy':float(np.mean(y==pred))}
    for j in range(4):
        k=j+1
        out.update({f'class{k}_n':int((y==k).sum()),f'class{k}_mean_probability':float(p[:,j].mean()),
          f'class{k}_prevalence':float((y==k).mean()),f'class{k}_brier':float(np.mean((p[:,j]-(y==k))**2)),
          f'class{k}_ap':average_precision_score(y==k,p[:,j]) if (y==k).any() else None,
          f'class{k}_recall':cr[str(k)]['recall'],f'class{k}_tp':int(((y==k)&(pred==k)).sum()),
          f'class{k}_fp':int(((y!=k)&(pred==k)).sum())})
    return out

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    refs={'baseline':FAC/'lightgbm_full_none_facilities.joblib','tuned':PRIOR/'step1_tuned_full.joblib'}
    hashes={k:sha256(v) for k,v in refs.items()}
    dump('protocol.json',{'date':'2026-12-07','code_sha256':sha256(Path(__file__)),'model_hashes':hashes,
       'methods':['raw','temperature','class_bias_l2_0.01','training_prior','calibration_prior'],
       'temperature_bounds':[.1,10],'bias_parameterization':'3 free offsets plus negative sum;L2=0.01 fixed; no lambda search',
       'schedule':'2021calibrationJan-Jun,end<July1; evaluationJul-Dec; earlier baseline2020calibrationOct-Nov,end<Dec1; evaluationDec',
       'models_frozen':True,'test_used':False,'selection':'no automatic model promotion or probability API change',
       'limits':'2021 repeatedly inspected development data; original2021 weather/cohort convention retained; earlier window frozen training-only weather; all diagnostics are descriptive; minority support may be inadequate'})
    trace=pd.read_csv(ROOT/'Analysis/severity_stage234/trace.csv.gz').set_index('task_row')
    idx=json.loads((ROOT/'Analysis/severity_rolling/cache_index.json').read_text())
    parts=[]
    for year in ['2020','2021']:
        for name in idx[year]:
            frame=pd.read_pickle(ROOT/'Analysis/severity_rolling/raw_cache'/name)
            parts.append(frame[['base_row','start_time','end_time','source']].copy())
    meta=pd.concat(parts).set_index('base_row'); assert meta.index.is_unique
    cohorts=[]; allscores=[]; diag=[]; reliability=[]; parameters=[]; checks=[]
    for fold,modelname in [('2021','baseline'),('2021','tuned'),('2020Q4','baseline')]:
        if fold=='2021':
            path=FAC/'validation.npz' if modelname=='baseline' else PRIOR/'step1_tuned_full_validation.npz'
            saved=np.load(path); taskids=saved['task_row']; rows=trace.loc[taskids].base_row.to_numpy()
            assert trace.loc[taskids].split.eq('val').all()
            hist_y=np.load(BASE/'train_labels.npy')
            train_rows=set(trace.loc[np.load(BASE/'train_rowids.npy')].base_row)
            cut=pd.Timestamp('2021-07-01'); first=pd.Timestamp('2021-01-01'); end=pd.Timestamp('2022-01-01')
        else:
            saved=np.load(AUDIT/'2020Q4_mixed_validation.npz'); rows=saved['base_row']
            hist_y=np.load(PRIOR/'inner_train_labels.npy'); train_rows=set(np.load(PRIOR/'inner_train_base_rows.npy'))
            cut=pd.Timestamp('2020-12-01'); first=pd.Timestamp('2020-10-01'); end=pd.Timestamp('2021-01-01')
        truth_key='true'; y=saved[truth_key].astype(int); p=saved['probabilities']; raw=meta.loc[rows].reset_index()
        assert len(set(rows)&train_rows)==0 and len(set(rows))==len(rows)
        cal=(raw.start_time.ge(first)&raw.start_time.lt(cut)&raw.end_time.lt(cut)).to_numpy()
        ev=(raw.start_time.ge(cut)&raw.start_time.lt(end)).to_numpy()
        assert not (cal&ev).any() and cal.any() and ev.any()
        assert raw.loc[cal].end_time.max()<raw.loc[ev].start_time.min()
        name=fold+'_'+modelname
        print(name,'calibration',int(cal.sum()),'later evaluation',int(ev.sum()),flush=True)
        cohort={'fold':fold,'model':modelname,'calibration_n':int(cal.sum()),'evaluation_n':int(ev.sum()),'excluded_boundary_n':int((~cal&~ev).sum()),
          'calibration_class_counts':np.bincount(y[cal]-1,minlength=4).tolist(),'evaluation_class_counts':np.bincount(y[ev]-1,minlength=4).tolist(),
          'model_train_rows':len(train_rows),'train_cal_eval_disjoint':True,'cal_max_end':str(raw.loc[cal].end_time.max()),'eval_min_start':str(raw.loc[ev].start_time.min())}
        cohorts.append(cohort)
        pd.DataFrame({'base_row':rows,'calibration':cal,'evaluation':ev}).to_csv(OUT/f'{name}_cohort.csv.gz',index=False)
        # Diagnose original scores by calendar month and source, before calibration.
        raw['month']=raw.start_time.dt.strftime('%Y-%m')
        for dimension in ['month','source']:
            for value,pos in raw.groupby(dimension,observed=True).indices.items():
                diag.append({'fold':fold,'model':modelname,'dimension':dimension,'value':value,**score(y[pos],p[pos])})
        pe=p[ev]; ye=y[ev]; transforms={'raw':pe}
        for method in ['temperature','class_bias']:
            begin=time.perf_counter(); estimator=ProbabilityCalibrator(method).fit(p[cal],y[cal])
            q=estimator.transform(pe); transforms[method]=q
            joblib.dump({'calibrator':estimator,'frozen_model':str(refs[modelname] if fold=='2021' else AUDIT/'2020Q4_mixed.joblib'),
              'scope':'development temporal experiment;calibration-trained not independently certified','cohort':cohort},OUT/f'{name}_{method}.joblib',compress=3)
            loaded=joblib.load(OUT/f'{name}_{method}.joblib')['calibrator']; np.testing.assert_allclose(q[:30],loaded.transform(pe[:30]))
            if method=='temperature': assert np.array_equal(pe.argmax(axis=1),q.argmax(axis=1))
            parameters.append({'fold':fold,'model':modelname,'method':method,'theta':estimator.theta_.tolist(),'fit_seconds':time.perf_counter()-begin,'penalty':estimator.penalty,'converged':True})
        for method,yy in [('training_prior',hist_y),('calibration_prior',y[cal])]:
            prior=(np.bincount(yy-1,minlength=4)+.5)/(len(yy)+2)
            transforms[method]=np.tile(prior,(len(ye),1))
        for method,q in transforms.items():
            assert np.isfinite(q).all() and (q>=0).all() and np.allclose(q.sum(axis=1),1)
            allscores.append({'fold':fold,'model':modelname,'method':method,'group':'all',**score(ye,q)})
            eraw=raw.loc[ev].reset_index(drop=True)
            for dimension in ['month','source']:
                for value,pos in eraw.groupby(dimension,observed=True).indices.items():
                    allscores.append({'fold':fold,'model':modelname,'method':method,'group':dimension+':'+str(value),**score(ye[pos],q[pos])})
            if method in ['raw','temperature','class_bias']:
                np.savez_compressed(OUT/f'{name}_{method}_evaluation.npz',base_row=rows[ev],true=ye,probabilities=q)
                for j in range(4):
                    # Rare-class detailed low-probability bins; shared fixed bins for all methods.
                    edges=np.array([0,1e-5,1e-4,1e-3,.01,.05,.1,.2,.4,.6,.8,1.0000001])
                    bins=np.digitize(q[:,j],edges)-1
                    for k in range(len(edges)-1):
                        select=bins==k
                        if select.any(): reliability.append({'fold':fold,'model':modelname,'method':method,'grade':j+1,'lo':edges[k],'hi':min(1,edges[k+1]),'n':int(select.sum()),'positive_n':int((ye[select]==j+1).sum()),'mean_probability':float(q[select,j].mean()),'observed_rate':float((ye[select]==j+1).mean())})
        checks.append({'name':name,'disjoint':True,'reload_parity':True,'finite_normalized':True,'temperature_argmax_invariant':True})
    pd.DataFrame(diag).to_csv(OUT/'raw_diagnostics_month_source.csv',index=False)
    scores=pd.DataFrame(allscores); scores.to_csv(OUT/'temporal_scores.csv',index=False)
    pd.DataFrame(reliability).to_csv(OUT/'reliability_bins.csv',index=False)
    dump('cohorts.json',cohorts); dump('calibrator_parameters.json',parameters)
    changes=[]
    for _,row in scores.loc[scores.method.isin(['temperature','class_bias'])].iterrows():
        ref=scores.loc[scores.fold.eq(row.fold)&scores.model.eq(row.model)&scores.group.eq(row.group)&scores.method.eq('raw')].iloc[0]
        changes.append({'fold':row.fold,'model':row.model,'method':row.method,'group':row.group,**{'delta_'+k:row[k]-ref[k] for k in ['log_loss','brier','macro_f1','class1_tp','class1_fp','class3_recall','class4_recall']}})
    pd.DataFrame(changes).to_csv(OUT/'calibration_gains_losses.csv',index=False)
    assert hashes=={k:sha256(v) for k,v in refs.items()}
    assert sha256(Path(__file__))==json.loads((OUT/'protocol.json').read_text())['code_sha256']
    dump('verification.json',{'checks':checks,'model_hashes_unchanged':True,'frozen_code_matches':True,'test_used':False,'calibration_penalty_selected_without_evaluation_search':True})
    text=['概率诊断和时序校准（2026-12-07）','',
      '模型冻结，不重训；2021原设施200轮与主力274轮，2020Q4仅既有200轮固定对照。',
      '先更新累计经验再执行。训练/校准/评估base_row集合无交集；校准标签end_time必须早于评估起点。旧跨边界回流训练记录因仅用val集合而排除。缺少实际标签发布时间和模糊重复事件真值，不能声称完全消除所有报告级泄漏。',
      '校准原概率log取1e-15下限；温度T∈[0.1,10]；类别偏置3自由度零和、固定L2=0.01。无正则系数搜索；历史比例加0.5平滑，近期比例仅由校准段计算。',
      '2021H1校准、H2后续评估；2020Oct-Nov校准、Dec后续评估。前者沿用原准备天气，后者采用训练冻结天气，两窗不可当作纯时间因果比较。2021已反复查看，均是开发证据，不是独立最终测试。',
      '完整校准/评估样本：',json.dumps(cohorts,ensure_ascii=False,indent=2),'',
      '后续全体评估：',scores.loc[scores.group.eq('all'),['fold','model','method','n','log_loss','brier','macro_f1','class1_n','class1_mean_probability','class1_prevalence','class1_tp','class1_fp','class3_recall','class4_recall']].to_string(index=False),
      '', '原概率按月/来源诊断见raw_diagnostics_month_source.csv，校准后分组见temporal_scores.csv；低概率细分可靠性见reliability_bins.csv。Brier/Log loss不单独衡量校准，也受区分能力影响。无1级分组的AP为空，不能解释为可靠识别。',
      '温度缩放保持每条最大概率等级，原1级TP/召回不能因此提高；多类重归一化可能改变跨记录的某一类概率排序。偏置可改变等级与误报，需同时比较各级。',
      '所有校准器仅为实验包；不改变severity_probability.py默认版本，也不将probability_calibrated=false直接改为true。标签与来源规则差异、缺少现场输入，均无法凭校准修复。',
      '实际部署前仍需统一预处理，并在未用于方法选择的后续数据上确认。测试集保留。']
    (OUT/'report.txt').write_text('\n'.join(text),encoding='utf-8')
    print(scores.loc[scores.group.eq('all'),['fold','model','method','log_loss','brier','macro_f1','class1_n','class1_mean_probability','class1_prevalence','class1_tp','class1_fp']].to_string(index=False),flush=True)

if __name__=='__main__': main()
