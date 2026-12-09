"""Fixed-parameter A/B/C/D development comparison; reuse strict temporal caches.
Run: python -u severity_feature_comparison.py
Completed outputs are preserved; interrupted runs resume saved A/B/C predictions.
"""
from severity import ROOT, source_path
import gc
import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from severity_diagnostic12 import load, event_groups, prior, block_interval
from severity_calibration import score
from severity_priority123 import predict_lgb
from severity_stage234 import ROOT, FACILITIES, sha256

OUT = ROOT / 'Analysis/severity_feature_comparison'
REF = ROOT / 'Analysis/severity_diagnostic12'


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
        default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item() if isinstance(x, np.generic) else str(x)), encoding='utf-8')


def inventory():
    rows = [
        ('severity_class1', '旧回顾性划分；上游天气', '复用历史算法/权重结论；不混入严格时序排名', '原28列；200轮；含线性/权重对照'),
        ('severity_facilities', '旧划分1907547/669802', '保留B→D历史证据；本轮需补同严格划分B', '同旧样本、200轮；天气上游依赖'),
        ('severity_geo_ablation', '旧划分；保留部分地理', '地理诊断；不是A/B/C/D对照', '仅去县/城市/邮编；未重拟合天气'),
        ('severity_priority123', '旧划分和内部开发', '参数来源与稀有类探索；不直接作公平特征比较', '配置与候选/权重不同'),
        ('severity_rolling', '滚动开发窗口', '跨期诊断；不直接合并指标', '逐窗模型和样本范围不同'),
        ('severity_runtime', '旧划分；冻结训练天气', '复用输入契约、批次一致处理和服务工程', '完整2021；非严格跨边界划分'),
        ('severity_diagnostic12', '严格2020Q4/2021；训练起止均早于截止且疑似组隔离', '直接复用D和三种比例基线；A/B/C缺失', '274轮；冻结训练天气/词表；同40列缓存'),
        ('severity_calibration', '较早修正→较晚评估；旧队列', '概率修正诊断；不混入全2021特征比较', '评价窗口与预处理不同'),
        ('severity_source_probability', '严格模型；2020Dec/2021H2', '单列来源已知研究对照', '需要Source；修正后预测；非同等输入'),
        ('severity_protected_decision', '2020Dec/2021H2；显式决策', '单列来源/决策研究对照', '含门控和保护；拟合与门控选择未独立'),
        ('severity_source_audit', '来源/覆盖审计', '复用解释证据', '不是统一特征实验'),
        ('severity_conflict_probability', '标签冲突与概率诊断', '复用解释证据', '不是统一特征实验'),
    ]
    records = []
    for name, cohort, reuse, limitation in rows:
        folder = ROOT / 'Analysis' / name
        records.append(dict(experiment=name, cohort=cohort, reuse_decision=reuse, limitation=limitation,
            protocol=str((folder/'protocol.json').relative_to(ROOT)), protocol_exists=(folder/'protocol.json').exists(),
            evidence_sha256=sha256(folder/'protocol.json') if (folder/'protocol.json').exists() else None))
    pd.DataFrame(records).to_csv(OUT/'experiment_inventory.csv', index=False, encoding='utf-8-sig')


def details(y, p):
    result = score(y, p)
    cr = classification_report(y, p.argmax(1)+1, labels=[1,2,3,4], output_dict=True, zero_division=0)
    for k in range(1,5):
        result[f'class{k}_precision'] = cr[str(k)]['precision']
        result[f'class{k}_f1'] = cr[str(k)]['f1-score']
        result[f'class{k}_fn'] = result[f'class{k}_n']-result[f'class{k}_tp']
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/'verification.json').exists():
        raise FileExistsError('Completed comparison exists; preserve outputs')
    inventory()
    ref_protocol = json.loads((REF/'protocol.json').read_text())
    ref_cohorts = json.loads((REF/'cohorts.json').read_text())
    bundle = joblib.load(REF/'2021_model.joblib')
    cols = bundle['inputs'].columns
    a = [c for c in cols if c in ['start_lat','start_lng','hour_sin','hour_cos','weekday_sin','weekday_cos','month_sin','month_cos','county','city','zipcode','state','sunrise_sunset']]
    groups = {'A':a, 'B':[c for c in cols if c not in FACILITIES], 'C':[c for c in cols if c in a+FACILITIES], 'D':cols}
    assert [len(groups[k]) for k in groups] == [13,28,25,40]
    assert not {'source','severity','duration_min','end_time'} & set(cols)
    del bundle
    protected = [REF/'protocol.json', REF/'cohorts.json', ROOT/'Analysis/severity_runtime/runtime.joblib',
                 ROOT/'Analysis/severity_class1/baseline_registry.json']
    for fold in ['2020Q4','2021']:
        protected.extend(REF/f'{fold}_{suffix}' for suffix in ['model.joblib','train.npy','val.npy','predictions.npz','evaluation_rows.csv.gz'])
    hashes = {str(p.relative_to(ROOT)):sha256(p) for p in protected}
    protocol = dict(date='2026-12-08', experiment='source_unknown_fixed_feature_comparison_v1',
        code_sha256=sha256(Path(__file__)), protected_hashes=hashes, params=ref_protocol['params'], groups=groups,
        strict_time=ref_protocol['strict_time'], event_candidate=ref_protocol['event_candidate'],
        reuse='D plus training/recent90/source90 priors from severity_diagnostic12; verify row IDs, labels, encoding, priors, model parity; A/B/C train same cached columns',
        controls='same rows/labels/parameters/seed/train-only vocabulary and weather; no calibration/weights/search/early-stop; subset categorical indices remapped',
        schedule=['train<2020-10-01, evaluate2020Q4','train<2021-01-01, evaluate2021'],
        baselines='training-majority one-hot (logloss clips zeros); training prior/recent90 prior with0.5 smoothing; source90 diagnostic only',
        feature_scope='Day/Night is time/location; weather flags belong to B/D; A/C use same weather-eligible cohort; no Source predictor',
        interpretation='fixed learning procedure increment, not causal; .9 feature sampling changes with feature set; one seed; development only;274 rounds previously selected on2020Q4',
        test='2022/2023 not loaded or predicted; final selection/confirmation is later work')
    if (OUT/'protocol.json').exists():
        assert json.loads((OUT/'protocol.json').read_text()) == protocol, 'Resume protocol mismatch'
    else:
        dump('protocol.json', protocol)
    print('Protocol written before training; reconstructing historical cohorts', flush=True)
    f = load()
    f['event_group'] = event_groups(f)
    allscores, intervals, timings, checks = [], [], [], []
    for fold, cutoff, end in [('2020Q4','2020-10-01','2021-01-01'),('2021','2021-01-01','2022-01-01')]:
        cut, stop = pd.Timestamp(cutoff), pd.Timestamp(end)
        val = f.loc[f.start_time.ge(cut)&f.start_time.lt(stop)].copy()
        candidates = f.loc[f.start_time.lt(cut)&f.end_time.lt(cut)]
        train = candidates.loc[~candidates.event_group.isin(val.event_group.unique())]
        cohort = next(c for c in ref_cohorts if c['fold']==fold)
        assert len(train)==cohort['train_n'] and len(val)==cohort['val_n']
        assert not set(train.event_group)&set(val.event_group)
        assert train.end_time.max()<cut
        saved = np.load(REF/f'{fold}_predictions.npz')
        meta = pd.read_csv(REF/f'{fold}_evaluation_rows.csv.gz')
        for name in ['base_row','task_row','event_group','severity']:
            np.testing.assert_array_equal(meta[name], val[name])
        y, yt = val.severity.to_numpy(dtype=int), train.severity.to_numpy(dtype=int)
        np.testing.assert_array_equal(saved['base_row'],val.base_row)
        np.testing.assert_array_equal(saved['true'],y)
        x, xv = [np.load(REF/f'{fold}_{s}.npy', mmap_mode='r') for s in ['train','val']]
        old = joblib.load(REF/f'{fold}_model.joblib')
        assert old['model'].get_params()==protocol['params'] and old['inputs'].columns==cols
        for raw, arr in [(train,x),(val,xv)]:
            ix = np.linspace(0,len(raw)-1,50,dtype=int)
            np.testing.assert_array_equal(old['inputs'].encode(old['weather'].transform(raw.iloc[ix])),arr[ix])
        np.testing.assert_allclose(predict_lgb(old['model'],xv[:50],cols),saved['model'][:50],rtol=1e-12,atol=1e-12)
        recent = train.loc[train.start_time.ge(cut-pd.Timedelta(days=90))]
        np.testing.assert_allclose(saved['training_prior'], np.broadcast_to(prior(yt),(len(y),4)))
        np.testing.assert_allclose(saved['recent90_prior'],np.broadcast_to(prior(recent.severity),(len(y),4)))
        sourcep=saved['recent90_prior'].copy()
        for source, g in recent.groupby('source',observed=True):
            sourcep[val.source.eq(source).to_numpy()] = prior(g.severity)
        np.testing.assert_allclose(saved['recent90_source_prior'],sourcep)
        np.save(OUT/f'{fold}_train_base_rows.npy',train.base_row.to_numpy())
        majority=np.zeros((len(y),4)); majority[:,np.bincount(yt,minlength=5)[1:].argmax()]=1
        methods={'D':saved['model'],'training_majority':majority,'training_prior':saved['training_prior'],
                 'recent90_prior':saved['recent90_prior'],'recent90_source_prior':sourcep}
        for method in ['A','B','C']:
            names = groups[method]; ix = [cols.index(c) for c in names]
            target = OUT/f'{fold}_{method}_model.joblib'
            predpath = OUT/f'{fold}_{method}_predictions.npz'
            if predpath.exists():
                checkpoint=np.load(predpath)
                np.testing.assert_array_equal(checkpoint['base_row'],val.base_row)
                np.testing.assert_array_equal(checkpoint['true'],y)
                p=checkpoint['probabilities']; pack=joblib.load(target)
                elapsed=pack['fit_seconds']
            else:
                print(f'Training {fold} {method}: {len(names)} features',flush=True)
                model=lgb.LGBMClassifier(**protocol['params']); t=time.perf_counter()
                model.fit(pd.DataFrame(x[:,ix],columns=names),yt,
                    categorical_feature=[names.index(cols[j]) for j in old['inputs'].categorical if cols[j] in names])
                elapsed=time.perf_counter()-t
                p=predict_lgb(model,xv[:,ix],names)
                pack=dict(model=model,full_inputs=old['inputs'],weather=old['weather'],columns=names,
                    fit_seconds=elapsed,status='development_only',protocol_sha256=sha256(OUT/'protocol.json'))
                joblib.dump(pack,target,compress=3)
                np.savez_compressed(predpath,base_row=val.base_row.to_numpy(),true=y,probabilities=p)
            re=joblib.load(target)
            assert re['protocol_sha256']==sha256(OUT/'protocol.json')
            raw=val.iloc[:30]
            encoded=re['full_inputs'].encode(re['weather'].transform(raw))[:,ix]
            np.testing.assert_allclose(predict_lgb(re['model'],encoded,names),p[:30],rtol=1e-12,atol=1e-12)
            methods[method]=p
            timings.append(dict(fold=fold,method=method,features=len(names),fit_seconds=elapsed))
            del pack,re; gc.collect()
        for method,p in methods.items():
            assert p.shape==(len(y),4) and np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1)
            scopes=[('all',np.ones(len(y),bool))]
            scopes += [('source:'+s,val.source.eq(s).to_numpy()) for s in sorted(val.source.unique())]
            scopes += [('month:'+s,val.calendar_month.eq(s).to_numpy()) for s in sorted(val.calendar_month.unique())]
            for scope,mask in scopes:
                allscores.append(dict(fold=fold,method=method,scope=scope,information='source_known_diagnostic' if method=='recent90_source_prior' else 'source_unknown',**details(y[mask],p[mask])))
            pd.DataFrame(confusion_matrix(y,p.argmax(1)+1,labels=[1,2,3,4]),index=[1,2,3,4],columns=[1,2,3,4]).to_csv(OUT/f'{fold}_{method}_confusion.csv')
        for candidate,reference in [('B','A'),('C','A'),('D','B'),('D','C'),('D','A'),('D','recent90_prior'),('A','recent90_prior')]:
            intervals.append(dict(fold=fold,candidate=candidate,reference=reference,**block_interval(y,methods[candidate],methods[reference],val.start_time)))
        checks.append(dict(fold=fold,train_n=len(train),val_n=len(val),row_label_parity=True,encoding_sample_parity=True,prior_parity=True,reload_parity=True,candidate_group_overlap=0))
        pd.DataFrame(allscores).to_csv(OUT/'scores.csv',index=False)
        dump('paired_week_intervals.json',intervals); dump('cohort_verification.json',checks)
        print(f'{fold} completed',flush=True)
        del train,val,candidates,old,x,xv,methods,saved; gc.collect()
    scores=pd.DataFrame(allscores)
    scores.loc[scores.scope.eq('all')].to_csv(OUT/'overall_scores.csv',index=False)
    pd.DataFrame(timings).to_csv(OUT/'fit_times.csv',index=False)
    deltas=[]
    for fold in ['2020Q4','2021']:
        s=scores.loc[scores.fold.eq(fold)&scores.scope.eq('all')].set_index('method')
        for candidate,reference in [('B','A'),('C','A'),('D','B'),('D','C'),('D','A'),('D','recent90_prior')]:
            deltas.append(dict(fold=fold,candidate=candidate,reference=reference,**{k:float(s.loc[candidate,k]-s.loc[reference,k]) for k in ['log_loss','brier','macro_f1','accuracy','class1_recall','class3_recall','class4_recall','class1_fp','class4_fp']}))
    pd.DataFrame(deltas).to_csv(OUT/'feature_deltas.csv',index=False)
    assert all(sha256(ROOT/p)==h for p,h in hashes.items())
    dump('verification.json',dict(protected_hashes_unchanged=True,code_hash_matches=sha256(Path(__file__))==protocol['code_sha256'],
        probability_and_reload_checks=True,same_cohort_and_cached_encoding=True,source_excluded_from_ABCD=True,
        test_rows_loaded=False,independent_confirmation=False,completed_methods=['A','B','C','D','training_majority','training_prior','recent90_prior','recent90_source_prior']))
    print('Completed fixed feature comparison',flush=True)


if __name__=='__main__':
    main()
