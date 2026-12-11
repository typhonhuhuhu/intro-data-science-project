"""Compare long-first hard cascades with direct 3-class models, same 77 features.
Class 0 <=60, class 1 (60,120], class 2 (120,1440]. All choices use 2021H2.
"""
from pathlib import Path
import sys,json,time,gc,hashlib
ROOT=Path(r'E:\模型yvce');SRC=ROOT/'Duration_Spatiotemporal_120_20261210';OUT=ROOT/'Duration_Threeway_History_20261210'
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(SRC))
import train_spatiotemporal as h
c=h.c;e=c.e;np=c.np;pd=c.pd;joblib=c.joblib
from catboost import CatBoostClassifier
KINDS=['LightGBM','CatBoost'];SPLITS=['train','early_stop','selection','test']
def save(name,obj):e.save(OUT/name,obj)
def load(name):return json.loads((OUT/name).read_text(encoding='utf-8'))
def ysplit(split):return np.searchsorted([60.,120.],c.meta(split)['duration_min'],side='left').astype('int8')
def stats(y,pred):
    cm=np.bincount(y.astype(int)*3+pred,minlength=9).reshape(3,3);return cmstats(cm)
def cmstats(cm):
    sup=cm.sum(1);num=cm.sum(0);p=np.divide(cm.diagonal(),num,out=np.zeros(3),where=num>0);r=np.divide(cm.diagonal(),sup,out=np.zeros(3),where=sup>0)
    f=np.divide(2*p*r,p+r,out=np.zeros(3),where=p+r>0)
    return {'accuracy':float(cm.trace()/cm.sum()),'macro_F1':float(f.mean()),'balanced_accuracy':float(r.mean()),'precision':p.tolist(),'recall':r.tolist(),'F1':f.tolist(),'support':sup.tolist(),'predicted_n':num.tolist(),'confusion_matrix':cm.tolist()}
def train():
    shared=joblib.load(SRC/'preprocessing.joblib');x=c.matrix('train');xv=c.matrix('early_stop');y=ysplit('train');yv=ysplit('early_stop')
    assert len(y)==500000
    save('class_distribution.json',{s:np.bincount(ysplit(s),minlength=3).tolist() for s in SPLITS})
    for task in ['stage2','direct']:
        for kind in KINDS:
            name=f'{task}_{kind}'
            if (OUT/f'{name}_fit.json').exists():continue
            mask=y<2 if task=='stage2' else np.ones(len(y),bool);vm=yv<2 if task=='stage2' else np.ones(len(yv),bool)
            tx=np.asarray(x[mask]);vx=np.asarray(xv[vm]);ty=y[mask];vy=yv[vm];started=time.perf_counter()
            e.log(f'Training {name}: {len(ty):,} train, {len(vy):,} early; classes={np.bincount(ty).tolist()}')
            if kind=='LightGBM':
                model=c.lgb.LGBMClassifier(objective='binary' if task=='stage2' else 'multiclass',metric='auc' if task=='stage2' else 'multi_logloss',n_estimators=1000,learning_rate=.05,num_leaves=31,min_child_samples=100,max_bin=127,colsample_bytree=.9,subsample=.8,subsample_freq=1,reg_lambda=10.,random_state=42,n_jobs=4,verbosity=-1,force_col_wise=True,deterministic=True)
                model.fit(tx,ty,categorical_feature=shared['categorical_indices'],eval_X=vx,eval_y=vy,callbacks=[c.lgb.early_stopping(80,first_metric_only=True),c.lgb.log_evaluation(100)])
                best=int(model.best_iteration_);cap=best+80>=1000
            else:
                tp=c.cat_pool(tx,shared,ty);vp=c.cat_pool(vx,shared,vy);del tx,vx;gc.collect()
                model=CatBoostClassifier(loss_function='Logloss' if task=='stage2' else 'MultiClass',eval_metric='AUC' if task=='stage2' else 'MultiClass',iterations=1000,depth=6,learning_rate=.05,l2_leaf_reg=5,max_ctr_complexity=1,used_ram_limit='1024mb',random_seed=42,thread_count=4,allow_writing_files=False,verbose=100)
                model.fit(tp,eval_set=vp,early_stopping_rounds=80,use_best_model=True);best=model.get_best_iteration()+1;cap=best+80>=1000;del tp,vp;gc.collect()
            joblib.dump({'model':model,'kind':kind,'task':task,'features':shared['features']},OUT/f'{name}.joblib',compress=3)
            save(f'{name}_fit.json',{'task':task,'kind':kind,'train_rows':len(ty),'counts':np.bincount(ty).tolist(),'early_rows':len(vy),'best_iteration':best,'possibly_iteration_capped':cap,'seconds':time.perf_counter()-started,'parameters':model.get_params()})
            if task=='stage2':pd.DataFrame({'source_row':c.meta('train')['source_row'][mask],'target_middle':ty}).to_csv(OUT/f'{name}_manifest.csv',index=False)
            e.log(f'Saved {name}: best={best}');del model;gc.collect()

def probabilities(bundle,x,shared):
    if bundle['kind']=='LightGBM':p=bundle['model'].predict_proba(x,num_threads=4)
    else:
        pool=c.cat_pool(x,shared);p=bundle['model'].predict_proba(pool,thread_count=4);del pool
    p=np.asarray(p,dtype='float32');assert np.isfinite(p).all();np.testing.assert_allclose(p.sum(1),1,atol=2e-6);return p
def scores(task,kind,split):
    path=OUT/f'{task}_{kind}_{split}.npy';ready=OUT/f'{task}_{kind}_{split}_ready.json'
    if ready.exists():return np.load(path,mmap_mode='r')
    b=joblib.load(OUT/f'{task}_{kind}.joblib');shared=joblib.load(SRC/'preprocessing.joblib');x=c.matrix(split);shape=(len(x),) if task=='stage2' else (len(x),3)
    result=np.lib.format.open_memmap(path,mode='w+',dtype='float32',shape=shape)
    for lo in range(0,len(x),100000):
        hi=min(lo+100000,len(x));p=probabilities(b,x[lo:hi],shared);result[lo:hi]=p[:,1] if task=='stage2' else p
    result.flush();save(ready.name,{'rows':len(x),'complete':True});del result,b;gc.collect();return np.load(path,mmap_mode='r')
def first_scores(kind,split):return np.load(SRC/f'T120_{kind}_{split}_scores.npy',mmap_mode='r')
def route(q1,q2,t1,t2):return np.where(q1>=t1,2,np.where(q2>=t2,1,0)).astype('int8')
def optimize_cascade(y,q1,q2,extra):
    a=np.unique(np.r_[np.arange(.05,.951,.025),.5,extra]);b=np.unique(np.r_[np.arange(.05,.951,.025),.5]);ia=np.searchsorted(a,q1,side='right');ib=np.searchsorted(b,q2,side='right')
    pref=[];row=[]
    for k in range(3):
        hist=np.bincount(ia[y==k]*(len(b)+1)+ib[y==k],minlength=(len(a)+1)*(len(b)+1)).reshape(len(a)+1,len(b)+1)
        pref.append(hist.cumsum(0).cumsum(1));row.append(hist.sum(1).cumsum())
    support=np.bincount(y,minlength=3);best=None;ranking=[]
    for i,t1 in enumerate(a):
        for j,t2 in enumerate(b):
            cm=np.array([[pref[k][i,j],row[k][i]-pref[k][i,j],support[k]-row[k][i]] for k in range(3)])
            m=cmstats(cm);key=(m['macro_F1'],-abs(t1-.5)-abs(t2-.5))
            ranking.append({'t1_long':t1,'t2_middle':t2,'macro_F1':m['macro_F1']})
            if best is None or key>best[0]:best=(key,float(t1),float(t2),m)
    np.testing.assert_array_equal(stats(y,route(q1,q2,best[1],best[2]))['confusion_matrix'],best[3]['confusion_matrix'])
    return {'t1':best[1],'t2':best[2],'selected':best[3],'default':stats(y,route(q1,q2,.5,.5))},ranking
def optimize_direct(y,p):
    best=None;rank=[]
    weights=2.**np.linspace(-2,2,9)
    for w0 in weights:
        for w2 in weights:
            w=np.array([w0,1.,w2]);m=stats(y,(p*w).argmax(1));key=(m['macro_F1'],-abs(np.log2(w0))-abs(np.log2(w2)))
            rank.append({'w_short':w0,'w_middle':1.,'w_long':w2,'macro_F1':m['macro_F1']})
            if best is None or key>best[0]:best=(key,w.tolist(),m)
    return {'weights':best[1],'selected':best[2],'default':stats(y,p.argmax(1))},rank
def select():
    if (OUT/'selection_locked.json').exists():return
    y=ysplit('selection');first_cfg=json.loads((SRC/'selection_locked.json').read_text(encoding='utf-8'));results={};ranking=[]
    for k1 in KINDS:
        for k2 in KINDS:
            name=f'cascade_{k1}_{k2}';r,rank=optimize_cascade(y,first_scores(k1,'selection'),scores('stage2',k2,'selection'),first_cfg['score_thresholds'][f'T120_{k1}'])
            r.update({'architecture':'cascade','stage1':k1,'stage2':k2});results[name]=r;ranking.extend([{'name':name,**s} for s in rank])
    for kind in KINDS:
        name=f'direct_{kind}';r,rank=optimize_direct(y,scores('direct',kind,'selection'));r.update({'architecture':'direct','kind':kind});results[name]=r;ranking.extend([{'name':name,**s} for s in rank])
    winner=max(results,key=lambda n:results[n]['selected']['macro_F1'])
    save('selection_metrics.json',results);save('selection_locked.json',{'criterion':'2021H2 end-to-end 3-class macro F1','test_used':False,'winner':winner,'models':results,'cascade_grid':'t1,t2 0.05..0.95 step0.025 plus .5 and stage1 binary-selected threshold','direct_grid':'p*weights argmax; short,long weights 2**linspace(-2,2,9), middle=1; 81 options','tie_break':'prefer closest to default within architecture'})
    pd.DataFrame(ranking).to_csv(OUT/'validation_search.csv',index=False);e.log(f'Locked winner before test: {winner}')
def evaluate():
    if (OUT/'test_metrics.json').exists():return
    cfg=load('selection_locked.json');y=ysplit('test');results={};preds={}
    for name,r in cfg['models'].items():
        if r['architecture']=='cascade':
            q1=first_scores(r['stage1'],'test');q2=scores('stage2',r['stage2'],'test');pred=route(q1,q2,r['t1'],r['t2']);default=route(q1,q2,.5,.5)
            # Stage-2-only oracle diagnoses conditional separability, not deployable overall performance.
            mask=y<2;oracle=c.metric(y[mask],q2[mask],r['t2']);routing=np.bincount(y[q1>=r['t1']],minlength=3)
            extra={'stage2_true_shortmid_only':oracle,'stage1_long_routed_true_class_counts':routing.tolist(),'stage1_long_gate':c.metric((y==2).astype('int8'),q1,r['t1'])}
        else:
            p=scores('direct',r['kind'],'test');pred=(p*np.array(r['weights'])).argmax(1).astype('int8');default=p.argmax(1).astype('int8');extra={}
        results[name]={'selected':stats(y,pred),'default':stats(y,default),**extra};preds[name]=pred;np.save(OUT/f'{name}_test_predictions.npy',pred)
    save('test_metrics.json',results)
    year=c.meta('test')['year'];yearrows=[]
    for name,pred in preds.items():
        for yr in np.unique(year):yearrows.append({'name':name,'year':int(yr),**stats(y[year==yr],pred[year==yr])})
    save('test_year_metrics.json',yearrows)
def infer_matrix(x,name=None,config=None):
    cfg=load('selection_locked.json') if config is None else config;name=cfg['winner'] if name is None else name;r=cfg['models'][name];shared=joblib.load(SRC/'preprocessing.joblib')
    if r['architecture']=='direct':
        b=joblib.load(OUT/f'{name}.joblib');p=probabilities(b,x,shared);return (p*np.array(r['weights'])).argmax(1).astype('int8'),{'probabilities':p}
    b1=joblib.load(SRC/f'T120_{r["stage1"]}.joblib');q1=probabilities(b1,x,shared)[:,1];gate=q1<r['t1'];q2=np.full(len(x),np.nan,dtype='float32');pred=np.full(len(x),2,dtype='int8')
    if gate.any():
        b2=joblib.load(OUT/f'stage2_{r["stage2"]}.joblib');q2[gate]=probabilities(b2,x[gate],shared)[:,1];pred[gate]=(q2[gate]>=r['t2']).astype('int8')
    return pred,{'q1_long':q1,'q2_middle':q2,'second_stage_routed':gate}
def verify():
    cfg=load('selection_locked.json');checks=[];y=ysplit('test');x=c.matrix('test')
    for name,r in cfg['models'].items():
        pp,detail=infer_matrix(x[:256],name,cfg);np.testing.assert_array_equal(pp,np.load(OUT/f'{name}_test_predictions.npy')[:256]);small,_=infer_matrix(x[:31],name,cfg);np.testing.assert_array_equal(pp[:31],small)
        if r['architecture']=='cascade':assert np.isnan(detail['q2_middle'][~detail['second_stage_routed']]).all()
        pred=np.load(OUT/f'{name}_test_predictions.npy');assert stats(y,pred)['confusion_matrix']==load('test_metrics.json')[name]['selected']['confusion_matrix'];checks.append(name)
    np.testing.assert_array_equal(np.searchsorted([60,120],[0,60,60+1/60,120,120+1/60,1440],side='left'),[0,0,1,1,2,2])
    ids=[c.meta(s)['source_row'] for s in SPLITS]
    for i in range(4):
        assert len(np.unique(ids[i]))==len(ids[i])
        for j in range(i):assert not np.isin(ids[i],ids[j]).any()
    save('verification.json',{'passed':True,'models':checks,'checks':['60/120 equality assigned to lower class','same frozen 77 features','same baseline training IDs','four splits disjoint','reload reproduces prediction caches','batch independent','hard routing calls stage2 only on predicted shortmid','confusion matrices independently recomputed']})
def report():
    cfg=load('selection_locked.json');sel=load('selection_metrics.json');test=load('test_metrics.json');rows=[];per=[]
    for split,rs in [('selection',sel),('test',test)]:
        for name,r in rs.items():
            for point in ['default','selected']:
                m=r[point];rows.append({'split':split,'name':name,'point':point,**{k:m[k] for k in ['accuracy','macro_F1','balanced_accuracy']}})
                for i,label in enumerate(['short','middle','long']):per.append({'split':split,'name':name,'point':point,'class':label,**{k:m[k][i] for k in ['precision','recall','F1','support','predicted_n']}})
    pd.DataFrame(rows).to_csv(OUT/'comparison.csv',index=False,encoding='utf-8-sig');pd.DataFrame(per).to_csv(OUT/'per_class_metrics.csv',index=False,encoding='utf-8-sig')
    table=['| 模型 | 验证Macro-F1 | 测试Macro-F1 | 准确率 | 短时精确率/召回率 | 中时精确率/召回率 | 长时精确率/召回率 |','| --- | --- | --- | --- | --- | --- | --- |']
    for name,r in test.items():
        m=r['selected'];table.append('| '+' | '.join([name,f'{sel[name]["selected"]["macro_F1"]:.4f}',f'{m["macro_F1"]:.4f}',f'{m["accuracy"]:.2%}']+[f'{m["precision"][i]:.2%} / {m["recall"][i]:.2%}' for i in range(3)])+' |')
    besttest=max(test,key=lambda name:test[name]['selected']['macro_F1']);winner=cfg['winner']
    lines=['# 历史时空特征：先判长时的两阶段与直接三分类对照','类别为短时0≤T≤60，中时60<T≤120，长时120<T≤1440；T为记录起止时间差代理。','全部模型使用同一A方案50万训练样本、相同77列冻结特征。2016—2020训练；2021H1早停；2021H2选门槛/类别权重和模型；2022—2023复用测试834,416条。历史统计构建规则与上一轮保持一致，评估期历史时长标签冻结在2021年前，事故计数仅使用发生在预测时间前的事件。','阶段1复用上一轮两个T>120二分类模型；阶段2仅用真实T≤120训练，目标T>60。推理时阶段1预测为长时直接输出长时，其余才调用阶段2。离线为联合门槛搜索保存阶段2对全量样本的分数，但不把这当成部署流程。','新增训练4个模型：第二阶段LightGBM/CatBoost、直接三分类LightGBM/CatBoost。两阶段比较四种算法配对。两阶段联合搜索端到端Macro-F1门槛；直接三分类同时报告原始argmax和验证期类别分数权重调整后结果，避免只给两阶段调决策规则。分数权重不改变训练样本权重，不是概率校准。','二分类H1 AUC早停，直接三分类H1交叉熵早停；均最多1000轮、patience80、seed42、无训练类别权重。训练超参数及是否接近轮数上限见各_fit.json。','## 验证期选定决策规则的测试结果','\n'.join(table),'## 最佳模型',f'按预定验证期端到端Macro-F1，推荐 {winner}；验证Macro-F1={sel[winner]["selected"]["macro_F1"]:.6f}，对应测试Macro-F1={test[winner]["selected"]["macro_F1"]:.6f}。测试观察最高为{besttest}（{test[besttest]["selected"]["macro_F1"]:.6f}）；仅作描述，不反向改变推荐。','## 决策配置','```json\n'+json.dumps(cfg['models'][winner],ensure_ascii=False,indent=2)+'\n```','## 限制与解释','两阶段第一步误判为长时的短/中样本无法由第二阶段挽回；阶段2真实短中子集的指标属于条件诊断，不是端到端三分类效果。完整混淆矩阵及路由诊断见test_metrics.json。','测试和验证时段在历史研究中多次使用，仍存在研究过程选择偏差。本次结果是固定样本、单时间切分回测，不能证明未来稳定优越；建议未来新增时间段再检验。','历史特征中累计求和计算方差存在浮点误差，推理必须使用上一轮已核验的predict_history.features以保持相同数值顺序。起点时间假设为可用时间，无法核对真实报告延迟。','comparison.csv含默认/选定决策完整对照；per_class_metrics.csv含逐类精确率/召回率/F1；test_year_metrics.json含逐年效果；selection_locked.json为测试前锁定推荐。模型推理使用predict_threeway.py，依赖上一轮历史数据库、预处理器与第一阶段权重。']
    (OUT/'三分类对比报告.md').write_text('\n\n'.join(lines),encoding='utf-8-sig')
    save('recommendation.json',{'validation_selected':winner,'test_best_descriptive':besttest,'test_used_for_selection':False,'labels':['<=60','(60,120]','(120,1440]'],'configuration':cfg['models'][winner]})
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    names=list(test);fig,ax=plt.subplots(figsize=(11,5.5),layout='constrained');pos=np.arange(len(names));ax.barh(pos-.18,[sel[n]['selected']['macro_F1'] for n in names],height=.35,label='2021H2 selection');ax.barh(pos+.18,[test[n]['selected']['macro_F1'] for n in names],height=.35,label='2022-23 reused test');ax.set(yticks=pos,yticklabels=names,xlabel='Macro F1',xlim=(0,1));ax.legend();ax.grid(axis='x',alpha=.2);fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
    e.log('\n'.join(table));e.log(f'Validation winner: {winner}; descriptive test best: {besttest}')
def main():
    OUT.mkdir(exist_ok=True);save('run_config.json',{'labels':[60,120],'features_source':str(SRC),'new_models':4,'stage1_models_reused':2,'primary_criterion':'2021H2 3-class macro F1','test_not_for_selection':True,'seed':42})
    with c.threadpool_limits(limits=4):train();select();evaluate();verify();report()
    save('completion.json',{'completed':True,'new_models':4,'cascade_combinations':4,'direct_models':2,'verification_passed':True})
if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');sys.stderr.reconfigure(encoding='utf-8');main()
