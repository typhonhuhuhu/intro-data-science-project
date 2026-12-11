"""Low-memory chronological 8-boundary x 2-model experiment.
Same audited 500k IDs; train-only frozen preprocessing. Categories are encoded
using the train vocabulary and declared categorical in both algorithms.
"""
from pathlib import Path
import os,sys
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='4'
PREV=Path(r'E:\模型yvce\Duration_AB_Strict_20261209')
OUT=Path(r'E:\模型yvce\Duration_Binary_Boundaries_20261210')
sys.path.insert(0,str(PREV))
import load_ab_model as loader
e=loader.experiment
np=e.np;pd=e.pd;joblib=e.joblib;lgb=e.lgb
import json,time,gc,hashlib,argparse
from catboost import CatBoostClassifier,Pool
from sklearn.metrics import roc_auc_score,average_precision_score,precision_recall_curve
from threadpoolctl import threadpool_limits
CUTS=[15,30,45,60,90,120,150,180]
KINDS=['LightGBM','CatBoost']
COUNTS={'train':500000,'early_stop':308853,'selection':357188,'test':834416}
THREADS=4

def save(name,obj):e.save(OUT/name,obj)
def load(name):return json.loads((OUT/name).read_text(encoding='utf-8'))
def names():return [(cut,kind,f'T{cut:03d}_{kind}') for cut in CUTS for kind in KINDS]
def meta(split):return np.load(OUT/f'{split}_metadata.npz')
def matrix(split):return np.load(OUT/f'{split}_features.npy',mmap_mode='r')

def encode_features(frame,shared):
    x=shared['preprocessor'].features(frame)
    if 'features' in shared:assert list(x)==shared['features']
    z=np.empty((len(x),len(x.columns)),dtype='float32')
    for j,c in enumerate(x):
        if c in shared['categories']:
            z[:,j]=pd.Categorical(x[c].where(x[c].isin(shared['categories'][c])),categories=shared['categories'][c]).codes
        else:z[:,j]=x[c].to_numpy(dtype='float32')
    return z,list(x)

def prepare():
    if (OUT/'data_ready.json').exists():return
    old=loader.load_model('A_LightGBM',PREV)
    shared={k:old[k] for k in ['preprocessor','categories','training_ids_sha256']};del old;gc.collect()
    distribution=[];ranges={}
    inputs=['start_time','start_lat','start_lng','state','county','city','zipcode','sunrise_sunset']+e.d.FACILITIES+e.WEATHER
    columns=list(dict.fromkeys(inputs+['source_row','duration_min','start_utc','end_utc']))
    for split,n in COUNTS.items():
        source=PREV/('train_A_500k.csv' if split=='train' else f'{split}.csv')
        target=np.lib.format.open_memmap(OUT/f'{split}_features.npy',mode='w+',dtype='float32',shape=(n,42))
        ids=[];durations=[];years=[];offset=0;maxend=None;minstart=None
        for frame in e.read(source,usecols=columns,chunksize=50000):
            z,features=encode_features(frame,shared)
            if 'features' not in shared:
                shared['features']=features;shared['categorical_indices']=[features.index(c) for c in e.d.CATEGORICAL]
            assert z.shape[1]==42
            target[offset:offset+len(frame)]=z;offset+=len(frame)
            ids.append(frame.source_row.to_numpy(dtype='int64'));durations.append(frame.duration_min.to_numpy(dtype='float64'))
            years.append(pd.to_datetime(frame.start_utc,utc=True).dt.year.to_numpy(dtype='int16'))
            maxend=frame.end_utc.max() if maxend is None else max(maxend,frame.end_utc.max())
            minstart=frame.start_utc.min() if minstart is None else min(minstart,frame.start_utc.min())
        assert offset==n;target.flush();del target;gc.collect()
        ids=np.concatenate(ids);duration=np.concatenate(durations);year=np.concatenate(years)
        assert len(np.unique(ids))==n and np.isfinite(duration).all() and ((duration>=0)&(duration<=1440)).all()
        np.savez_compressed(OUT/f'{split}_metadata.npz',source_row=ids,duration_min=duration,year=year)
        ranges[split]={'start_utc_min':minstart,'end_utc_max':maxend}
        if split=='train':assert hashlib.sha256(np.sort(ids).tobytes()).hexdigest()==shared['training_ids_sha256']
        for cut in CUTS:
            pos=int((duration>cut).sum());distribution.append({'split':split,'boundary_min':cut,'n':n,'short_n':n-pos,'long_n':pos,'long_share':pos/n})
        e.log(f'Prepared mapped features: {split}, {n:,} rows')
    ordered=list(COUNTS)
    for a,b in zip(ordered,ordered[1:]):assert ranges[a]['end_utc_max']<ranges[b]['start_utc_min']
    assert ranges['train']['end_utc_max']<'2021-01-01'
    joblib.dump(shared,OUT/'preprocessing.joblib',compress=3)
    pd.DataFrame(distribution).to_csv(OUT/'class_distribution.csv',index=False,encoding='utf-8-sig')
    save('data_ready.json',{'counts':COUNTS,'ranges':ranges,'same_A_training_ids':True,'features':shared['features'],
        'categorical_encoding':'frozen train-only vocabulary; ordinal IDs declared categorical; unknown=-1',
        'note':'same prior 500k records, relabeled for each boundary, no per-boundary resampling'})

def cat_pool(m,shared,y=None):
    frame=pd.DataFrame(m,columns=shared['features'],copy=False)
    for j in shared['categorical_indices']:
        c=shared['features'][j];frame[c]=frame[c].astype('int32')
    pool=Pool(frame,label=y,cat_features=shared['categorical_indices'],thread_count=THREADS)
    del frame;gc.collect();return pool

def train():
    shared=joblib.load(OUT/'preprocessing.joblib');x=matrix('train');xv=matrix('early_stop')
    dur=meta('train')['duration_min'];durv=meta('early_stop')['duration_min']
    for cut,kind,name in names():
        if (OUT/f'{name}_fit.json').exists():continue
        y=(dur>cut).astype('int8');yv=(durv>cut).astype('int8')
        assert len(np.unique(y))==len(np.unique(yv))==2
        started=time.perf_counter();e.log(f'Training {name}; train short/long={np.bincount(y).tolist()}')
        if kind=='LightGBM':
            model=lgb.LGBMClassifier(objective='binary',metric='auc',n_estimators=1000,learning_rate=.05,
                num_leaves=31,min_child_samples=100,max_bin=127,colsample_bytree=.9,subsample=.8,subsample_freq=1,
                reg_lambda=10.,random_state=42,n_jobs=THREADS,verbosity=-1,force_col_wise=True,deterministic=True)
            model.fit(x,y,categorical_feature=shared['categorical_indices'],eval_X=xv,eval_y=yv,
                callbacks=[lgb.early_stopping(80,first_metric_only=True),lgb.log_evaluation(100)])
            best=int(model.best_iteration_)
        else:
            tx=cat_pool(x,shared,y);vx=cat_pool(xv,shared,yv)
            model=CatBoostClassifier(loss_function='Logloss',eval_metric='AUC',iterations=1000,depth=6,
                learning_rate=.05,l2_leaf_reg=5,max_ctr_complexity=1,used_ram_limit='1024mb',
                random_seed=42,thread_count=THREADS,allow_writing_files=False,verbose=100)
            model.fit(tx,eval_set=vx,early_stopping_rounds=80,use_best_model=True)
            best=model.get_best_iteration()+1;del tx,vx;gc.collect()
        joblib.dump({'name':name,'kind':kind,'boundary_min':cut,'model':model,'features':shared['features']},OUT/f'{name}.joblib',compress=3)
        save(f'{name}_fit.json',{'name':name,'boundary_min':cut,'kind':kind,'train_counts':np.bincount(y).tolist(),
            'best_iteration':best,'seconds':time.perf_counter()-started,'parameters':model.get_params(),
            'iteration_limit_reached':best>=1000})
        del model;gc.collect();e.log(f'Saved {name}; best={best}, seconds={time.perf_counter()-started:.1f}')

def score_matrix(bundle,m,shared):
    if bundle['kind']=='LightGBM':p=bundle['model'].predict_proba(m,num_threads=THREADS)[:,1]
    else:
        pool=cat_pool(m,shared);p=bundle['model'].predict_proba(pool,thread_count=THREADS)[:,1];del pool
    p=np.asarray(p,dtype='float32');assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all();return p

def predict(bundle,frame,shared=None):
    if shared is None:shared=joblib.load(OUT/'preprocessing.joblib')
    z,_=encode_features(frame,shared);return score_matrix(bundle,z,shared)

def scores(name,split):
    path=OUT/f'{name}_{split}_scores.npy'
    ready=OUT/f'{name}_{split}_scores_ready.json'
    if path.exists() and ready.exists():return np.load(path,mmap_mode='r')
    bundle=joblib.load(OUT/f'{name}.joblib');shared=joblib.load(OUT/'preprocessing.joblib');m=matrix(split)
    result=np.lib.format.open_memmap(path,mode='w+',shape=(len(m),),dtype='float32')
    for lo in range(0,len(m),100000):
        hi=min(lo+100000,len(m));result[lo:hi]=score_matrix(bundle,m[lo:hi],shared)
        e.log(f'{name} {split}: {hi:,}/{len(m):,} scored')
    result.flush();del result,bundle,shared;gc.collect()
    save(ready.name,{'completed':True,'rows':len(m)})
    return np.load(path,mmap_mode='r')

def metric(y,p,t):
    pred=p>=t;cm=np.bincount(y.astype(int)*2+pred,minlength=4).reshape(2,2)
    support=cm.sum(axis=1);n_pred=cm.sum(axis=0)
    pr=np.divide(cm.diagonal(),n_pred,out=np.zeros(2),where=n_pred>0)
    re=np.divide(cm.diagonal(),support,out=np.zeros(2),where=support>0)
    f=np.divide(2*pr*re,pr+re,out=np.zeros(2),where=pr+re>0)
    return {'threshold':float(t),'n':int(cm.sum()),'accuracy':float(cm.trace()/cm.sum()),'macro_F1':float(f.mean()),
        'balanced_accuracy':float(re.mean()),'precision':pr.tolist(),'recall':re.tolist(),'F1':f.tolist(),
        'support':support.tolist(),'predicted_n':n_pred.tolist(),'confusion_matrix':cm.tolist()}

def choose_threshold(y,p):
    order=np.argsort(p,kind='stable');sp=np.asarray(p)[order];sy=y[order]
    starts=np.r_[0,np.flatnonzero(sp[1:]!=sp[:-1])+1,len(sp)]
    prefix=np.r_[0,np.cumsum(sy,dtype='int64')];positive=int(y.sum());negative=len(y)-positive
    tp=positive-prefix[starts];fp=len(y)-starts-tp;fn=positive-tp;tn=negative-fp
    f1=np.divide(2*tp,2*tp+fp+fn,out=np.zeros(len(tp)),where=(2*tp+fp+fn)>0)
    f0=np.divide(2*tn,2*tn+fp+fn,out=np.zeros(len(tp)),where=(2*tn+fp+fn)>0)
    macro=(f1+f0)/2
    ts=np.r_[sp[starts[:-1]],np.nextafter(np.float32(1),np.float32(np.inf))]
    best=np.flatnonzero(macro>=macro.max()-1e-12)
    idx=best[np.argmin(abs(ts[best]-.5))]
    result=metric(y,p,float(ts[idx]));assert abs(result['macro_F1']-macro[idx])<1e-10
    return result

def selection():
    if (OUT/'selection_locked.json').exists():return
    duration=meta('selection')['duration_min'];results={};chosen={}
    for cut,kind,name in names():
        y=(duration>cut).astype('int8');p=scores(name,'selection')
        picked=choose_threshold(y,p)
        results[name]={'boundary_min':cut,'kind':kind,'long_share':float(y.mean()),'ROC_AUC':float(roc_auc_score(y,p)),
            'AP_long':float(average_precision_score(y,p)),'AP_short':float(average_precision_score(1-y,1-p)),
            'default':metric(y,p,.5),'selected':picked}
        chosen[name]=picked['threshold']
    winners={str(cut):max([f'T{cut:03d}_{k}' for k in KINDS],key=lambda name:results[name]['selected']['macro_F1']) for cut in CUTS}
    save('selection_metrics.json',results)
    save('selection_locked.json',{'score_thresholds':chosen,'within_boundary_winners':winners,
        'criterion':'2021H2 binary macro F1','test_used':False,
        'warning':'boundaries define different tasks; no across-boundary winner declared; scores uncalibrated'})
    e.log('All 16 thresholds and within-boundary choices locked before test')

def evaluate():
    if (OUT/'test_metrics.json').exists():return
    cfg=load('selection_locked.json');duration=meta('test')['duration_min'];years=meta('test')['year'];result={};groups=[]
    for cut,kind,name in names():
        y=(duration>cut).astype('int8');p=scores(name,'test');t=cfg['score_thresholds'][name]
        result[name]={'boundary_min':cut,'kind':kind,'long_share':float(y.mean()),'ROC_AUC':float(roc_auc_score(y,p)),
            'AP_long':float(average_precision_score(y,p)),'AP_short':float(average_precision_score(1-y,1-p)),
            'default':metric(y,p,.5),'selected':metric(y,p,t)}
        for year in np.unique(years):
            mask=years==year;s=metric(y[mask],p[mask],t)
            groups.append({'name':name,'boundary_min':cut,'kind':kind,'year':int(year),
                'n':s['n'],'macro_F1':s['macro_F1'],'short_precision':s['precision'][0],'short_recall':s['recall'][0],
                'long_precision':s['precision'][1],'long_recall':s['recall'][1]})
    save('test_metrics.json',result);pd.DataFrame(groups).to_csv(OUT/'test_year_metrics.csv',index=False)

def report():
    rows=[];sel=load('selection_metrics.json');test=load('test_metrics.json');cfg=load('selection_locked.json')
    for split,data in [('selection',sel),('test',test)]:
        for name,r in data.items():
            for point in ['default','selected']:
                m=r[point]
                rows.append({'split':split,'name':name,'boundary_min':r['boundary_min'],'kind':r['kind'],'point':point,
                    'long_share':r['long_share'],'ROC_AUC':r['ROC_AUC'],'AP_long':r['AP_long'],'AP_short':r['AP_short'],
                    **{k:m[k] for k in ['threshold','n','accuracy','macro_F1','balanced_accuracy']},
                    **{f'{label}_{k}':m[label][i] for i,k in enumerate(['short','long']) for label in ['precision','recall','F1','support','predicted_n']}})
    pd.DataFrame(rows).to_csv(OUT/'all_metrics.csv',index=False,encoding='utf-8-sig')
    selected=pd.DataFrame([r for r in rows if r['split']=='test' and r['point']=='selected'])
    selected.to_csv(OUT/'test_selected_metrics.csv',index=False,encoding='utf-8-sig')
    pct=lambda x:f'{x*100:.2f}%'
    def table(cols,body):return '\n'.join(['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']+['| '+' | '.join(map(str,r))+' |' for r in body])
    lines=['# 八种时长二分边界：CatBoost与LightGBM',
        '边界为15、30、45、60、90、120、150、180分钟。每个任务中0≤T≤边界为短时，边界<T≤1440为长时；边界等值归短时。',
        '统一使用既有A方案相同500,000条训练记录，分别重新编码标签；没有按每种新边界重新抽样。训练2016—2020；2021H1早停；2021H2选分数门槛和边界内模型；2022—2023完整测试834,416条。',
        '样本来自原始CSV清洗后的既有严格隔离数据，天气观测限事故前30分钟、七项天气缺失不超过一项。时长是记录起止时间差代理，不等同于实际救援耗时；结果仅适用于该筛选范围。',
        '42个特征与天气填补器沿用这同一批训练样本的冻结拟合。类别词表仅来自训练期；映射成整数ID后在两种模型中明确声明为类别，未知类别为-1。内存较紧，采用磁盘映射缓存及顺序训练。',
        '两个算法都不加类别权重，最多1000轮、H1 AUC早停80轮、seed=42、4线程。LightGBM叶31、学习率0.05；CatBoost深度6、学习率0.05，单类别CTR以控制内存。具体参数与早停轮数见各_fit.json。',
        '## 测试结果：使用验证期选定的分数门槛',
        table(['分钟边界','模型','分数门槛','ROC AUC','宏F1','短时精确率/召回率','长时精确率/召回率'],[[r['boundary_min'],r['kind'],f'{r["threshold"]:.6f}',f'{r["ROC_AUC"]:.4f}',f'{r["macro_F1"]:.4f}',pct(r['precision_short'])+' / '+pct(r['recall_short']),pct(r['precision_long'])+' / '+pct(r['recall_long'])] for r in selected.to_dict('records')]),
        '## 默认0.5与验证选定门槛的测试宏F1对照',
        table(['分钟边界','LightGBM默认','LightGBM验证选定','CatBoost默认','CatBoost验证选定'],[[cut]+[f'{test[f"T{cut:03d}_{kind}"][point]["macro_F1"]:.4f}' for kind in KINDS for point in ['default','selected']] for cut in CUTS]),
        '验证集上选门槛并不保证测试期提升。15、45、60分钟等场景的测试宏F1下降，反映跨期不稳定；这些下降也如实报告，未依据测试成绩反向修改门槛。默认0.5的完整逐类结果同样保存在all_metrics.csv。',
        '## 验证集选择',
        '每个模型的分数门槛在2021H2全部可区分预测分数上最大化二分类宏F1，含全部预测短时选项；并列时优先接近0.5。每个分钟边界内再比较两个模型的验证宏F1。全部选择在测试预测前锁定。分数未校准，不能直接视为真实发生概率。',
        table(['分钟边界','验证期选中模型','验证宏F1','对应测试宏F1'],[[cut,cfg['within_boundary_winners'][str(cut)],f'{sel[cfg["within_boundary_winners"][str(cut)]]["selected"]["macro_F1"]:.4f}',f'{test[cfg["within_boundary_winners"][str(cut)]]["selected"]["macro_F1"]:.4f}'] for cut in CUTS]),
        '## 如何解读',
        '改变分钟边界会改变目标、类别占比和任务难度。不能仅以准确率、宏F1或AP最高来宣布某个分钟边界最好。需结合业务决策含义和各类精确率/召回率。类别极不平衡时，全部预测多数类也可能得到很高准确率。',
        'ROC AUC=0.5为随机排序参考；AP需结合每个任务对应的正类占比。较高召回可能来自大量预测该类，必须同时看精确率与预测数量。完整默认0.5和选定门槛指标见all_metrics.csv；各类数量见class_distribution.csv。',
        '## 产物',
        '每个Txxx_算法.joblib为模型权重；所有模型共同使用preprocessing.joblib。导入train_boundary_sweep后调用predict(bundle, normalized_unfilled_frame)获取对应长时分数，分数门槛见selection_locked.json。',
        '各split_features.npy为磁盘映射特征；各split_metadata.npz含source_row、原始精度duration_min、年份，与所有分数文件逐行对应。每模型_selection_scores.npy和_test_scores.npy保存长时分数。',
        'comparison.png为AUC及宏F1对照；per_class_heatmap.png为16模型的逐类指标；precision_recall.png为8任务的PR曲线；test_year_metrics.csv报告跨年稳定性。',
        '## 限制',
        '测试时段历史上被反复查看，并非全新留出。只有一个训练样本及一组时间窗口，未做多种子或滚动训练。比较8个边界属于探索研究；按测试最高分选边界会造成选择偏差。本轮配置并非算法能力上限，达到1000轮的模型也不能视为已完全收敛。']
    (OUT/'八边界二分类报告.md').write_text('\n\n'.join(lines),encoding='utf-8-sig')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for kind in KINDS:
        rr=selected.loc[selected.kind==kind].sort_values('boundary_min')
        axes[0].plot(rr.boundary_min,rr.ROC_AUC,'o-',label=kind);axes[1].plot(rr.boundary_min,rr.macro_F1,'o-',label=kind)
    axes[0].axhline(.5,color='gray',linestyle='--')
    for ax,title in zip(axes,['Test ROC AUC','Test macro F1 | validation-selected score threshold']):
        ax.set(xlabel='Duration boundary (minutes)',title=title,xticks=CUTS,ylim=(0,1));ax.legend();ax.grid(alpha=.2)
    fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
    cols=['precision_short','recall_short','F1_short','precision_long','recall_long','F1_long']
    vals=selected[cols].to_numpy()*100
    fig,ax=plt.subplots(figsize=(11,9),layout='constrained');im=ax.imshow(vals,vmin=0,vmax=100,cmap='Blues',aspect='auto')
    for i in range(len(vals)):
        for j in range(6):ax.text(j,i,f'{vals[i,j]:.1f}',ha='center',va='center',fontsize=8,color='white' if vals[i,j]>55 else 'black')
    ax.set(xticks=range(6),xticklabels=['Short precision','Short recall','Short F1','Long precision','Long recall','Long F1'],yticks=range(len(selected)),yticklabels=selected.name,title='Test per-class metrics (%) | validation-selected thresholds')
    fig.colorbar(im,ax=ax,shrink=.8);fig.savefig(OUT/'per_class_heatmap.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(16,8),layout='constrained');duration=meta('test')['duration_min']
    for ax,cut in zip(axes.flat,CUTS):
        y=(duration>cut).astype('int8')
        for kind in KINDS:
            p=scores(f'T{cut:03d}_{kind}','test');pr,re,_=precision_recall_curve(y,p)
            ix=np.unique(np.linspace(0,len(pr)-1,min(1000,len(pr))).astype(int));ax.plot(re[ix],pr[ix],label=kind)
        ax.axhline(y.mean(),color='gray',linestyle='--');ax.set(title=f'T > {cut} min',xlabel='Long recall',ylabel='Long precision',xlim=(0,1),ylim=(0,1));ax.legend(fontsize=7)
    fig.savefig(OUT/'precision_recall.png',dpi=150);plt.close(fig)
    e.log(selected[['boundary_min','kind','ROC_AUC','macro_F1','precision_short','recall_short','precision_long','recall_long']].round(6).to_string(index=False))

def verify():
    shared=joblib.load(OUT/'preprocessing.joblib');cfg=load('selection_locked.json');trainids=meta('train')['source_row']
    checks=[]
    for cut,kind,name in names():
        bundle=joblib.load(OUT/f'{name}.joblib')
        np.testing.assert_array_equal(np.array([0,cut,cut+1/60,1440])>cut,[False,False,True,True])
        for split in ['selection','test']:
            mm=meta(split);y=(mm['duration_min']>cut).astype('int8');p=scores(name,split)
            saved=load(f'{split}_metrics.json')[name]
            for point,t in [('default',.5),('selected',cfg['score_thresholds'][name])]:
                assert metric(y,p,t)['confusion_matrix']==saved[point]['confusion_matrix']
            frame=e.read(PREV/f'{split}.csv',nrows=256)
            np.testing.assert_array_equal(frame.source_row,mm['source_row'][:len(frame)])
            np.testing.assert_array_equal((frame.duration_min>cut).astype('int8'),y[:len(frame)])
            q=predict(bundle,frame,shared)
            np.testing.assert_allclose(q,p[:len(frame)],rtol=1e-5,atol=2e-6)
            np.testing.assert_allclose(q[:47],predict(bundle,frame.iloc[:47],shared),rtol=1e-5,atol=2e-6)
            changed=frame.copy();changed['duration_min']=999;changed['duration_class']=0;changed['end_time']='2099-01-01';changed['source_row']=-1
            np.testing.assert_allclose(q,predict(bundle,changed,shared),rtol=1e-5,atol=2e-6)
            assert not np.isin(mm['source_row'],trainids).any()
        checks.append(name);del bundle;gc.collect()
    save('verification.json',{'passed':True,'models_checked':checks,'count':16,'same_training_records':True,
        'checks':['chronological metadata ranges','train-only preprocessing and vocabulary','duration boundary equality goes short','saved-model reload matches complete prediction caches','all confusion matrices recomputed','no train/eval overlap','batch independence','target and end time ignored']})
    e.log('All 16 models verified')

def main():
    OUT.mkdir(exist_ok=True)
    if not (OUT/'run_config.json').exists():save('run_config.json',{'boundaries_minutes':CUTS,'models':KINDS,'training_rows_each':500000,
        'windows':['2016-2020 train','2021H1 early stop','2021H2 score-threshold and within-boundary model selection','2022-2023 reused test'],
        'threads':THREADS,'weights':'none','seed':42,'memory_strategy':'chunked train-only transform, float32 mapped features, sequential fits',
        'categorical_strategy':'train vocabulary IDs declared categorical; CatBoost max_ctr_complexity=1',
        'source_experiment':str(PREV)})
    with threadpool_limits(limits=THREADS):prepare();train();selection();evaluate();report();verify()
    save('completion.json',{'completed':True,'verification_passed':True,'model_count':16})

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');sys.stderr.reconfigure(encoding='utf-8');main()
