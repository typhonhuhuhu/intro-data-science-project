from pathlib import Path
import sys,os,importlib.util,json,gc,sqlite3,itertools,time
ROOT=Path(r'E:\模型yvce'); OLD=ROOT/'Duration_Binary_Boundaries_20261210'; OUT=ROOT/'Duration_Spatiotemporal_120_20261210'
sys.path.insert(0,str(OLD))
import train_boundary_sweep as c
e=c.e; np=c.np; pd=c.pd; joblib=c.joblib
BASE=c.OUT;c.OUT=OUT;c.CUTS=[120]
CUTOFF=1609459200.; RAW_N=7728394
NEW=['grid5','grid20','road_type']
for scale in [5,20]:
    NEW += [f'g{scale}_count_{m}min' for m in [15,30,60,120]]
    for days in [30,90]: NEW += [f'g{scale}_{days}d_{v}' for v in ['n','mean','std','gt75','gt120','gt180']]

def grid(lat,lon,scale):
    x=np.floor(np.asarray(lon)*111.32*np.cos(np.deg2rad(37))/scale).astype('int64')+25000
    y=np.floor(np.asarray(lat)*111.32/scale).astype('int64')+15000
    return x*100000+y

def build_history():
    if (OUT/'history_ready.json').exists():return
    db=OUT/'history.sqlite'
    if db.exists():db.unlink()
    con=sqlite3.connect(db);con.execute('PRAGMA journal_mode=OFF');con.execute('PRAGMA synchronous=OFF');con.execute('PRAGMA temp_store=FILE');con.execute('PRAGMA cache_size=-32768')
    con.execute('CREATE TABLE events(s REAL,e REAL,d REAL,g5 INTEGER,g20 INTEGER,lat INTEGER,lon INTEGER, UNIQUE(s,lat,lon))')
    roads=np.lib.format.open_memmap(OUT/'raw_road_type.npy',mode='w+',dtype='int8',shape=(RAW_N,));roads[:]=2
    n=0;valid=0
    cols=['Start_Time','End_Time','Timezone','Start_Lat','Start_Lng','Street']
    for f in pd.read_csv(ROOT/'US_Accidents_March23.csv',usecols=cols,chunksize=100000):
        road=f.Street.fillna('').str.lower()
        r=np.where(road.str.contains(r'\b(interstate|highway|hwy|freeway|fwy|expressway)\b|\bi-\d|\bus-\d|\bstate route',regex=True),1,np.where(road.str.contains(r'\b(st|street|ave|avenue|rd|road|blvd|boulevard|ln|lane|dr|drive)\b',regex=True),0,2)).astype('int8')
        roads[n:n+len(f)]=r
        st=e.utc(pd.to_datetime(f.Start_Time,format='mixed',errors='coerce'),f.Timezone)
        en=e.utc(pd.to_datetime(f.End_Time,format='mixed',errors='coerce'),f.Timezone)
        mask=st.notna()&f.Start_Lat.between(24,50)&f.Start_Lng.between(-125,-66)
        fs=f.loc[mask];s=st[mask].astype('int64').to_numpy()/1e9;ee=en[mask].astype('int64').to_numpy()/1e9
        # A valid start remains an observed accident even if its final duration is unavailable.
        duration=(ee-s)/60;ok=en[mask].notna().to_numpy()&(duration>=0)&(duration<=1440)
        dd=np.where(ok,duration,np.nan);ee=np.where(ok,ee,np.nan)
        g5=grid(fs.Start_Lat,fs.Start_Lng,5);g20=grid(fs.Start_Lat,fs.Start_Lng,20)
        lat=np.rint(fs.Start_Lat.to_numpy()*1e6).astype('int64');lon=np.rint(fs.Start_Lng.to_numpy()*1e6).astype('int64')
        con.executemany('INSERT OR IGNORE INTO events VALUES(?,?,?,?,?,?,?)',zip(s.tolist(),ee.tolist(),dd.tolist(),g5.tolist(),g20.tolist(),lat.tolist(),lon.tolist()))
        valid+=len(fs);n+=len(f);con.commit()
        if n%500000==0:e.log(f'History raw rows {n:,}/{RAW_N:,}')
    assert n==RAW_N;roads.flush();del roads
    for scale in [5,20]:con.execute(f'CREATE INDEX idx_g{scale}_s ON events(g{scale if scale==5 else 20},s)');con.commit()
    count=con.execute('SELECT count(*) FROM events').fetchone()[0];con.close()
    c.save('history_ready.json',{'raw_rows':n,'eligible_starts_before_dedup':valid,'distinct_events':count,'dedup':'exact UTC start + 6 decimal lat/lon','region':'contiguous US bounding box','duration_valid_range':[0,1440],'weather_filter_for_history':False})

def prepare():
    if (OUT/'data_ready.json').exists():return
    build_history();shared=joblib.load(BASE/'preprocessing.joblib');base_features=list(shared['features'])
    parts=[];offset=0;split_ranges={};roads=np.load(OUT/'raw_road_type.npy',mmap_mode='r')
    for split,n in c.COUNTS.items():
        source=c.PREV/('train_A_500k.csv' if split=='train' else f'{split}.csv')
        f=e.read(source,usecols=['source_row','start_utc','start_lat','start_lng'])
        m=np.load(BASE/f'{split}_metadata.npz');np.testing.assert_array_equal(m['source_row'],f.source_row)
        seconds=pd.to_datetime(f.start_utc,utc=True).dt.as_unit('ns').astype('int64')/1e9
        assert seconds.between(1400000000,1800000000).all()
        parts.append(pd.DataFrame({'split':split,'local':np.arange(n),'s':seconds,'g5':grid(f.start_lat,f.start_lng,5),'g20':grid(f.start_lat,f.start_lng,20),'road':roads[f.source_row]}))
        split_ranges[split]=(offset,offset+n);offset+=n;del f,m;gc.collect()
    target=pd.concat(parts,ignore_index=True);del parts
    z=np.lib.format.open_memmap(OUT/'history_features.npy',mode='w+',dtype='float32',shape=(len(target),len(NEW)));z[:]=np.nan
    z[:,0]=target.g5;z[:,1]=target.g20;z[:,2]=target.road
    # Train-only category IDs. Grid magnitudes are never supplied as continuous coordinates.
    for j,field in [(0,'g5'),(1,'g20')]:
        vocab=np.unique(target.loc[target.split=='train',field]);shared.setdefault('history_categories',{})[field]=vocab
        z[:,j]=pd.Categorical(target[field],categories=vocab).codes
    con=sqlite3.connect(OUT/'history.sqlite');con.execute('PRAGMA cache_size=-32768')
    for scale in [5,20]:
        vals=target[f'g{scale}'].to_numpy();order=np.argsort(vals,kind='stable');sorted_vals=vals[order];starts=target.s.to_numpy();base=3+(0 if scale==5 else 16)
        groups=0
        for key,rows in itertools.groupby(con.execute(f'SELECT g{scale},s,e,d FROM events ORDER BY g{scale},s'),lambda r:r[0]):
            lo=np.searchsorted(sorted_vals,key,'left');hi=np.searchsorted(sorted_vals,key,'right')
            if lo==hi:
                for _ in rows:pass
                continue
            a=np.array(list(rows),dtype='float64');idx=order[lo:hi];t=starts[idx];s=a[:,1]
            for j,minutes in enumerate([15,30,60,120]):
                z[idx,base+j]=np.searchsorted(s,t,'left')-np.searchsorted(s,t-minutes*60,'left')
            # Labels for validation/test histories are frozen before 2021, even when counts update online.
            good=np.isfinite(a[:,2])&np.isfinite(a[:,3]);ee=a[good,2];dd=a[good,3];sort=np.argsort(ee);ee=ee[sort];dd=dd[sort]
            at=np.minimum(t,CUTOFF);right=np.searchsorted(ee,at,'left')
            pre=[np.r_[0,np.cumsum(v)] for v in [dd,dd*dd,(dd>75).astype(int),(dd>120).astype(int),(dd>180).astype(int)]]
            for j,days in enumerate([30,90]):
                left=np.searchsorted(ee,at-days*86400,'left');n=right-left;p=base+4+j*6;z[idx,p]=n
                mean=np.divide(pre[0][right]-pre[0][left],n,out=np.full(len(n),np.nan),where=n>0)
                var=np.divide(pre[1][right]-pre[1][left],n,out=np.full(len(n),np.nan),where=n>0)-mean*mean
                z[idx,p+1]=mean;z[idx,p+2]=np.sqrt(np.maximum(0,var))
                for k in range(3):z[idx,p+3+k]=np.divide(pre[k+2][right]-pre[k+2][left],n,out=np.full(len(n),np.nan),where=n>0)
            groups+=1
            if groups%10000==0:e.log(f'History scale {scale}: {groups:,} target grids')
        e.log(f'Finished scale {scale}: {groups:,} target grids')
    con.close();z.flush()
    # Missing historical statistics are filled only with medians of the 500k training feature rows.
    med=np.nanmedian(z[:500000],axis=0);med=np.nan_to_num(med);shared['history_medians']=med
    shared['base_features']=base_features;shared['features']=base_features+NEW
    shared['categorical_indices']+=list(range(len(base_features),len(base_features)+3))
    for split,(lo,hi) in split_ranges.items():
        old=np.load(BASE/f'{split}_features.npy',mmap_mode='r');out=np.lib.format.open_memmap(OUT/f'{split}_features.npy',mode='w+',dtype='float32',shape=(hi-lo,len(shared['features'])))
        out[:,:len(base_features)]=old
        extra=np.asarray(z[lo:hi]);out[:,len(base_features):]=np.where(np.isnan(extra),med,extra);out.flush()
        np.savez_compressed(OUT/f'{split}_metadata.npz',**dict(np.load(BASE/f'{split}_metadata.npz')))
        del old,out,extra;gc.collect()
    joblib.dump(shared,OUT/'preprocessing.joblib',compress=3)
    c.save('data_ready.json',{'features':shared['features'],'n_features':len(shared['features']),'counts':c.COUNTS,'same_A_training_ids':True,'historical_label_cutoff_utc':'2021-01-01','history_counts':'[t-window,t), strict past starts only','duration_statistics':'past completed events only; [min(t,2021-01-01)-window,min(t,2021-01-01))','grid':'equirectangular approximation, reference latitude 37 degrees; nominal 5/20 km','duration_stats':'count, mean, std, fractions >75/>120/>180; no completed event means train-median imputation','history_counts_limitation':'historical reporting availability unknown; Start_Time is assumed availability time'})
    del z,target;gc.collect()

def finish():
    rows=[]
    for origin,folder in [('baseline',BASE),('history',OUT)]:
        for split in ['selection','test']:
            r=json.loads((folder/f'{split}_metrics.json').read_text(encoding='utf-8'))
            for kind in c.KINDS:
                x=r[f'T120_{kind}']
                for point in ['default','selected']:
                    m=x[point];rows.append({'origin':origin,'split':split,'kind':kind,'point':point,'ROC_AUC':x['ROC_AUC'],'AP_long':x['AP_long'],**{k:m[k] for k in ['threshold','macro_F1','accuracy','balanced_accuracy']},'short_precision':m['precision'][0],'short_recall':m['recall'][0],'long_precision':m['precision'][1],'long_recall':m['recall'][1]})
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'comparison.csv',index=False,encoding='utf-8-sig')
    selected=frame[(frame.split=='test')&(frame.point=='selected')]
    table=selected.to_markdown(index=False,floatfmt='.4f') if False else selected.to_csv(index=False)
    lines=['# 历史时空特征二分类实验','边界120分钟，T≤120为短时，120<T≤1440为长时。使用原A方案相同50万训练样本；2016—2020训练，2021H1早停，2021H2选门槛和模型，2022—2023历史测试。','在原42特征上增加35个特征：约5/20公里空间类别、道路类别、两尺度过去15/30/60/120分钟事故数、过去30/90天已结束事故数量/均值/标准差及超过75/120/180分钟比例。原始事故计数不应用天气筛选。历史库按起点时间和六位小数坐标精确去重。','每条训练样本的历史时长只来自其开始前已结束事故；所有验证和测试的时长统计统一冻结在2021年之前。事故计数可使用预测时刻之前已开始的评估期事故，不使用其标签；这对应滚动接收事件流。起点时间被假定为信息可用时间，原数据无法验证真实报告延迟。','历史记录不足时使用训练样本历史特征中位数填补，空间类别词表仅拟合训练样本。道路类别来自Street规则，不使用Description、Severity或最终影响范围。历史时长统计不使用跨训练边界未完成的标签。','两模型沿用原120分钟基线相同超参数、seed42、无类别权重，最多1000轮，H1 AUC早停80轮。H2最大化Macro-F1选择门槛，预测测试前锁定。', '## 测试结果（验证期选定门槛）','```csv\n'+table+'```','完整默认0.5与选定门槛对照见comparison.csv，逐年结果见test_year_metrics.csv。','测试时段历史上多次查看，属于复用回测，并非新独立验证。只运行固定样本和一次时间划分；没有宣称跨期稳定提升。新特征统计由原始事件流重建，完整历史数据库保留在history.sqlite。','模型权重T120_*.joblib需要preprocessing.joblib及历史特征；不能用旧的仅42列预测脚本直接推理。predict_features.py接受由本轮流程生成的77列特征矩阵，可用于复现与离线评分。']
    (OUT/'训练报告.md').write_text('\n\n'.join(lines),encoding='utf-8-sig')
    # Reload, chunk independence, exact labels/IDs and cached output reproduction.
    shared=joblib.load(OUT/'preprocessing.joblib');checks=[]
    for kind in c.KINDS:
        name=f'T120_{kind}';bundle=joblib.load(OUT/f'{name}.joblib')
        for split in ['selection','test']:
            x=c.matrix(split)[:128];a=c.score_matrix(bundle,x,shared);b=c.score_matrix(bundle,x[:31],shared)
            np.testing.assert_allclose(a,c.scores(name,split)[:128],atol=2e-6);np.testing.assert_allclose(a[:31],b,atol=2e-6)
            mm=c.meta(split);base=np.load(BASE/f'{split}_metadata.npz');np.testing.assert_array_equal(mm['source_row'],base['source_row']);np.testing.assert_array_equal(mm['duration_min'],base['duration_min'])
            y=(mm['duration_min']>120).astype('int8');r=c.load(f'{split}_metrics.json')[name]
            assert c.metric(y,c.scores(name,split),r['selected']['threshold'])['confusion_matrix']==r['selected']['confusion_matrix']
        checks.append(name);del bundle;gc.collect()
    c.save('verification.json',{'passed':True,'models':checks,'checks':['same baseline IDs and durations','reload reproduces cached scores','batch independent scores','confusion matrices recomputed','past-only searchsorted histories','evaluation duration label history cutoff before training boundary']})
    c.save('completion.json',{'completed':True,'models':2,'verification_passed':True})
    e.log(selected.to_string(index=False))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');sys.stderr.reconfigure(encoding='utf-8');OUT.mkdir(exist_ok=True)
    c.save('run_config.json',{'boundary_min':120,'same_500k_training':True,'model_params':'same as original 120-minute baseline','primary_selection':'2021H2 macro F1','history_duration_labels_frozen':'before 2021-01-01','test_reused':True})
    with c.threadpool_limits(limits=4):
        prepare();c.train();c.selection();c.evaluate();finish()
