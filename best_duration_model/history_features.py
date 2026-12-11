"""Past-only historical context, using a local read-only reference database."""
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
from preprocessing import encode_features,utc
CUTOFF=1609459200.
NEW=['grid5', 'grid20', 'road_type', 'g5_count_15min', 'g5_count_30min', 'g5_count_60min', 'g5_count_120min', 'g5_30d_n', 'g5_30d_mean', 'g5_30d_std', 'g5_30d_gt75', 'g5_30d_gt120', 'g5_30d_gt180', 'g5_90d_n', 'g5_90d_mean', 'g5_90d_std', 'g5_90d_gt75', 'g5_90d_gt120', 'g5_90d_gt180', 'g20_count_15min', 'g20_count_30min', 'g20_count_60min', 'g20_count_120min', 'g20_30d_n', 'g20_30d_mean', 'g20_30d_std', 'g20_30d_gt75', 'g20_30d_gt120', 'g20_30d_gt180', 'g20_90d_n', 'g20_90d_mean', 'g20_90d_std', 'g20_90d_gt75', 'g20_90d_gt120', 'g20_90d_gt180']

def grid(lat,lon,scale):
    x=np.floor(np.asarray(lon)*111.32*np.cos(np.deg2rad(37))/scale).astype('int64')+25000
    y=np.floor(np.asarray(lat)*111.32/scale).astype('int64')+15000
    return x*100000+y

def features(frame,shared,history_path,sql_audit=False):
    original=dict(shared);original['features']=shared['base_features']
    z,_=encode_features(frame,original)
    extra=np.full((len(frame),len(NEW)),np.nan,dtype='float32')
    # start_utc is preferred; otherwise convert supplied local start using its timezone.
    if 'start_utc' in frame:s=pd.to_datetime(frame.start_utc,utc=True).dt.as_unit('ns').astype('int64').to_numpy()/1e9
    else:s=utc(pd.to_datetime(frame.start_time,format='mixed'),frame.timezone).astype('int64').to_numpy()/1e9
    assert np.isfinite(s).all() and (s>1e9).all()
    extra[:,2]=2
    if 'road_type' in frame:
        extra[:,2]=frame.road_type.to_numpy(dtype='int8')
        if not np.isin(extra[:,2],[0,1,2]).all(): raise ValueError('road_type must be 0,1,2')
    elif 'street' in frame:
        road=frame.street.fillna('').str.lower()
        extra[:,2]=np.where(road.str.contains(r'\b(?:interstate|highway|hwy|freeway|fwy|expressway)\b|\bi-\d|\bus-\d|\bstate route'),1,np.where(road.str.contains(r'\b(?:st|street|ave|avenue|rd|road|blvd|boulevard|ln|lane|dr|drive)\b'),0,2))
    history_path=Path(history_path).resolve()
    if not history_path.is_file(): raise FileNotFoundError('Supply --history with the historical reference SQLite database; see data/README.md')
    con=sqlite3.connect(history_path.as_uri()+'?mode=ro',uri=True)
    for scale in [5,20]:
        cells=grid(frame.start_lat,frame.start_lng,scale);extra[:,0 if scale==5 else 1]=pd.Categorical(cells,categories=shared['history_categories'][f'g{scale}']).codes
        base=3+(0 if scale==5 else 16)
        if not sql_audit:
            for key in np.unique(cells):
                idx=np.flatnonzero(cells==key);t=s[idx]
                a=np.array(con.execute(f'SELECT s,e,d FROM events WHERE g{scale}=? ORDER BY s',(int(key),)).fetchall(),dtype='float64')
                if len(a)==0:
                    extra[idx,base:base+4]=0
                    extra[idx,base+4]=0;extra[idx,base+10]=0
                    continue
                for j,m in enumerate([15,30,60,120]):extra[idx,base+j]=np.searchsorted(a[:,0],t,'left')-np.searchsorted(a[:,0],t-m*60,'left')
                good=np.isfinite(a[:,1])&np.isfinite(a[:,2]);ee=a[good,1];dd=a[good,2];order=np.argsort(ee);ee=ee[order];dd=dd[order]
                at=np.minimum(t,CUTOFF);right=np.searchsorted(ee,at,'left')
                pre=[np.r_[0,np.cumsum(v)] for v in [dd,dd*dd,(dd>75).astype(int),(dd>120).astype(int),(dd>180).astype(int)]]
                for j,days in enumerate([30,90]):
                    left=np.searchsorted(ee,at-days*86400,'left');n=right-left;p=base+4+j*6;extra[idx,p]=n
                    mean=np.divide(pre[0][right]-pre[0][left],n,out=np.full(len(n),np.nan),where=n>0)
                    var=np.divide(pre[1][right]-pre[1][left],n,out=np.full(len(n),np.nan),where=n>0)-mean*mean
                    extra[idx,p+1]=mean;extra[idx,p+2]=np.sqrt(np.maximum(0,var))
                    for k in range(3):extra[idx,p+3+k]=np.divide(pre[k+2][right]-pre[k+2][left],n,out=np.full(len(n),np.nan),where=n>0)
            continue
        for i,(key,t) in enumerate(zip(cells,s)):
            for j,m in enumerate([15,30,60,120]):
                extra[i,base+j]=con.execute(f'SELECT count(*) FROM events WHERE g{scale}=? AND s>=? AND s<?',(int(key),t-m*60,t)).fetchone()[0]
            at=min(t,CUTOFF)
            for j,days in enumerate([30,90]):
                row=con.execute(f'SELECT count(*),avg(d),avg(d*d),avg(d>75),avg(d>120),avg(d>180) FROM events WHERE g{scale}=? AND e>=? AND e<? AND d IS NOT NULL',(int(key),at-days*86400,at)).fetchone()
                n,mean,sq,*rates=row;p=base+4+j*6
                extra[i,p]=n
                if n:extra[i,p+1:p+6]=[mean,np.sqrt(max(0,sq-mean*mean)),*rates]
    con.close()
    extra=np.where(np.isnan(extra),shared['history_medians'],extra)
    return np.concatenate([z,extra],axis=1)
