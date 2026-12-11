"""Portable frozen preprocessing. No training is performed at import."""
import numpy as np
import pandas as pd
import feature_definition as d
WEATHER=d.WEATHER

def utc(series, zones):
    result=pd.Series(pd.NaT,index=series.index,dtype='datetime64[ns, UTC]')
    for zone, ids in zones.groupby(zones).groups.items():
        if zone not in ['US/Eastern','US/Central','US/Mountain','US/Pacific']:
            continue
        result.loc[ids]=series.loc[ids].dt.tz_localize(zone,ambiguous='NaT',nonexistent='NaT').dt.tz_convert('UTC')
    return result

class TrainOnlyPreprocessor:
    """Region/month medians, then train median; categorical missing uses Unknown.
    No evaluation batch observations or statistics are used to fill another row.
    """
    def fit(self, frame):
        assert frame['split'].eq('train').all() and len(frame)==500000
        self.medians=frame[d.NUMERIC_WEATHER].median()
        self.groups={}
        ctx=self.context(frame)
        for keys in [('state','county','month'),('state','month')]:
            self.groups[keys]=ctx.groupby(list(keys))[d.NUMERIC_WEATHER].agg(['median','count'])
        assert self.medians.notna().all()
        return self
    def context(self,frame):
        x=frame.copy()
        x['month']=pd.to_datetime(x.start_time,format='mixed').dt.month
        for c in ['state','county']:x[c]=x[c].astype('string').str.strip().str.casefold().fillna('<unknown>')
        return x
    def filled(self,frame):
        result=frame.copy();ctx=self.context(frame)
        for c in WEATHER:
            missing=result[c].isna();result[c+'_was_missing']=missing.astype('int8')
            if c in d.NUMERIC_WEATHER:
                result[c]=pd.to_numeric(result[c],errors='coerce').astype(float)
                for keys,stats in self.groups.items():
                    idx=pd.MultiIndex.from_frame(ctx[list(keys)])
                    med=stats[(c,'median')].reindex(idx).to_numpy()
                    count=stats[(c,'count')].reindex(idx).to_numpy()
                    mask=result[c].isna() & (count>=30) & np.isfinite(med)
                    result.loc[mask,c]=med[mask]
                result[c]=result[c].fillna(self.medians[c])
            else: result[c]=result[c].astype('string').fillna('Unknown')
        result['weather_missing_n']=sum(result[c+'_was_missing'] for c in WEATHER)
        return result
    def features(self,frame): return d.make_features(self.filled(frame))

def encode_features(frame,shared):
    x=shared['preprocessor'].features(frame)
    if 'features' in shared:assert list(x)==shared['features']
    z=np.empty((len(x),len(x.columns)),dtype='float32')
    for j,c in enumerate(x):
        if c in shared['categories']:
            z[:,j]=pd.Categorical(x[c].where(x[c].isin(shared['categories'][c])),categories=shared['categories'][c]).codes
        else:z[:,j]=x[c].to_numpy(dtype='float32')
    return z,list(x)
