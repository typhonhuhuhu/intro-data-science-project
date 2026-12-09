"""Deterministic weather preparation and research JSON prediction entry point."""
from severity import ROOT, source_path
import argparse
import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import joblib
import numpy as np
import pandas as pd
from weather_processing import NUMERIC_WEATHER, CATEGORY_WEATHER, GROUP_KEYS, context
from severity_stage234 import FACILITIES
from prepare_model import normalize_zipcode


BUNDLE=ROOT/'Analysis/severity_runtime/runtime.joblib'
WEATHER=NUMERIC_WEATHER+CATEGORY_WEATHER
LIMITS={'temperature_c':(-60,60),'humidity_pct':(0,100),'pressure_hpa':(800,1100),'visibility_km':(0,160),'wind_speed_kmh':(0,400)}

class FrozenWeather:
    """Row-independent region/month medians; no current-batch/station borrowing."""
    def fit(self,raw):
        ctx=context(raw)
        self.global_medians=raw[NUMERIC_WEATHER].median()
        if self.global_medians.isna().any(): raise ValueError('Missing training weather field')
        self.groups={tuple(keys):ctx.groupby(keys)[NUMERIC_WEATHER].agg(['median','count']) for keys in [GROUP_KEYS,['state','month']]}
        return self
    def transform(self,raw):
        result=raw.copy().reset_index(drop=True); ctx=context(result)
        for col in WEATHER:
            result[col+'_was_missing']=result[col].isna().astype('int8')
            if col in NUMERIC_WEATHER:
                result[col]=pd.to_numeric(result[col]).astype(float)
                for keys,stats in self.groups.items():
                    index=pd.MultiIndex.from_frame(ctx[list(keys)])
                    med=stats[(col,'median')].reindex(index).to_numpy()
                    count=stats[(col,'count')].reindex(index).to_numpy()
                    take=result[col].isna() & (count>=30) & pd.notna(med)
                    result.loc[take,col]=med[take]
                result[col]=result[col].fillna(self.global_medians[col])
            else: result[col]=result[col].astype('string').fillna('Unknown')
        result['weather_missing_n']=result[[c+'_was_missing' for c in WEATHER]].sum(axis=1).astype('int8')
        result['zipcode']=normalize_zipcode(result.zipcode)
        return result

def validate_record(record, *, facilities=FACILITIES):
    """Canonical SI inputs; explicit IANA zone and local ISO timestamps."""
    if not isinstance(record,dict): raise ValueError('Each record must be an object')
    required=['start_time','weather_timestamp','timezone','state','county','city','zipcode','sunrise_sunset','start_lat','start_lng',*facilities,*WEATHER]
    missing=[c for c in required if c not in record]
    if missing: raise ValueError('Missing fields: '+','.join(missing))
    r={k:record[k] for k in required}
    try: zone=ZoneInfo(r['timezone'])
    except (KeyError,ValueError,TypeError): raise ValueError('timezone must be an IANA zone')
    dates=[]
    for name in ['start_time','weather_timestamp']:
        try: value=datetime.fromisoformat(r[name].replace('Z','+00:00'))
        except (TypeError,ValueError,AttributeError): raise ValueError(name+' must be an ISO timestamp')
        if value.tzinfo is None:
            d0=value.replace(tzinfo=zone,fold=0); d1=value.replace(tzinfo=zone,fold=1)
            if d0.utcoffset()!=d1.utcoffset(): raise ValueError(name+' is ambiguous/nonexistent; use an explicit offset')
            value=d0
        local=value.astimezone(zone)
        # Normalize UTC/offset timestamps to the specified location's clock.
        r[name]=local.replace(tzinfo=None).isoformat(sep=' ')
        dates.append(value.timestamp())
    lag=(dates[0]-dates[1])/60
    if not 0<=lag<=30: raise ValueError('Weather observation must precede event by0..30 minutes')
    for name,lo,hi in [('start_lat',17,72),('start_lng',-180,-60)]:
        value=r[name]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value) or not lo<=value<=hi: raise ValueError(name+' invalid')
    for name in facilities:
        if not isinstance(r[name],(int,bool)) or r[name] not in [0,1]: raise ValueError(name+' requires observed0/1; unknown is unsupported')
    for name,(lo,hi) in LIMITS.items():
        value=r[name]
        if value is not None and (isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value) or not lo<=value<=hi): raise ValueError(name+' out of range')
    for name in CATEGORY_WEATHER:
        if r[name] is not None and (not isinstance(r[name],str) or not r[name].strip()): raise ValueError(name+' must be nonempty text or null')
    if sum(r[c] is None for c in WEATHER)>1: raise ValueError('At most one missing weather value is supported')
    for name in ['state','county','city','zipcode','sunrise_sunset']:
        if not isinstance(r[name],str) or not r[name].strip(): raise ValueError(name+' must be nonempty text')
    r['state']=r['state'].strip().upper()
    if len(r['state'])!=2 or not r['state'].isalpha(): raise ValueError('state requires two-letter code')
    if r['sunrise_sunset'].strip().casefold() not in ['day','night']: raise ValueError('sunrise_sunset must be Day or Night')
    if pd.isna(normalize_zipcode(pd.Series([r['zipcode']])).iloc[0]): raise ValueError('zipcode invalid')
    r['airport_code']='external_observation'  # Context identifier only; no station lookup.
    return r

class SeverityRuntime:
    def __init__(self,bundle_path=BUNDLE):
        self.bundle=joblib.load(bundle_path)
    def prepare(self,records):
        if not isinstance(records,list) or not 1<=len(records)<=100: raise ValueError('records must contain1..100 items')
        return self.bundle['weather'].transform(pd.DataFrame([validate_record(r) for r in records]))
    def predict(self,records):
        prepared=self.prepare(records); encoder=self.bundle['inputs']; x=encoder.encode(prepared)
        if not np.isfinite(x).all(): raise ValueError('Prepared features invalid')
        p=self.bundle['model'].predict_proba(pd.DataFrame(x,columns=encoder.columns))
        if not np.isfinite(p).all() or not np.allclose(p.sum(axis=1),1): raise ValueError('Invalid probabilities')
        vocabulary_encoder=encoder
        while hasattr(vocabulary_encoder,'original'): vocabulary_encoder=vocabulary_encoder.original
        levels_by_column=vocabulary_encoder.baseline.levels
        result=[]
        for _,row in prepared.iterrows():
            result.append({'filled_weather_fields':[c for c in WEATHER if row[c+'_was_missing']],
             'unseen_categories':[c for c,levels in levels_by_column.items() if str(row[c]).strip().casefold() not in levels]})
        for d,prob in zip(result,p):
            d.update(probabilities={str(i+1):float(v) for i,v in enumerate(prob)},most_likely_grade=str(int(prob.argmax()+1)))
        return {'model_version':'runtime_frozen_region_v1','status':'research_only','probability_calibrated':False,
          'scope':'historical_mixed_report_sources;conditional_on_accident','source_generalization_accepted':False,
          'grade1_validation':'insufficient_discrimination','predictions':result}

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--input',required=True); parser.add_argument('--output',required=True)
    args=parser.parse_args(); payload=json.loads(Path(args.input).read_text(encoding='utf-8-sig'))
    result=SeverityRuntime().predict(payload['records'])
    with Path(args.output).open('x',encoding='utf-8') as out: json.dump(result,out,ensure_ascii=False,indent=2,allow_nan=False)

if __name__=='__main__': main()
