"""Frozen 42-feature transformation used by the selected model."""
import numpy as np
import pandas as pd

NUMERIC_WEATHER=['temperature_c','humidity_pct','pressure_hpa','visibility_km','wind_speed_kmh']

CATEGORY_WEATHER=['wind_direction','weather_condition']

WEATHER=NUMERIC_WEATHER+CATEGORY_WEATHER

FACILITIES=['amenity','bump','crossing','give_way','junction','no_exit','railway',
            'roundabout','station','stop','traffic_calming','traffic_signal']

CATEGORICAL=['state','county','city','zipcode','sunrise_sunset']+CATEGORY_WEATHER

GROUPS={
    'time':['hour_sin','hour_cos','weekday_sin','weekday_cos','month_sin','month_cos','is_weekend','sunrise_sunset'],
    'location':['start_lat','start_lng','state','county','city','zipcode'],
    'facilities':FACILITIES+['facility_count'],
    'weather':WEATHER+['weather_missing_n']+[c+'_was_missing' for c in WEATHER],
}

def make_features(data):
    """42个输入特征；只读取明确列出的四类事前字段，不读取时长或划分。"""
    dates=pd.to_datetime(data['start_time'],format='mixed',errors='raise')
    if dates.isna().any():
        raise ValueError('Missing start_time')
    frame=pd.DataFrame(index=data.index)
    hour=dates.dt.hour+dates.dt.minute/60+dates.dt.second/3600
    for label,values,period in [('hour',hour,24),('weekday',dates.dt.dayofweek,7),('month',dates.dt.month-1,12)]:
        frame[label+'_sin']=np.sin(2*np.pi*values/period)
        frame[label+'_cos']=np.cos(2*np.pi*values/period)
    frame['is_weekend']=dates.dt.dayofweek.ge(5).astype('float32')
    for column in CATEGORICAL:
        frame[column]=data[column].astype('string').str.strip().str.casefold().fillna('unknown')
    for column in ['county','city']:
        frame[column]=frame['state']+'|'+frame[column]
    for column in ['start_lat','start_lng']+FACILITIES+NUMERIC_WEATHER+['weather_missing_n']+[c+'_was_missing' for c in WEATHER]:
        frame[column]=pd.to_numeric(data[column],errors='coerce')
    frame['facility_count']=frame[FACILITIES].sum(axis=1,min_count=len(FACILITIES))
    for column in frame:
        if column not in CATEGORICAL:
            frame[column]=frame[column].astype('float32')
    order=[c for group in GROUPS.values() for c in group]
    assert len(set(order))==len(order)==42
    return frame[order]
