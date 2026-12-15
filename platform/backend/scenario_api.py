"""Free-input historical scenarios using existing, unchanged model weights."""
from pathlib import Path
from functools import lru_cache
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import hashlib
import json
import sys
import uuid
import threading
from typing import Literal
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StrictBool, model_validator

BASE=Path(__file__).resolve().parents[1]
PACKAGE=BASE/"scenario_models/best_duration_model"
sys.path.append(str(BASE/"ml_vendor"))
router=APIRouter(prefix="/api/scenario/v1")
LOCK=threading.Lock()
FACILITIES=["amenity","bump","crossing","give_way","junction","no_exit","railway","roundabout","station","stop","traffic_calming","traffic_signal"]
NUMERIC=["temperature_c","humidity_pct","pressure_hpa","visibility_km","wind_speed_kmh"]
class Strict(BaseModel):
    model_config=ConfigDict(extra="forbid",allow_inf_nan=False)
class Weather(Strict):
    observed_at:datetime
    temperature_c:FiniteFloat|None=None
    humidity_pct:FiniteFloat|None=Field(None,ge=0,le=100)
    pressure_hpa:FiniteFloat|None=Field(None,gt=0)
    visibility_km:FiniteFloat|None=Field(None,ge=0)
    wind_speed_kmh:FiniteFloat|None=Field(None,ge=0)
    wind_direction:str|None=Field(None,max_length=30)
    weather_condition:str|None=Field(None,max_length=80)
class Scenario(Strict):
    latitude:FiniteFloat=Field(ge=-90,le=90)
    longitude:FiniteFloat=Field(ge=-180,le=180)
    state:str|None=Field(None,max_length=2)
    timezone:str=Field(max_length=60)
    start_local:datetime
    utc_offset:str|None=Field(None,pattern=r"^[+-][0-9]{2}:[0-9]{2}$")
    road_class:Literal["interstate","us_route","state_route","avenue","local_or_unclassified"]|None=None
    daylight:Literal["Day","Night"]|None=None
    county:str|None=Field(None,max_length=100)
    city:str|None=Field(None,max_length=100)
    zipcode:str|None=Field(None,pattern=r"^[0-9]{5}(-[0-9]{4})?$")
    facilities:dict[str,StrictBool|None]=Field(default_factory=dict)
    weather:Weather|None=None
    compare_2_4:bool=False
    @model_validator(mode="after")
    def facilities_valid(self):
        if any(k not in FACILITIES or (v is not None and type(v) is not bool) for k,v in self.facilities.items()):
            raise ValueError("设施仅支持白名单中的有、无、未知")
        return self

@lru_cache(maxsize=1)
def states():
    return json.loads((BASE/"data/states.json").read_text(encoding="utf8"))["features"]
def ring_contains(x,y,ring):
    inside=False
    for a,b in zip(ring,ring[1:]):
        if (a[1]>y)!=(b[1]>y) and x<(b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0]:inside=not inside
    return inside
def state_at(x,y):
    for f in states():
        g=f["geometry"]
        for poly in ([g["coordinates"]] if g["type"]=="Polygon" else g["coordinates"]):
            if ring_contains(x,y,poly[0]) and not any(ring_contains(x,y,r) for r in poly[1:]):return f["properties"]["state"]
    return None
def fail(message):
    raise HTTPException(422,detail=message)
def normalize(p):
    if p.start_local.tzinfo is not None:fail("当地时间请不带偏移量，时区请单独选择。")
    try:z=ZoneInfo(p.timezone)
    except (KeyError,ValueError):fail("请选择合法的 IANA 时区。")
    choices={}
    for fold in (0,1):
        local=p.start_local.replace(tzinfo=z,fold=fold);utc=local.astimezone(timezone.utc)
        if utc.astimezone(z).replace(tzinfo=None)==p.start_local:choices[utc]=local
    if not choices:fail("当地时刻不存在，请检查夏令时并重新选择。")
    if p.utc_offset:
        choices={u:l for u,l in choices.items() if l.strftime("%z")==p.utc_offset.replace(":","")}
    if not choices:fail("UTC 偏移与时区不一致。")
    if len(choices)>1:fail("当地时刻重复，请提供 utc_offset 区分夏令时。")
    utc=next(iter(choices))
    state=state_at(p.longitude,p.latitude)
    if not state:fail("坐标不在已支持的美国州界内，边界附近请核对位置。")
    if p.state and p.state!=state:fail("州代码与坐标不一致。")
    warnings=[]
    if p.weather:
        if p.weather.observed_at.tzinfo is None:fail("气象观测时刻必须包含 UTC 偏移。")
        lag=(utc-p.weather.observed_at).total_seconds()
        if not 0<=lag<=1800:fail("天气观测须在事故开始前0至30分钟内，请修正或移除天气。")
    else:warnings.append("未填写天气，使用冻结的缺失处理规则，结果属于输入缺失研究情景。")
    if len(p.facilities)<12 or any(v is None for v in p.facilities.values()):warnings.append("部分设施未知，未自动视为无设施。")
    return dict(state=state,start_utc=utc.isoformat(),start_local=p.start_local.isoformat(),timezone=p.timezone),warnings
def unavailable(reason):return dict(status="unavailable",message=reason)

@lru_cache(maxsize=1)
def duration_assets():
    sys.path.insert(0,str(PACKAGE))
    import joblib
    from catboost import CatBoostClassifier
    entries=json.loads((PACKAGE/"manifest.json").read_text(encoding="utf8"))
    hist=json.loads((PACKAGE/"data/history_manifest.json").read_text(encoding="utf8"))
    for item in [*entries,dict(path="data/history.sqlite",sha256=hist["sha256"])]:
        if item["path"] in ["artifacts/model.cbm","artifacts/decision.json","artifacts/preprocessing.joblib","artifacts/feature_schema.json","feature_definition.py","preprocessing.py","history_features.py","data/history.sqlite"]:
            with (PACKAGE/item["path"]).open("rb") as f:
                if hashlib.file_digest(f,"sha256").hexdigest()!=item["sha256"]:raise ValueError("MODEL_INTEGRITY")
    shared=joblib.load(PACKAGE/"artifacts/preprocessing.joblib")
    model=CatBoostClassifier();model.load_model(str(PACKAGE/"artifacts/model.cbm"))
    return shared,model,json.loads((PACKAGE/"artifacts/decision.json").read_text(encoding="utf8")),json.loads((PACKAGE/"artifacts/feature_schema.json").read_text(encoding="utf8"))

def duration(p,n):
    import pandas as pd
    import numpy as np
    from catboost import Pool
    shared,model,cfg,schema=duration_assets()
    from history_features import features
    row=dict(start_time=n["start_local"],start_utc=n["start_utc"],start_lat=p.latitude,start_lng=p.longitude,
        state=n["state"],county=p.county,city=p.city,zipcode=p.zipcode,sunrise_sunset=p.daylight,
        road_type=2 if p.road_class is None else (1 if p.road_class in ["interstate","us_route","state_route"] else 0))
    row.update({k:p.facilities.get(k) for k in FACILITIES})
    wx=p.weather.model_dump() if p.weather else {}
    row.update({k:wx.get(k) for k in [*NUMERIC,"wind_direction","weather_condition"]})
    x=features(pd.DataFrame([row]),shared,PACKAGE/"data/history.sqlite")
    frame=pd.DataFrame(x,columns=schema["features"])
    for j in schema["categorical_indices"]:frame[schema["features"][j]]=x[:,j].astype("int32")
    raw=model.predict_proba(Pool(frame,cat_features=schema["categorical_indices"],thread_count=2),thread_count=2).astype("float32")[0]
    weighted=raw*np.array(cfg["weights"]);i=int(weighted.argmax())
    return dict(status="available",model_version="legacy-catboost-77-v1",class_order=cfg["classes"],
        raw_scores=raw.tolist(),decision_scores=weighted.tolist(),predicted_band=cfg["classes"][i],
        band_label=["短时 · 0–60分钟","中时 · 超过60–120分钟","长时 · 超过120–1440分钟"][i],
        research_only=True,decision_weights=cfg["weights"])

@lru_cache(maxsize=1)
def severity_context():
    from replication_api import estimator
    model,e=estimator()
    from model_optimization.features import Cohort,Historical
    protocol=json.loads((BASE/"replication/Analysis/model_optimization/config/protocol.json").read_text())
    cohort=Cohort(protocol)
    levels=json.loads((BASE/"replication/Analysis/model_optimization/datasets/levels.json").read_text())
    return model,e,cohort,Historical(cohort),levels
def severity(p,n):
    import numpy as np
    model,e,cohort,history,levels=severity_context()
    from model_optimization.features import raw_features
    r=np.zeros(1,dtype=cohort.table.dtype)
    r["s"]=int(datetime.fromisoformat(n["start_utc"]).timestamp())
    for k in r.dtype.names:
        if r.dtype[k].kind=="f":r[k]=np.nan
    for k,v in dict(lat=p.latitude,lng=p.longitude,hour=p.start_local.hour,dow=p.start_local.weekday(),month=p.start_local.month,night={"Day":0,"Night":1}.get(p.daylight,-1)).items():r[k]=v
    wx=p.weather.model_dump() if p.weather else {}
    for k in NUMERIC:r[k]=wx.get(k) if wx.get(k) is not None else np.nan
    r["weather_missing"]=sum(wx.get(k) is None for k in [*NUMERIC,"wind_direction","weather_condition"])
    for k,v in dict(state=n["state"],road=p.road_class,wind_direction=wx.get("wind_direction"),weather_condition=wx.get("weather_condition")).items():r[k]=levels[k].get(v,-1)
    for k in FACILITIES:r[k]=-1 if p.facilities.get(k) is None else int(p.facilities[k])
    x=raw_features(r,e["config"]["groups"],history.fields(r,"2022-08-01"))
    score=float(model.probabilities(x)[0,-1]);threshold=e["rule"]["threshold"]
    return dict(status="available",model_version="independent-replication-v1",scope="假定Source1且仅二级与四级的条件研究",class_order=[2,4],
        grade4_score=score,threshold=threshold,decision=4 if score>=threshold else 2,research_only=True,
        message="单起分类未达项目门槛，研究分数未经概率校准。")

@router.get("/metadata")
def metadata():
    return dict(duration_available=(PACKAGE/"data/history.sqlite").exists(),severity_classes=[2,4],
        duration_classes=["short","middle","long"],facilities=FACILITIES,
        scope="历史情景 · 2016-01-01至2023-04-01前；等级评分2022-08-01起",
        sample=json.loads((BASE/"docs/07-情景预测/scenario.request.json").read_text(encoding="utf8")))
@router.post("/validate")
def validate(p:Scenario):
    n,w=normalize(p);return dict(normalized_input=n,warnings=w)
@router.post("/predict")
def predict(p:Scenario):
    n,w=normalize(p);utc=datetime.fromisoformat(n["start_utc"])
    if not datetime(2016,1,1,tzinfo=timezone.utc)<=utc<datetime(2023,4,1,tzinfo=timezone.utc):fail("请选择2016年初至2023年4月前的历史情景，当前快照不支持未来预测。")
    with LOCK:
        try:d=duration(p,n)
        except Exception:
            import logging
            logging.exception("scenario duration failed")
            d=unavailable("时长模型或历史库暂不可用，请检查本地资产后重试。")
        s=unavailable("当前等级模型仅支持二级与四级，请主动选择研究假设。")
        if p.compare_2_4:
            if utc<datetime(2022,8,1,tzinfo=timezone.utc):s=unavailable("等级历史快照从2022年8月起适用，请调整日期。")
            else:
                try:s=severity(p,n)
                except Exception:
                    import logging
                    logging.exception("scenario severity failed")
                    s=unavailable("等级模型或冻结快照暂不可用。")
    result=dict(request_id=str(uuid.uuid4()),status="ok" if s["status"]==d["status"]=="available" else "partial",
        normalized_input=n,warnings=w,severity=s,duration=d)
    if s["status"]==d["status"]=="unavailable":raise HTTPException(503,detail=result)
    return result
