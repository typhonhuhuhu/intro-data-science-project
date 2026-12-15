"""Independent reproduction APIs with inference and labels kept separate."""
import json
import sys
from pathlib import Path
from functools import lru_cache
from fastapi import APIRouter, HTTPException

ROOT=Path(__file__).resolve().parents[1]/"replication"
router=APIRouter(prefix="/api/replication")

@lru_cache(maxsize=16)
def load(name):
    file=ROOT/(name+".json")
    if not file.exists():raise HTTPException(503,detail="独立实验尚未完成。")
    return json.loads(file.read_text(encoding="utf-8"))

@router.get("/metadata")
def meta():
    r=load("release")
    ranking=load("ranking")
    return {**r,"states":sorted({x["state"] for x in ranking}),
            "policies":["FIFO","LIFO","random_choice","random_fixed","history","logistic","model","score_age"]}

@router.get("/evaluation")
def evaluation():return load("evaluation")

@router.get("/catalog")
def catalog():return [{"id":int(k),"display":v["display"]} for k,v in load("catalog").items()]

def exact(p,keys):
    if set(p)!=set(keys):raise HTTPException(422,detail="参数字段不符合独立实验接口。")

@router.post("/ranking")
def ranking(p:dict):
    exact(p,["period","budget","state"])
    if p["period"] not in ["2022Q4","2023Q1"] or type(p["budget"]) not in (float,int) or p["budget"] not in [.01,.02,.05,.1,.15,.2,.3,.5]:
        raise HTTPException(422,detail="请选择支持的季度及预算档位。")
    rows=[r for r in load("ranking") if r["period"]==p["period"] and r["fraction"]==p["budget"] and r["state"]==p["state"]]
    if not rows:raise HTTPException(422,detail="此州在当前季度未达到2000条报告、30条四级报告的门槛。")
    curves=[r for r in load("ranking") if r["period"]==p["period"] and r["state"]==p["state"]]
    return {"rows":rows,"curves":curves}

@router.post("/queue")
def queue(p:dict):
    exact(p,["period","service_minutes","reviewers","deadline_minutes"])
    if p["period"] not in ["2022Q4","2023Q1"] or any(type(p[k]) is not int for k in ["service_minutes","reviewers","deadline_minutes"]) or p["service_minutes"] not in [5,10,15,20,30] or p["reviewers"] not in [1,2,3] or p["deadline_minutes"] not in [15,30,60]:
        raise HTTPException(422,detail="不支持的模拟参数。")
    d=p["deadline_minutes"]
    if p["service_minutes"]>d:raise HTTPException(422,detail="单次核实耗时超过完成时限。")
    rows=[dict(r,timely=r[f"timely_{d}"],coverage=r[f"timely_{d}"]/r["n"],se=r.get(f"se_{d}")) for r in load("queue")
          if all(r[k]==p[k] for k in ["period","service_minutes","reviewers"])]
    return {"rows":rows}

def valid_ids(p):
    exact(p,["ids"])
    ids=p["ids"]
    if not isinstance(ids,list) or not 1<=len(ids)<=100 or any(type(i) is not int or str(i) not in load("catalog") for i in ids):
        raise HTTPException(422,detail="仅支持1–100个目录内整数ID。")
    return ids

@lru_cache(maxsize=1)
def estimator():
    # Deserialize only locally trained trusted components.
    sys.path.append(str(ROOT.parent/"ml_vendor"))
    sys.path.insert(0,str(ROOT))
    import joblib
    e=load("evaluation")["experiment"]
    component=e["components"][0].replace("\\", "/")
    return joblib.load(ROOT/"Analysis/model_optimization"/component),e

@router.post("/replay")
def replay(p:dict):
    ids=valid_ids(p)
    import numpy as np
    model,e=estimator()
    x=np.array([load("catalog")[str(i)]["features"] for i in ids],dtype=np.float32)
    probs=model.probabilities(x)[:,-1]
    return [{"historical_id":i,"grade4_score":float(score),"decision":4 if score>=e["rule"]["threshold"] else 2,
             "model_version":"independent-replication-v1"} for i,score in zip(ids,probs,strict=True)]

@router.post("/observed")
def observed(p:dict):
    return [load("observed")[str(i)] for i in valid_ids(p)]
