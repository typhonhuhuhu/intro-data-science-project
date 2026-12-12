"""Standalone offline course APIs. Run with a request object as one CLI argument."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from functools import lru_cache

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "runtime_src"))

# The packaged Predictor embeds training parameters. It does not read project configs.
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(var, "2")


class ContractError(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


@lru_cache(maxsize=20)
def read(relative):
    return json.loads((BASE / relative).read_text(encoding="utf-8"))


def exact(payload, names):
    if not isinstance(payload, dict) or set(payload) != set(names):
        raise ContractError("INVALID_FIELDS", f"Expected exactly {', '.join(names)}")


def verified_file(path, expected):
    with (BASE/path).open("rb") as stream:
        actual=hashlib.file_digest(stream,"sha256").hexdigest()
    if actual!=expected:
        raise ContractError("DATA_INTEGRITY",f"Fingerprint mismatch {path}")


@lru_cache(maxsize=3)
def models(task):
    import joblib
    spec=read(f"{task}/manifest.json")
    def checked(item):
        relative=f"{task}/{item['file']}"
        verified_file(relative,item["sha256"])
        return joblib.load(BASE/relative)
    return spec,[checked(x) for x in spec["components"]],checked(spec["calibrator"]) if spec["calibrator"] else None


@lru_cache(maxsize=3)
def replay_catalog(task):
    path=f"{task}/catalog.json"
    verified_file(path,read(f"{task}/manifest.json")["catalog_sha256"])
    return read(path)


def replay(payload):
    import numpy as np
    from model_optimization.experiments import calibrate, classify, scores
    exact(payload, ("task", "ids"))
    task=payload["task"]
    if task not in ("severity_ranking","duration_research","duration_binary"):
        raise ContractError("UNSUPPORTED_MODEL","Only the versioned archive models are installed")
    ids=payload["ids"]
    if not isinstance(ids,list) or not 1<=len(ids)<=100 or any(type(x) is not int for x in ids):
        raise ContractError("INVALID_IDS","Provide 1–100 integer A-ID suffixes")
    catalog=replay_catalog(task)
    if any(str(i) not in catalog for i in ids):
        raise ContractError("NOT_IN_CATALOG","Use only an ID from the indicated historical catalog")
    spec,estimators,calibrator=models(task)
    x=np.array([[catalog[str(i)]["inputs"][k] for k in spec["features"]] for i in ids],dtype=np.float32)
    score,_,_=scores(estimators,x,spec["mode"])
    score=calibrate(score,calibrator)
    decisions=classify(score,spec["rule"])
    out=[]
    for i,p,pred in zip(ids,score,decisions,strict=True):
        row={"historical_id":i,"model_version":spec["version"],"research_only":True}
        if task=="duration_binary":
            row.update(long_score=float(p[-1]),long_flag=bool(p[-1]>=spec["long_cut"]))
        else:
            row.update(scores=p.tolist(),decision=spec["class_order"][pred])
        out.append(row)
    return out


def historical(payload):
    exact(payload,("state","month","day_type","hour_start"))
    state,month,kind,hour=(payload[k] for k in ("state","month","day_type","hour_start"))
    index=read("historical_statistics/index.json")
    if (not isinstance(state,str) or state not in index["states"] or month not in index["months"]
        or kind not in ("weekday","weekend") or type(hour) is not int or hour not in (0,4,8,12,16,20)):
        raise ContractError("OUT_OF_SCOPE","Use an indexed state, historical month, weekday/weekend and 4-hour block")
    row=read(f"historical_statistics/{state}.json").get(f"{month}|{kind}|{hour}")
    if row is None:
        raise ContractError("NO_DATA","No reports meet this historical filter")
    return row


def ranking(payload):
    exact(payload,("period","cohort","state","budget"))
    p,c,s,b=(payload[k] for k in ("period","cohort","state","budget"))
    if (p not in ("2022Q4","2023Q1") or c not in ("full","common") or not isinstance(s,str)
        or type(b) not in (int,float) or b not in (.01,.02,.05,.10,.15,.20,.30,.50)):
        raise ContractError("OUT_OF_SCOPE","Use a supported period, cohort, region and inspection budget")
    if s=="ALL":
        data=read("severity_ranking/ranking_full.json")
    else:
        index=read("severity_ranking/ranking_states.json")
        if s not in index:
            raise ContractError("LOW_OR_UNKNOWN_SUPPORT","State is outside the published support")
        data=read(f"severity_ranking/regions/{s}.json")
    rows=[r for r in data if r["period"]==p and r["scope"]==c and r["fraction"]==b]
    if not rows:
        raise ContractError("LOW_OR_UNKNOWN_SUPPORT","This state/cohort/period has inadequate support")
    return rows


def queue(payload):
    exact(payload,("period","service_minutes","reviewers","deadline_minutes","policy"))
    period,service,staff,deadline,mode=(payload[x] for x in ("period","service_minutes","reviewers","deadline_minutes","policy"))
    if (period not in ("2022Q4","2023Q1") or any(type(x) is not int for x in (service,staff,deadline)) or
        service not in (5,10,15,20,30) or staff not in (1,2,3) or deadline not in (15,30,60) or mode not in
        ("FIFO","LIFO","history","logistic","model","score_age","random_choice","random_fixed")):
        raise ContractError("OUT_OF_SCOPE","Choose a tested simulation parameter combination")
    if service>deadline:
        raise ContractError("STRUCTURALLY_INFEASIBLE","One review takes longer than the completion deadline")
    return [dict(row,timely_count=row[f"timely_{deadline}"],timely_share=row[f"timely_{deadline}"]/row["n"])
            for row in read("simulation/outcomes.json") if row["period"]==period and row["service_minutes"]==service
            and row["reviewers"]==staff and row["policy"]==mode]


def observed(payload):
    exact(payload,("task","ids"))
    task=payload["task"]
    if task not in ("severity_ranking","duration_research","duration_binary"):
        raise ContractError("UNSUPPORTED_MODEL","Use a catalog model")
    ids=payload["ids"]
    if not isinstance(ids,list) or not 1<=len(ids)<=100 or any(type(i) is not int for i in ids):
        raise ContractError("INVALID_IDS","Provide 1–100 archive IDs")
    truth=read(f"{task}/observed_outcomes.json")
    if any(str(i) not in truth for i in ids):
        raise ContractError("NOT_IN_CATALOG","Observed truth unavailable")
    return [truth[str(i)] for i in ids]


API={"replay":replay,"observed":observed,"historical":historical,"ranking":ranking,"queue":queue}


def request(action,payload):
    if action not in API:
        return {"ok":False,"error":{"code":"UNSUPPORTED_ACTION","message":"No free-input prediction endpoint"}}
    try:
        return {"ok":True,"data":API[action](payload)}
    except ContractError as e:
        return {"ok":False,"error":{"code":e.code,"message":str(e)}}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action")
    cli.add_argument("json")
    args=cli.parse_args()
    try:
        result=request(args.action,json.loads(args.json))
    except json.JSONDecodeError:
        result={"ok":False,"error":{"code":"INVALID_JSON","message":"Malformed request object"}}
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))
