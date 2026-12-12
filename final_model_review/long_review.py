from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, log_loss, matthews_corrcoef, precision_recall_curve, roc_auc_score)

from model_optimization.experiments import Predictor
from model_optimization.features import PORTABLE, columns, grouped_key, raw_features
from model_optimization.metrics import binary_threshold, top_pick, weekly_blocks
from .common import DATA, OUT, WORK, Evidence, grouped_rate, load, quarter, sha, table, write


def logistic(e, idx, selected):
    folder = WORK / "long_baseline"
    folder.mkdir(parents=True,exist_ok=True)
    record = OUT/"logs/additional_fit.json"
    path = folder/"scores.npz"
    if path.exists():
        assert load(record)["status"]=="complete"
        with np.load(path) as cached:
            np.testing.assert_array_equal(cached["idx"],idx)
            np.testing.assert_array_equal(cached["selected"],selected)
            return cached["p"],cached["p_select"]
    if record.exists():
        if load(record)["status"] == "complete":
            raise FileNotFoundError(f"Restore the completed same-sample baseline scores at {path}.")
        raise RuntimeError("An earlier fit was started but not committed. Review the fit ledger.")
    with np.load(DATA/"roles/duration_confirmation.npz") as role:
        train=role["train"]
        np.testing.assert_array_equal(role["evaluation"],idx)
        np.testing.assert_array_equal(role["selection"],selected)
    # Fixed logistic specification is chosen for missing same-sample comparator only.
    meta={"task":"duration","component":"logistic_long_baseline","status":"started","fit_count":1,
          "rounds":1,"n":len(train),"seed":e.protocol["seed"],"C":e.protocol["parameters"]["logistic_C"],
          "features":columns(PORTABLE),"train_end":e.cut,"selection_month":"2022-09",
          "label":"recorded interval >120 and <=1440 minutes","same_frozen_samples":True}
    write(record,meta)
    start = perf_counter()
    rows = e.t[train]
    model = Predictor("logistic",columns(PORTABLE),e.protocol).fit(raw_features(rows,PORTABLE),
                                                                   (rows["dur"]>120).astype(np.int8),"classification")
    joblib.dump(model,folder/"logistic.joblib",compress=3)
    p=model.probabilities(raw_features(e.t[idx],PORTABLE))[:,1]
    p_select=model.probabilities(raw_features(e.t[selected],PORTABLE))[:,1]
    np.savez_compressed(path,idx=idx,selected=selected,p=p,p_select=p_select)
    write(record,{**meta,"status":"complete","wall_seconds":perf_counter()-start,"artifact_sha256":sha(folder/"logistic.joblib")})
    return p,p_select


def binary_metrics(y,s,pred,probability=True):
    tn,fp,fn,tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    precision = tp/max(tp+fp,1)
    recall = tp/max(tp+fn,1)
    d={"n":len(y),"grade_long_n":int(y.sum()),"prevalence":y.mean(),"precision":precision,"recall":recall,
       "f1":2*tp/max(2*tp+fp+fn,1),"balanced_accuracy":.5*(recall+tn/max(tn+fp,1)),
       "mcc":matthews_corrcoef(y,pred),"tp":int(tp),"fp":int(fp),"fn":int(fn),"tn":int(tn),
       "reviewed":int(tp+fp),"ap":average_precision_score(y,s) if y.any() else None,
       "roc_auc":roc_auc_score(y,s) if len(np.unique(y))==2 else None,
       "brier":brier_score_loss(y,s) if probability else None,"log_loss":log_loss(y,np.c_[1-s,s],labels=[0,1]) if probability else None}
    for b in (.1,.2,.3):
        name=str(int(b*100))
        pick=top_pick(s,b)
        d["top"+name+"_coverage"]=y[pick].sum()/max(y.sum(),1)
        d["top"+name+"_lift"]=d["top"+name+"_coverage"]/pick.mean()
        d["top"+name+"_hits"]=int(y[pick].sum())
    return d


def ap_boot(y, score, block, draws):
    order = np.argsort(-score,kind="stable")
    truth, score, block = y[order],score[order],block[order]
    ties = np.r_[np.flatnonzero(score[:-1]!=score[1:]),len(score)-1]
    values=[]
    for weights in draws:
        w=weights[block]
        pos=np.cumsum(w*truth,dtype=np.int64)[ties]
        total=np.cumsum(w,dtype=np.int64)[ties]
        increments=np.diff(pos,prepend=0)
        precision=np.divide(pos,total,out=np.zeros(len(ties)),where=total>0)
        values.append(np.dot(precision,increments)/max(pos[-1],1))
    return np.asarray(values)


def run(e=None):
    e = e or Evidence()
    _, d = e.prediction("duration","winner")
    _, o = e.prediction("duration","ordinal")
    ids=d["idx"]
    assert np.array_equal(ids,o["idx"])
    with np.load(DATA/"roles/duration_confirmation.npz") as r:
        sel=r["selection"]
    rows, selection=e.t[ids],e.t[sel]
    assert np.all((rows["dur"]>=0)&(rows["dur"]<=1440))
    y, sy=(rows["dur"]>120).astype(np.int8),(selection["dur"]>120).astype(np.int8)
    np.testing.assert_array_equal(y,o["truth"]==2)
    lp,lps=logistic(e,ids,sel)
    frozen=e.t[e.history_ids]
    frozen=frozen[np.isfinite(frozen["dur"])]
    fy=frozen["dur"]>120
    prior=float(fy.mean())
    input_rows=np.r_[rows,selection]
    area_f=grouped_key(frozen,20)
    area=grouped_key(input_rows,20)
    state,_=grouped_rate(frozen["state"],fy,input_rows["state"],prior)
    local,support=grouped_rate(area_f,fy,area,state)
    historical_time,_=grouped_rate(area_f*72+(frozen["month"]-1)*6+frozen["hour"]//4,fy,
                                  area*72+(input_rows["month"]-1)*6+input_rows["hour"]//4,local)
    # Exact frozen spatiotemporal baseline used by the prior acceptance rule.
    base_sel=e.history.fields(selection,e.cut)["historical_p_duration"][:,-1]
    rng=np.random.default_rng(86173)
    sets={"ordinal_long":(o["p"][:,-1],o["selection_p"][:,-1],float(o["long_cut"]),True),
          "direct_long":(d["p"][:,-1],d["selection_p"][:,-1],float(d["long_cut"]),True),
          "frozen_spacetime":(d["base_p"][:,-1],base_sel,None,True),
          "logistic_long":(lp,lps,None,True),
          "state_history":(state[:len(y)],state[len(y):],None,True),
          "area_history":(local[:len(y)],local[len(y):],None,True),
          "area_month_hour_history":(historical_time[:len(y)],historical_time[len(y):],None,True),
          "global_prior":(np.full(len(y),prior),np.full(len(sy),prior),None,True),
          "all_long":(np.ones(len(y)),np.ones(len(sy)),0.,False),
          "random":(rng.uniform(size=len(y)),rng.uniform(size=len(sy)),1-prior,False)}
    cutoffs={name:(binary_threshold(sy,s,0.55) if t is None else t) for name,(_,s,t,_) in sets.items()}
    pc=quarter(rows["s"])
    month=rows["s"].astype("datetime64[s]").astype("datetime64[M]").astype(str)
    facts,slices,curves,calibration,uncertainty,gates=[],[],[],[],[],[]
    for q in ("2022Q4","2023Q1"):
        mask=pc==q
        actual=y[mask]
        scores={name:s[mask] for name,(s,_,_,_) in sets.items()}
        decisions={name:(s>=cutoffs[name]) for name,s in scores.items()}
        summary={}
        for name,(s,_,_,reliable) in sets.items():
            v=binary_metrics(actual,scores[name],decisions[name],reliable)
            duration=rows["dur"][mask]
            v["fp_short_le60"]=int(np.sum(decisions[name] & (duration<=60)))
            v["fp_middle_gt60_le120"]=int(np.sum(decisions[name] & (duration>60) & (duration<=120)))
            summary[name]=v
            facts.append({"period":q,"method":name,"threshold":cutoffs[name],**v})
            if reliable:
                score=s[mask]
                ids_bin=np.minimum(np.floor(score*10).astype(int),9)
                for bin_id in np.unique(ids_bin):
                    z=ids_bin==bin_id
                    calibration.append({"period":q,"method":name,"bin":bin_id,"n":int(z.sum()),"mean_score":score[z].mean(),
                                        "observed_fraction":actual[z].mean()})
            precision,recall,th=precision_recall_curve(actual,scores[name])
            for i in np.unique(np.linspace(0,len(precision)-1,min(2500,len(precision)),dtype=int)):
                curves.append({"period":q,"method":name,"recall":recall[i],"precision":precision[i],
                               "threshold":th[i] if i<len(th) else None,"prevalence":actual.mean()})
        assert abs(summary["all_long"]["f1"]-2*actual.mean()/(1+actual.mean()))<1e-12
        strong_keys=("direct_long","frozen_spacetime")
        long=summary["ordinal_long"]
        gates.append({"period":q,"precision_pass":long["precision"]>=.45,"recall_pass":long["recall"]>=.55,
                      "ap_gain":long["ap"]-max(summary[n]["ap"] for n in strong_keys),
                      "top20_gain":long["top20_coverage"]-max(summary[n]["top20_coverage"] for n in strong_keys),
                      "ap_gain_pass":long["ap"]-max(summary[n]["ap"] for n in strong_keys)>=.02,
                      "top20_gain_pass":long["top20_coverage"]-max(summary[n]["top20_coverage"] for n in strong_keys)>=.03})
        block=weekly_blocks(rows["s"][mask])
        count=int(block.max())+1
        ids=rng.integers(0,count,size=(220,count))
        draws=np.stack([np.bincount(r,minlength=count) for r in ids])
        pos=np.bincount(block,weights=actual,minlength=count)
        denom=draws@pos
        def statistics(name):
            predicted=decisions[name]
            hit=np.bincount(block,weights=actual*predicted,minlength=count)
            selected=np.bincount(block,weights=predicted,minlength=count)
            top=top_pick(scores[name],.2)
            budget=np.bincount(block,weights=actual*top,minlength=count)
            return {"ap":ap_boot(actual,scores[name],block,draws),
                    "f1":2*(draws@hit)/(draws@selected+denom),
                    "top20_coverage":(draws@budget)/denom}
        current=statistics("ordinal_long")
        for name in ("all_long","frozen_spacetime","direct_long","logistic_long","area_history","area_month_hour_history"):
            b=statistics(name)
            for metric, values in current.items():
                lo,hi=np.quantile(values-b[metric],[.025,.975])
                uncertainty.append({"period":q,"reference":name,"metric":metric,"estimate":long[metric]-summary[name][metric],
                                    "low":lo,"high":hi,"weeks":count})
        for dim,values in (("source",rows["src"][mask]),("state",np.array([e.states.get(i,"unknown") for i in rows["state"][mask]])),
                           ("month",month[mask]),("four_hour",rows["hour"][mask]//4*4),
                           ("area_history_support",np.select([support[:len(y)][mask]<30,support[:len(y)][mask]<200],["<30","30–199"],default="200+"))):
            for val in np.unique(values):
                z=values==val
                this=actual[z]
                p=decisions["ordinal_long"][z]
                t=int(this[p].sum())
                slices.append({"period":q,"dimension":dim,"value":val,"n":int(z.sum()),"long_n":int(this.sum()),
                               "long_prevalence":this.mean(),"ordinal_precision":t/max(1,p.sum()),
                               "ordinal_recall":t/max(1,this.sum()),"small":z.sum()<200 or this.sum()<30})
    for name,value in (("long_baselines",facts),("long_subgroups",slices),("long_pr",curves),("long_calibration",calibration),
                       ("long_week_bootstrap",uncertainty),("long_acceptance_gates",gates)):
        table(name+".csv",value)
