import numpy as np
import pandas as pd

from model_optimization.features import grouped_key
from model_optimization.metrics import weekly_blocks
from .common import Evidence, grouped_rate, quarter, table

BUDGETS = (.01,.02,.05,.10,.15,.20,.30,.50)
HISTORY = ("state_history","area_history","area_time_history")


def paired_intervals(y, choices, t, k, rng, samples=500):
    block = weekly_blocks(t)
    n = int(block.max())+1
    labels = np.bincount(block,weights=y,minlength=n)
    sampled = rng.integers(0,n,size=(samples,n))
    denominator = labels[sampled].sum(axis=1)
    for name, pick in choices.items():
        if name == "model":
            continue
        base = np.bincount(block,weights=y*pick,minlength=n) if name!="random_expected" else labels*k/len(y)
        signal = np.bincount(block,weights=y*choices["model"],minlength=n)-base
        delta = signal[sampled].sum(axis=1)/np.maximum(denominator,1)
        lo,hi = np.quantile(delta,[.025,.975])
        yield {"reference":name,"point":signal.sum()/max(1,y.sum()),"low":lo,"high":hi,"week_blocks":n}


def random_nested(n, positive, ks, rng, size=300):
    result = {}
    remain = np.full(size, positive)
    hit = np.zeros(size,dtype=int)
    last = 0
    for k in ks:
        step = int(k) - last
        hits = rng.hypergeometric(remain, n-last-remain, step)
        result[k] = (hit+hits).copy()
        remain -= hits
        hit += hits
        last = k
    return result


def run(e=None):
    e = e or Evidence()
    _, model = e.prediction("severity","winner")
    _, baseline = e.prediction("severity","baseline")
    legacy, old, old_y = e.archive()
    ids = model["idx"]
    np.testing.assert_array_equal(ids,baseline["idx"])
    rows = e.t[ids]
    q = quarter(rows["s"])
    m = rows["s"].astype("datetime64[s]").astype("datetime64[M]").astype(str)
    y = model["truth"]
    scores = {"model":model["p"][:,-1],"retrained_logistic":baseline["p"][:,-1],"FIFO":-rows["s"],
              "area_time_history":model["base_p"][:,-1]}
    frozen = e.t[e.history_ids]
    frozen = frozen[(frozen["src"]==1)&np.isin(frozen["y"],[2,4])]
    truth = frozen["y"]==4
    for key, hist_key, now_key in (("state_history",frozen["state"],rows["state"]),
                                   ("area_history",grouped_key(frozen,20),grouped_key(rows,20))):
        scores[key], support = grouped_rate(hist_key,truth,now_key,truth.mean())
    support_groups = np.select([support==0,support<30,support<200],["zero","1–29","30–199"],default="200+")
    old_score = np.full(len(rows),np.nan)
    _, left, right = np.intersect1d(ids,legacy.base_row,return_indices=True)
    old_score[left] = old[right]
    np.testing.assert_array_equal(y[left],old_y[right])
    releases, intervals, small_groups, contributions, mc, same_hits, state_rows = [], [], [], [], [], [], []
    rng = np.random.default_rng(627124)
    for scope, eligible in (("full",np.ones(len(rows),bool)),("common",np.isfinite(old_score))):
        score = dict(scores)
        if scope=="common":
            score["original_logistic"] = old_score
        for period in ("2022Q4","2023Q1"):
            index = np.flatnonzero(eligible & (q==period))
            headline = {"scope":scope,"period":period}
            ordered = {name:np.argsort(-x[index],kind="stable") for name,x in score.items()}
            ny = y[index]
            n, total = len(index),int(ny.sum())
            cap = np.ceil(n*np.array(BUDGETS)).astype(int)
            random = random_nested(n,total,cap,rng)
            prev = dict.fromkeys((*ordered, "random_expected"), (0,0))
            for frac,k in zip(BUDGETS,cap,strict=True):
                k=int(k)
                picks = {name: np.zeros(n,dtype=bool) for name in ordered}
                for name, permutation in ordered.items():
                    picks[name][permutation[:k]]=True
                counts = {name:int(ny[pick].sum()) for name,pick in picks.items()}
                counts["random_expected"] = k*total/n
                strongest = max(HISTORY,key=lambda name: counts[name])
                for name,hits in counts.items():
                    last_k,last_hits = prev[name]
                    releases.append({**headline,"fraction":frac,"policy":name,"records":n,"grade4_n":total,"reviewed":k,
                                     "hits":hits,"precision":hits/k,"coverage":hits/total,"lift":hits/total/(k/n),
                                     "extra_vs_random":hits-counts["random_expected"],"extra_vs_best_history":hits-counts[strongest],
                                     "best_history":strongest,"extra_vs_original_logistic":hits-counts["original_logistic"] if scope=="common" else None,
                                     "reviews_per_hit":k/hits if hits else None,
                                     "marginal_reviews_per_added_hit": (k-last_k)/(hits-last_hits) if hits>last_hits else None})
                    prev[name]=k,hits
                sim = random[k]
                mc.append({**headline,"fraction":frac,"replicates":len(sim),"expected":counts["random_expected"],
                           "mean":sim.mean(),"mc_se":sim.std(ddof=1)/np.sqrt(len(sim)),
                           "p025":np.quantile(sim,.025),"p975":np.quantile(sim,.975)})
                for item in paired_intervals(ny,{**picks,"random_expected":None},rows["s"][index],k,rng):
                    intervals.append({**headline,"fraction":frac,**item,"count_difference":item["point"]*total})
                if frac==.10:
                    positive_ranks = np.flatnonzero(ny[ordered["model"]])+1
                    for name, hits in counts.items():
                        if name == "model":
                            continue
                        required = int(np.ceil(hits))
                        goal = int(positive_ranks[required-1]) if required else 0
                        same_hits.append({**headline,"reference":name,"reference_budget":k,
                                          "reference_hits":hits,"integer_hit_target":required,
                                          "model_k_for_same_hits":goal,"reviews_saved":k-goal})
                    names = rows["state"][index]
                    gain = ny*(picks["model"].astype(int)-picks[strongest].astype(int))
                    for value in np.unique(names):
                        mask = names==value
                        contributions.append({**headline,"state":e.states.get(value,"unknown"),"n":int(mask.sum()),
                                              "grade4":int(ny[mask].sum()),"extra_hits":int(gain[mask].sum()),
                                              "model_k":int(picks["model"][mask].sum()),"history_k":int(picks[strongest][mask].sum())})
            state_counts = pd.Series(rows["state"][index]).value_counts()
            large = np.array([state_counts[v]>=2000 for v in rows["state"][index]])
            for dim, vals in (
                ("month",m[index]),("state",np.array([e.states.get(v,"unknown") for v in rows["state"][index]])),
                ("state_size",np.where(large,"high_n_at_least_2000","low_n_under_2000")),("history_support",support_groups[index])):
                for value in np.unique(vals):
                    segment = index[vals==value]
                    n_here = len(segment)
                    n_pos = int(y[segment].sum())
                    k = int(np.ceil(n_here*.10))
                    for name, x in score.items():
                        order_here=segment[np.argsort(-x[segment],kind="stable")]
                        selected=order_here[:k]
                        hits=int(y[selected].sum())
                        small_groups.append({**headline,"dimension":dim,"value":value,"policy":name,"n":n_here,
                                             "positive_n":n_pos,"small":n_here<2000 or n_pos<30,"reviewed":k,"hits":hits,
                                             "coverage":hits/n_pos if n_pos else None,"precision":hits/k,
                                             "lift":hits/n_pos/(k/n_here) if n_pos else None})
                        if dim=="state" and n_here>=2000 and n_pos>=30:
                            for b in BUDGETS:
                                cap_here=int(np.ceil(n_here*b))
                                hit_here=int(y[order_here[:cap_here]].sum())
                                state_rows.append({**headline,"state":value,"policy":name,"fraction":b,"records":n_here,
                                                   "grade4_n":n_pos,"reviewed":cap_here,"hits":hit_here,"precision":hit_here/cap_here,
                                                   "coverage":hit_here/n_pos,"lift":hit_here/n_pos/(cap_here/n_here)})
                    if dim=="state" and n_here>=2000 and n_pos>=30:
                        for b in BUDGETS:
                            cap_here=int(np.ceil(n_here*b))
                            state_rows.append({**headline,"state":value,"policy":"random_expected","fraction":b,"records":n_here,
                                               "grade4_n":n_pos,"reviewed":cap_here,"hits":cap_here*n_pos/n_here,
                                               "precision":n_pos/n_here,"coverage":cap_here/n_here,"lift":1.0})
    for name,data in (("ranking_budget",releases),("ranking_intervals",intervals),("ranking_subgroups",small_groups),
                      ("ranking_state_contributions",contributions),("ranking_random",mc),("ranking_same_hits",same_hits),
                      ("ranking_region_budgets",state_rows)):
        table(name+".csv",data)
