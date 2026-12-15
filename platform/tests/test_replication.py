"""Independent evidence checks and live API regression for the new experiment."""
import sys
import json
import hashlib
import unittest
import urllib.request
import urllib.error
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parents[1]
ROOT=BASE/"replication"
sys.path.insert(0,str(BASE/"vendor"))
sys.path.append(str(BASE/"ml_vendor"))
sys.path.insert(0,str(ROOT))
from model_optimization.metrics import queue_finish
sys.path.insert(0,str(BASE/"backend"))
from replication_api import replay as direct_replay

def read(name):return json.loads((ROOT/(name+".json")).read_text(encoding="utf-8"))
def request(action,p=None):
    req=urllib.request.Request("http://127.0.0.1:8002/api/replication/"+action,
        data=json.dumps(p).encode() if p is not None else None,headers={"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(req) as r:return r.status,json.load(r)
    except urllib.error.HTTPError as e:return e.code,json.load(e)

class Replication(unittest.TestCase):
    def test_original_code_unchanged(self):
        for name in ("model_optimization","final_model_review"):
            for path in (ROOT/name).glob("*.py"):
                original=BASE/"upstream/intro-data-science-project"/name/path.name
                self.assertEqual(path.read_bytes(),original.read_bytes())

    def test_locked_before_confirmation(self):
        ev=read("evaluation");lock=read("selection_lock")
        # Role disjointness and boundaries are independently asserted by upstream Cohort.
        root=ROOT/"Analysis/model_optimization"
        roles=np.load(root/"datasets/roles/severity_confirmation.npz")
        table=np.load(root/"datasets/cohort.npy",mmap_mode="r")
        self.assertEqual(len(np.unique(np.concatenate([roles[k] for k in roles.files]))),sum(len(roles[k]) for k in roles.files))
        self.assertTrue((table["e"][roles["train"]]<1659312000).all())
        self.assertTrue((table["s"][roles["evaluation"]]>=1664582400).all())
        budget=json.loads((root/"training_budget.json").read_text())
        self.assertEqual(budget["successful_count"],11)
        start=next(f["start_utc"] for f in budget["fits"] if f["experiment_id"]==ev["experiment"]["experiment_id"])
        self.assertLessEqual(lock["locked_at"],start)

    def test_ranking_all_counts(self):
        ev=read("evaluation");root=ROOT/"Analysis/model_optimization"
        a=np.load(root/"experiments"/ev["experiment"]["experiment_id"]/"predictions.npz")
        table=np.load(root/"datasets/cohort.npy",mmap_mode="r")
        levels=json.loads((root/"datasets/levels.json").read_text())
        r=table[a["idx"]];q=np.where(r["s"]<1672531200,"2022Q4","2023Q1")
        for row in read("ranking"):
            self.assertLessEqual(row["hits"],row["reviewed"]);self.assertLessEqual(row["hits"],row["grade4_n"])
            self.assertAlmostEqual(row["coverage"],row["hits"]/row["grade4_n"])
            if row["policy"]!="model":continue
            mask=q==row["period"]
            if row["state"]!="ALL":mask&=r["state"]==levels["state"][row["state"]]
            y=a["truth"][mask];p=a["p"][mask,-1]
            self.assertEqual(row["hits"],int(y[np.argsort(-p,kind="stable")[:row["reviewed"]]].sum()))

    def test_queue_independent_reference(self):
        work=ROOT/"queue_work"
        dtype=np.dtype([(k,"<i4") for k in ("s","county","period","label")]+[(k,"<f8") for k in ("history","model","logistic")])
        with (work/"arrivals.bin").open("rb") as f:
            header=np.fromfile(f,dtype="<i4",count=2);r=np.fromfile(f,dtype=dtype)
        self.assertEqual(len(r),header[0])
        for policy in ("FIFO","model"):
            reference=queue_finish(r["s"],r["county"],np.zeros(len(r)) if policy=="FIFO" else r["model"],15)
            actual=np.fromfile(work/f"{policy}_15_1.bin",dtype="<i4")[3:]/60
            np.testing.assert_allclose(actual,reference)
        outcomes=read("queue")
        self.assertEqual(len(outcomes),720)
        for row in outcomes:
            self.assertLessEqual(row["timely_15"],row["timely_30"])
            self.assertLessEqual(row["timely_30"],row["timely_60"])
            self.assertLessEqual(row["timely_60"],row["n"])
            self.assertGreaterEqual(row["wait_mean"],row["service_minutes"])
            if row["policy"].startswith("random"):self.assertEqual(row["repeats"],100)

    def test_live_parameters(self):
        self.assertEqual(request("ranking",dict(period="2023Q1",budget=.1,state="ALL"))[0],200)
        self.assertEqual(request("ranking",dict(period="2023Q1",budget=.123,state="ALL"))[0],422)
        self.assertEqual(request("queue",dict(period="2023Q1",service_minutes=30,reviewers=1,deadline_minutes=15))[0],422)
        result=request("queue",dict(period="2023Q1",service_minutes=15,reviewers=1,deadline_minutes=30))
        self.assertEqual(result[0],200);self.assertEqual(len(result[1]["rows"]),24)

    def test_inference_matches_archived_and_labels_separate(self):
        catalog=read("catalog");observed=read("observed");ids=[int(k) for k in catalog]
        for item in catalog.values():
            self.assertEqual(set(item),{"display","features"})
            self.assertNotIn("severity",item["display"])
        batch=ids[:100]
        code,scores=request("replay",{"ids":batch});self.assertEqual(code,200)
        self.assertEqual(scores,direct_replay({"ids":batch}))
        for result in scores:
            truth=observed[str(result["historical_id"])]
            self.assertEqual(result["decision"],truth["decision"])
            self.assertNotIn("severity",result)
        self.assertEqual(request("replay",{"ids":batch,"severity":4})[0],422)
        self.assertEqual(request("replay",{"ids":[True]})[0],422)
        self.assertEqual(request("replay",{"ids":ids[:1]*101})[0],422)
        self.assertEqual(request("observed",{"ids":batch})[0],200)
        self.assertEqual(request("catalog")[1],[{"id":int(k),"display":v["display"]} for k,v in catalog.items()])

if __name__=="__main__":unittest.main(verbosity=2)
