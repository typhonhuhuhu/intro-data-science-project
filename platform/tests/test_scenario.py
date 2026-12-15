"""Live regression against unchanged classifiers, input validation and archived scores."""
import copy,json,os,urllib.request,urllib.error,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
URL=os.environ.get("TRAFFIC_TEST_URL","http://127.0.0.1:8002")
SAMPLE=json.loads((ROOT/"docs/07-情景预测/scenario.request.json").read_text())
def call(path,p):
    req=urllib.request.Request(URL+"/api/scenario/v1/"+path,data=json.dumps(p).encode(),headers={"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(req,timeout=90) as r:return r.status,json.load(r)
    except urllib.error.HTTPError as e:return e.code,json.load(e)
class Tests(unittest.TestCase):
    def test_real_duration_and_optional_severity(self):
        p=copy.deepcopy(SAMPLE);code,r=call("predict",p)
        self.assertEqual(code,200);self.assertEqual(r["duration"]["predicted_band"],"short")
        self.assertEqual(r["severity"]["status"],"unavailable")
        self.assertEqual(r["duration"]["class_order"],["short","middle","long"])
        for v,expected in zip(r["duration"]["raw_scores"],[.26582491397857666,.2929534316062927,.4412216544151306]):self.assertAlmostEqual(v,expected,6)
        p["compare_2_4"]=True
        _,both=call("predict",p)
        self.assertEqual(r["duration"],both["duration"])
        self.assertEqual(both["severity"]["class_order"],[2,4])
        self.assertEqual(both["severity"]["decision"],2)
    def test_labels_and_nested_fields_rejected(self):
        for k in ["severity","duration_min","end_time","accident_id","description"]:
            self.assertEqual(call("predict",{**SAMPLE,k:4})[0],422)
        p=copy.deepcopy(SAMPLE);p["weather"]["severity"]=4
        self.assertEqual(call("predict",p)[0],422)
        p=copy.deepcopy(SAMPLE);p["facilities"]["severity"]=True
        self.assertEqual(call("predict",p)[0],422)
        p=copy.deepcopy(SAMPLE);p["facilities"]["junction"]=1
        self.assertEqual(call("predict",p)[0],422)
    def test_ranges_and_location(self):
        for field,value in [("latitude",100),("longitude",200),("state","NY"),("zipcode","hello")]:
            self.assertEqual(call("validate",{**SAMPLE,field:value})[0],422)
        for field,value in [("humidity_pct",101),("pressure_hpa",0),("wind_speed_kmh",-1)]:
            p=copy.deepcopy(SAMPLE);p["weather"][field]=value
            self.assertEqual(call("validate",p)[0],422)
        _,valid=call("validate",SAMPLE)
        self.assertEqual(valid["normalized_input"]["state"],"CA")
        self.assertEqual(valid["normalized_input"]["start_utc"],"2022-09-08T16:47:21+00:00")
    def test_weather_and_dst(self):
        for time in ["2022-09-08T09:48:00-07:00","2022-09-08T09:16:00-07:00"]:
            p=copy.deepcopy(SAMPLE);p["weather"]["observed_at"]=time
            self.assertEqual(call("validate",p)[0],422)
        p={**SAMPLE,"weather":None,"start_local":"2022-03-13T02:30:00","timezone":"America/New_York"}
        self.assertEqual(call("validate",p)[0],422)
        p["start_local"]="2022-11-06T01:30:00"
        self.assertEqual(call("validate",p)[0],422)
        p["utc_offset"]="-04:00"
        self.assertEqual(call("validate",p)[0],200)
        p["utc_offset"]="-03:00"
        self.assertEqual(call("validate",p)[0],422)
    def test_missing_and_future(self):
        p={**SAMPLE,"weather":None,"facilities":{}}
        a=call("predict",p);b=call("predict",p)
        self.assertEqual(a[0],200);self.assertEqual(a[1]["duration"],b[1]["duration"])
        self.assertTrue(a[1]["warnings"])
        p["start_local"]="2026-12-15T12:00:00"
        self.assertEqual(call("predict",p)[0],422)
    def test_severity_archived_feature_parity(self):
        import numpy as np
        root=ROOT/"replication/Analysis/model_optimization"
        levels=json.loads((root/"datasets/levels.json").read_text())
        inv={k:{v:x for x,v in d.items()} for k,d in levels.items()}
        rows=np.load(root/"datasets/cohort.npy",mmap_mode="r")
        scores=np.load(root/"experiments/severity-r01-history20-confirmation/predictions.npz")
        candidates=rows[scores["idx"]]
        i=int(np.flatnonzero((candidates["state"]==levels["state"]["CA"])&(candidates["weather_missing"]==0)&(candidates["night"]>=0))[0])
        r=candidates[i];utc=str(np.datetime64(int(r["s"]),"s"))+"+00:00"
        p=dict(latitude=float(r["lat"]),longitude=float(r["lng"]),state="CA",timezone="America/Los_Angeles",
            start_local=str(np.datetime64(int(r["local"]),"s")),compare_2_4=True,
            road_class=inv["road"][int(r["road"])],daylight="Night" if r["night"] else "Day",
            facilities={k:None if r[k]<0 else bool(r[k]) for k in ["amenity","bump","crossing","give_way","junction","no_exit","railway","roundabout","station","stop","traffic_calming","traffic_signal"]},
            weather=dict(observed_at=utc,**{k:float(r[k]) for k in ["temperature_c","humidity_pct","pressure_hpa","visibility_km","wind_speed_kmh"]},
                wind_direction=inv["wind_direction"][int(r["wind_direction"])],weather_condition=inv["weather_condition"][int(r["weather_condition"])]))
        code,out=call("predict",p);self.assertEqual(code,200)
        self.assertAlmostEqual(out["severity"]["grade4_score"],float(scores["p"][i,-1]),6)
if __name__=="__main__":unittest.main(verbosity=2)
