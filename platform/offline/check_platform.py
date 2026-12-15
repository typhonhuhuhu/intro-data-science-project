"""Smoke tests through loopback while the server disallows all external networking."""
import json,urllib.request,urllib.error,time,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
URL="http://127.0.0.1:8010"
results=[]
def request(path,body=None):
    req=urllib.request.Request(URL+path,data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=120) as response:
        raw=response.read()
        return json.loads(raw) if "json" in response.headers.get("Content-Type","") else raw.decode()
def record(name,fn):
    start=time.perf_counter();fn();results.append(dict(check=name,status="passed",seconds=round(time.perf_counter()-start,3)))
def pages():
    for route in ["overview","explorer","historical","ranking","simulation","predict","research"]:
        text=request("/"+route);assert "US Traffic Accident Analytics" in text
    for asset in re.findall(r'(?:src|href)="(/assets/[^"]+)"',text):assert request(asset)
def spatial():
    manifest=request("/api/spatial/manifest")
    assert len(request("/api/spatial/states")["features"])>40
    for layer in ["grid20"]+[w["id"] for w in manifest["windows"]]:
        assert request("/api/spatial/grids?layer="+layer)
def historical():
    out=request("/api/historical-reconstructed",dict(state="CA",month="2023-03",day_type="weekday",hour_start=16))
    assert out["ok"] and out["data"]
def rankings():
    assert len(request("/api/replication/ranking",dict(period="2023Q1",budget=.1,state="ALL"))["rows"])==4
def queues():
    assert len(request("/api/replication/queue",dict(period="2023Q1",service_minutes=15,reviewers=1,deadline_minutes=30))["rows"])==24
def replay():
    item=request("/api/replication/catalog")[0]
    r=request("/api/replication/replay",{"ids":[item["id"]]})
    assert r[0]["historical_id"]==item["id"] and "severity" not in r[0]
    assert request("/api/replication/observed",{"ids":[item["id"]]})[0]["historical_id"]==item["id"]
def scenario():
    sample=request("/api/scenario/v1/metadata")["sample"]
    sample["compare_2_4"]=True
    out=request("/api/scenario/v1/predict",sample)
    assert out["duration"]["predicted_band"]=="short"
    assert out["severity"]["decision"]==2
    expected=[.26582491397857666,.2929534316062927,.4412216544151306]
    assert all(abs(x-y)<1e-6 for x,y in zip(expected,out["duration"]["raw_scores"]))
    sample["severity"]=4
    try:request("/api/scenario/v1/predict",sample)
    except urllib.error.HTTPError as e:assert e.code==422
    else:raise AssertionError("Label injection accepted")
for name,fn in [("seven routes and local assets",pages),("states and all grids",spatial),("historical query",historical),
    ("ranking",rankings),("eight queue strategies",queues),("replay and separate observed",replay),("both scenario models and validation",scenario)]:
    record(name,fn)
report=dict(status="passed",base_url=URL,root_name=ROOT.name,
    note="Server started with external socket and DNS access denied",checks=results)
(ROOT/"offline-test-results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
print(json.dumps(report,ensure_ascii=False,indent=2))
