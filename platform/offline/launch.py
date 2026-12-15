"""Isolated local runtime entry point. Does not load user/site .pth configuration."""
from pathlib import Path
import sys,os,runpy,argparse,socket,ipaddress,json
ROOT=Path(__file__).resolve().parents[1]
RUNTIME=ROOT/"runtime/python"
sys.dont_write_bytecode=True
sys.path[:]=[str(RUNTIME/"Lib"),str(RUNTIME/"DLLs"),str(RUNTIME),
    str(ROOT/"vendor"),str(ROOT/"ml_vendor"),str(RUNTIME/"Lib/site-packages"),
    str(ROOT/"backend"),str(ROOT/"replication")]
parser=argparse.ArgumentParser()
parser.add_argument("--port",type=int,default=8010)
parser.add_argument("--check",action="store_true")
parser.add_argument("--deny-external",action="store_true")
args=parser.parse_args()
os.environ.pop("TRAFFIC_RESEARCH_ROOT",None)
os.environ["TRAFFIC_PORT"]=str(args.port)
os.environ["OMP_NUM_THREADS"]="2"
os.environ["OPENBLAS_NUM_THREADS"]="2"
if args.deny_external:
    real=socket.socket.connect
    dns=socket.getaddrinfo
    def local_dns(host,*a,**kw):
        try:allowed=ipaddress.ip_address(host).is_loopback
        except ValueError:allowed=host=="localhost"
        if not allowed:raise OSError("External DNS disabled for offline verification")
        return dns(host,*a,**kw)
    socket.getaddrinfo=local_dns
    def local_connect(self,address):
        if isinstance(address,tuple):
            host=address[0]
            try:allowed=ipaddress.ip_address(host).is_loopback
            except ValueError:allowed=host=="localhost"
            if not allowed:raise OSError("External network disabled for offline verification")
        return real(self,address)
    socket.socket.connect=local_connect
if args.check:
    import numpy,pandas,fastapi,uvicorn,catboost,lightgbm,sklearn,pyproj
    required=["frontend/dist/index.html","data/states.json","replication/release.json",
        "replication/Analysis/model_optimization/datasets/cohort.npy",
        "scenario_models/best_duration_model/data/history.sqlite"]
    for file in required:
        if not (ROOT/file).is_file():raise RuntimeError("Missing "+file)
    modules=[v for v in sys.modules.values() if getattr(v,"__file__",None)]
    external=[]
    for m in modules:
        p=Path(m.__file__).resolve()
        if p.is_absolute() and not p.is_relative_to(ROOT):external.append(str(p))
    if external:raise RuntimeError("External Python dependencies detected: "+repr(external[:10]))
    if args.deny_external:
        try:socket.create_connection(("example.com",443),timeout=.1)
        except OSError:pass
        else:raise RuntimeError("External network guard failed")
    print(json.dumps({"status":"ok","python":str(Path(sys.executable).relative_to(ROOT)),
        "loaded_modules":len(modules),"external_modules":external,"network_disabled":args.deny_external}))
else:
    runpy.run_path(str(ROOT/"backend/app.py"),run_name="__main__")
