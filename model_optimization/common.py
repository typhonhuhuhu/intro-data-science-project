from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Analysis" / "model_optimization"
CONFIG = OUT / "config"
DATA = OUT / "datasets"
TABLES = OUT / "tables"
CHECK = OUT / "checkpoints"
EXPERIMENTS = OUT / "experiments"
MODELS = OUT / "models"
RAW = ROOT / "US_Accidents_March23.csv"
CLEAN = ROOT / "Data_Preparation" / "03_Cleaned_Data.csv"
OLD_AUDIT = ROOT / "Analysis" / "data_pipeline_audit" / "tables"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(path, rows):
    import pandas as pd

    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, encoding="utf-8-sig", index=False)
    return path


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def event(event_type, **fields):
    path = OUT / "decision_log.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"utc": now(), "event": event_type, **fields}, ensure_ascii=False) + "\n")


def versions():
    result = {}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "catboost",
                 "psutil", "tzdata", "matplotlib", "joblib"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "unavailable"
    return result


def freeze():
    files = sorted(CONFIG.glob("*.json"))
    fingerprints = {path.name: digest(path) for path in files if path.name != "freeze.json"}
    path = CONFIG / "freeze.json"
    if path.exists():
        if read(path)["sha256"] != fingerprints:
            raise RuntimeError("Frozen protocol or acceptance criteria changed")
        return
    write(path, {"utc": now(), "sha256": fingerprints})


def revision():
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True)
    return {"git_head": result.stdout.strip(), "files": {
        path.name: digest(path) for path in sorted(Path(__file__).parent.glob("*.py"))
    }}


def lock():
    # Kernel-level file locks are released when a run is interrupted.
    CHECK.mkdir(parents=True, exist_ok=True)
    stream = (CHECK / "writer.lock").open("a+b")
    stream.write(b"\0") if stream.tell() == 0 else None
    stream.flush()
    stream.seek(0)
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return stream


def initialize():
    protocol = read(CONFIG / "protocol.json")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(protocol["threads"])
    vendor = ROOT / "Analysis" / "model123_vendor"
    if vendor.is_dir():
        import sys
        sys.path.append(str(vendor))
    return protocol


def resource_snapshot():
    import psutil
    import sys
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage(str(ROOT))
    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.free,utilization.gpu", "--format=csv,noheader"],
            text=True, capture_output=True, timeout=5
        ).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        gpu = ""
    return {"utc": now(), "python": sys.version, "available_ram": mem.available, "ram": mem.total,
            "disk_free": disk.free, "logical_cpus": os.cpu_count(), "cpu_percent": psutil.cpu_percent(interval=0.3),
            "gpu": gpu or "unavailable", "dependencies": versions()}


def timer():
    import psutil
    process = psutil.Process()
    return time.perf_counter(), time.process_time(), process


def elapsed(start):
    wall, cpu, process = start
    memory = process.memory_info()
    return {"seconds": time.perf_counter() - wall, "cpu_seconds": time.process_time() - cpu,
            "rss_bytes": memory.rss, "process_peak_rss_bytes": getattr(memory, "peak_wset", memory.rss)}
