"""Restore the model runtime assets from the Git LFS Windows bundle."""
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from zipfile import ZipFile

PLATFORM = Path(__file__).resolve().parents[1]
BUNDLE = PLATFORM / "traffic-accident-platform-windows.zip"
RUNTIME_DIRS = {"replication", "scenario_models"}
REQUIRED = (
    "replication/release.json",
    "replication/Analysis/model_optimization/datasets/cohort.npy",
    "scenario_models/best_duration_model/artifacts/model.cbm",
    "scenario_models/best_duration_model/data/history.sqlite",
)

with ZipFile(BUNDLE, metadata_encoding="gbk") as bundle:
    assets = {}
    for entry in bundle.infolist():
        parts = PurePosixPath(entry.filename).parts
        if len(parts) < 3 or parts[1] not in RUNTIME_DIRS or entry.is_dir():
            continue
        if "__pycache__" in parts or parts[-1].endswith(".pyc"):
            continue
        if any(part == ".." or ":" in part or "\\" in part for part in parts[1:]):
            raise ValueError(f"Invalid archive path: {entry.filename}")
        relative = "/".join(parts[1:])
        if relative in assets:
            raise ValueError(f"Duplicate archive path: {relative}")
        assets[relative] = entry

    missing = set(REQUIRED) - assets.keys()
    if missing:
        raise ValueError(f"Missing runtime assets: {', '.join(sorted(missing))}")

    for relative, entry in assets.items():
        destination = PLATFORM / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        with bundle.open(entry) as source, destination.open("wb") as output:
            copyfileobj(source, output)

print(f"Extracted {len(assets)} runtime assets")
