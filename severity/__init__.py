"""Severity research commands and compatibility for saved model class names."""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = Path(__file__).resolve().parent

# Existing joblib models refer to these original top-level module names.
for directory in [PACKAGE/'experiments', PACKAGE/'core']:
    sys.path.insert(0,str(directory))


def source_path(name):
    path = Path(name)
    if path.exists():
        return path
    for directory in [PACKAGE/'core',PACKAGE/'experiments']:
        candidate = directory/path.name
        if candidate.exists():
            return candidate
    return path


def historical_sha256(path):
    """Verify archived training source separately from current relocated source."""
    path = Path(path)
    archived = ROOT/'Analysis/code_layout_20261209'/path.name
    target = archived if path.suffix=='.py' and archived.exists() else source_path(path)
    return hashlib.sha256(target.read_bytes()).hexdigest()
