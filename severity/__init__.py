"""Severity research commands and compatibility for saved model class names."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = Path(__file__).resolve().parent

def source_path(name):
    path = Path(name)
    if path.exists():
        return path
    if path.name.startswith('severity_') and path.suffix=='.py':
        return PACKAGE/'model.py'
    return path


def historical_sha256(path):
    """Verify archived training source separately from current relocated source."""
    path = Path(path)
    archived = ROOT/'Analysis/code_layout_20261209'/path.name
    target = archived if path.suffix=='.py' and archived.exists() else source_path(path)
    return hashlib.sha256(target.read_bytes()).hexdigest()


# Register the original class/module identities before joblib loads old models.
from severity import model
