"""Protocols are versioned files; identity is the content hash."""
import hashlib
from pathlib import Path
import yaml

DIR = Path(__file__).parent / "protocols"

def path(pid: str) -> Path:
    return DIR / f"{pid}.yaml"

def load(pid: str) -> dict:
    p = yaml.safe_load(path(pid).read_text())
    p["hash"] = hashlib.sha256(path(pid).read_bytes()).hexdigest()[:12]
    return p

def better(proto: dict, a: float, b: float) -> bool:
    """Is score a better than score b under this protocol?"""
    return a < b if proto["direction"] == "minimize" else a > b
