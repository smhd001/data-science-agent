"""Progress and checkpoints for long runs, in the run's folder ($RESEARCH_RUN_DIR).

progress(done, total) rewrites progress.json, from which `research.py status` and `wait` show progress and an ETA.
save(name, ...) keeps a finished step's arrays; after `research.py run --resume R-...` the run starts again in the
same folder with RESEARCH_RESUME=1, and load(name) returns what an earlier attempt saved (None for a fresh run), so
the code skips that step. Save only what a step produces, under a name that identifies the step (e.g. "fold2").
Seed each step from its own index (e.g. seed + step), not from random state the earlier steps leave behind: a resumed
attempt skips those steps and should still draw what an uninterrupted run would.
"""
import json, os
from pathlib import Path
import numpy as np

def _dir() -> Path:
    return Path(os.environ["RESEARCH_RUN_DIR"])

def progress(done: int, total: int, unit: str = "fold"):
    tmp = _dir() / "progress.json.tmp"
    tmp.write_text(json.dumps({"done": done, "total": total, "unit": unit})); tmp.replace(_dir() / "progress.json")

def save(name: str, **arrays):
    d = _dir() / "checkpoint"; d.mkdir(exist_ok=True)
    np.savez(d / f"{name}.tmp.npz", **arrays); (d / f"{name}.tmp.npz").replace(d / f"{name}.npz")

def load(name: str):
    f = _dir() / "checkpoint" / f"{name}.npz"
    if os.environ.get("RESEARCH_RESUME") != "1" or not f.exists(): return None
    with np.load(f, allow_pickle=False) as z: return {k: z[k] for k in z.files}
