"""Tested metric building blocks. The contest metric is a composition, declared in the protocol:

    metric: {blocks: [mape, wmape], combine: mean, clip: [120, 2000]}
"""
import numpy as np
from sklearn.metrics import roc_auc_score, log_loss, f1_score

def mae(y, p):   return float(np.mean(np.abs(p - y)))
def rmse(y, p):  return float(np.sqrt(np.mean((p - y) ** 2)))
def mape(y, p):  return float(np.mean(np.abs(p - y) / np.abs(y)))
def wmape(y, p): return float(np.sum(np.abs(p - y)) / np.sum(np.abs(y)))
def auc(y, p):   return float(roc_auc_score(y, p))
def logloss(y, p): return float(log_loss(y, np.clip(p, 1e-15, 1 - 1e-15)))
def f1(y, p):    return float(f1_score(y, (p >= 0.5).astype(int)))
BLOCKS = {f.__name__: f for f in (mae, rmse, mape, wmape, auc, logloss, f1)}

def score(spec: dict, y, p) -> tuple[float, dict]:
    y, p = np.asarray(y, float), np.asarray(p, float)
    if spec.get("clip"):
        lo, hi = spec["clip"]; y, p = np.clip(y, lo, hi), np.clip(p, lo, hi)
    parts = {b: BLOCKS[b](y, p) for b in spec["blocks"]}
    vals = list(parts.values())
    combined = {"mean": np.mean, "sum": np.sum, "first": lambda v: v[0]}[spec.get("combine", "mean")](vals)
    return float(combined), parts
