"""Tested metric building blocks. A protocol composes them, or names its own function:

    metric: {blocks: [mape, wmape], combine: mean, clip: [120, 2000]}
    metric: {blocks: [balanced_accuracy]}
    metric: {blocks: [{pinball: 0.4}]}                     # a block with its parameter
    metric: {fn: mypkg.evaluation.custom.my_metric}         # fn(y, p) -> float, or (float, {part: value})

Regression blocks take 1-D y and p. Classification blocks take class indices y and a probability matrix p (n, K);
the CLI builds both from a run's oof.csv.
"""
import importlib
import numpy as np
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, f1_score, log_loss, r2_score,
                             roc_auc_score)

# regression: y, p are 1-D
def mae(y, p):   return float(np.mean(np.abs(p - y)))
def rmse(y, p):  return float(np.sqrt(np.mean((p - y) ** 2)))
def mape(y, p):  return float(np.mean(np.abs(p - y) / np.abs(y)))
def wmape(y, p): return float(np.sum(np.abs(p - y)) / np.sum(np.abs(y)))
def r2(y, p):    return float(r2_score(y, p))
def rmsle(y, p): return float(np.sqrt(np.mean((np.log1p(np.maximum(p, 0)) - np.log1p(y)) ** 2)))
def smape(y, p):
    d = np.abs(y) + np.abs(p)
    return float(np.mean(np.where(d == 0, 0.0, 2 * np.abs(p - y) / np.where(d == 0, 1, d))))
def pinball(y, p, alpha=0.5):
    e = y - p
    return float(np.mean(np.maximum(alpha * e, (alpha - 1) * e)))

# classification: y holds class indices, p is (n, K) probabilities (binary: K = 2)
def auc(y, p):      return float(roc_auc_score(y, p[:, 1]) if p.shape[1] == 2 else roc_auc_score(y, p, multi_class="ovr"))
def logloss(y, p):  return float(log_loss(y, np.clip(p, 1e-15, 1), labels=list(range(p.shape[1]))))
def f1(y, p):       return float(f1_score(y, (p[:, 1] >= 0.5).astype(int)) if p.shape[1] == 2
                                 else f1_score(y, p.argmax(1), average="macro", labels=list(range(p.shape[1]))))
def accuracy(y, p): return float(np.mean(p.argmax(1) == y))
def balanced_accuracy(y, p): return float(balanced_accuracy_score(y, p.argmax(1)))
def macro_f1(y, p): return float(f1_score(y, p.argmax(1), average="macro", labels=list(range(p.shape[1]))))
def qwk(y, p):      return float(cohen_kappa_score(y, p.argmax(1), weights="quadratic"))

REGRESSION = {f.__name__: f for f in (mae, rmse, mape, wmape, r2, rmsle, smape, pinball)}
CLASSIFICATION = {f.__name__: f for f in (auc, logloss, f1, accuracy, balanced_accuracy, macro_f1, qwk)}
BLOCKS = {**REGRESSION, **CLASSIFICATION}

def score(spec: dict, y, p) -> tuple[float, dict]:
    if spec.get("fn"):
        mod, name = spec["fn"].rsplit(".", 1)
        v = getattr(importlib.import_module(mod), name)(y, p)
        return (float(v[0]), dict(v[1])) if isinstance(v, tuple) else (float(v), {})
    y, p = np.asarray(y), np.asarray(p, float)
    if spec.get("clip"):
        lo, hi = spec["clip"]; y, p = np.clip(y.astype(float), lo, hi), np.clip(p, lo, hi)
    parts = {}
    for b in spec["blocks"]:
        name, arg = next(iter(b.items())) if isinstance(b, dict) else (b, None)
        parts[name if arg is None else f"{name}@{arg}"] = BLOCKS[name](y, p) if arg is None else BLOCKS[name](y, p, arg)
    vals = list(parts.values())
    combined = {"mean": np.mean, "sum": np.sum, "first": lambda v: v[0]}[spec.get("combine", "mean")](vals)
    return float(combined), parts
