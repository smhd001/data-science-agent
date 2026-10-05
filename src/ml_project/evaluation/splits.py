"""Split generators. make() returns one (train_mask, valid_mask) pair of boolean arrays per fold.

    split: {kind: random, n_folds: 5, seed: 0}
    split: {kind: stratified, n_folds: 5, seed: 0}             # stratified on the target
    split: {kind: group, key: customer_id, n_folds: 5}
    split: {kind: time, key: date, holdout_fraction: 0.2}     # one holdout: the latest rows
    split: {kind: rolling, key: date, n_folds: 4, holdout_fraction: 0.4, gap: 0}
                                                              # the latest 40% in 4 blocks, each trained on earlier
                                                              # rows only, `gap` rows dropped before each block
    split: {fn: mypkg.evaluation.custom.my_split, ...}        # fn(train, target, **params) -> [(train_mask, valid_mask)]
"""
import importlib
import numpy as np
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold

def make(proto: dict, train, target: str | None = None) -> list:
    s = dict(proto["split"]); n = len(train); idx = np.arange(n)
    if s.get("fn"):
        mod, name = s.pop("fn").rsplit(".", 1)
        return [(np.asarray(tr, bool), np.asarray(va, bool))
                for tr, va in getattr(importlib.import_module(mod), name)(train, target, **s)]

    def pair(valid_rows, train_rows=None):
        va = np.zeros(n, bool); va[valid_rows] = True
        if train_rows is None: return ~va, va
        tr = np.zeros(n, bool); tr[train_rows] = True
        return tr, va

    kind = s["kind"]
    if kind == "time":
        order = np.argsort(train[s["key"]].to_numpy(), kind="stable")
        return [pair(order[int(n * (1 - s.get("holdout_fraction", 0.2))):])]
    if kind == "rolling":
        order = np.argsort(train[s["key"]].to_numpy(), kind="stable"); gap = int(s.get("gap", 0))
        bounds = np.linspace(int(n * (1 - s.get("holdout_fraction", 0.4))), n, s.get("n_folds", 4) + 1).astype(int)
        return [pair(order[a:b], order[:max(0, a - gap)]) for a, b in zip(bounds, bounds[1:])]
    if kind == "random":
        folds = KFold(s.get("n_folds", 5), shuffle=True, random_state=s.get("seed", 0)).split(idx)
    elif kind == "stratified":
        folds = StratifiedKFold(s.get("n_folds", 5), shuffle=True, random_state=s.get("seed", 0)).split(idx, train[target])
    elif kind == "group":
        folds = GroupKFold(s.get("n_folds", 5)).split(idx, groups=train[s["key"]])
    else:
        raise ValueError(f"unknown split kind {kind!r}")
    return [pair(va) for _, va in folds]

def fold_ids(pairs, n: int) -> np.ndarray:
    """One fold id per row; -1 means the row is never validated."""
    f = np.full(n, -1)
    for k, (_, va) in enumerate(pairs): f[va] = k
    return f
