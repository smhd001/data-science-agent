"""Split generators. Returns one fold id per training row; -1 means 'always train'."""
import numpy as np
from sklearn.model_selection import KFold, GroupKFold

def make(proto: dict, train) -> np.ndarray:
    s = proto["split"]; n = len(train); folds = np.full(n, -1)
    if s["kind"] == "time":
        order = np.argsort(train[s["key"]].to_numpy(), kind="stable")
        folds[order[int(n * (1 - s.get("holdout_fraction", 0.2))):]] = 0
    elif s["kind"] == "random":
        for k, (_, va) in enumerate(KFold(s.get("n_folds", 5), shuffle=True, random_state=s.get("seed", 0)).split(train)):
            folds[va] = k
    elif s["kind"] == "group":
        for k, (_, va) in enumerate(GroupKFold(s.get("n_folds", 5)).split(train, groups=train[s["key"]])):
            folds[va] = k
    else:
        raise ValueError(f"unknown split kind {s['kind']!r}")
    return folds
