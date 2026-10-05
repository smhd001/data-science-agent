import numpy as np, pandas as pd
from ml_project.evaluation import splits, checks

frame = pd.DataFrame({"t": np.arange(100) % 37 + np.arange(100) * 0.001, "g": np.arange(100) % 10,
                      "y": np.r_[np.zeros(80), np.ones(20)]})

def test_rolling_trains_on_the_past_only():
    proto = {"split": {"kind": "rolling", "key": "t", "n_folds": 3, "holdout_fraction": 0.3, "gap": 5}}
    pairs = splits.make(proto, frame)
    assert len(pairs) == 3 and checks.split_integrity(proto, frame, pairs)[0]
    order = frame["t"].rank(method="first").to_numpy()
    for tr, va in pairs:
        assert order[tr].max() + 5 < order[va].min() + 1          # the gap rows before each block are dropped

def test_stratified_keeps_class_shares():
    pairs = splits.make({"split": {"kind": "stratified", "n_folds": 5}}, frame, "y")
    assert all(frame["y"][va].mean() == 0.2 for _, va in pairs)
    assert (splits.fold_ids(pairs, len(frame)) >= 0).all()

def test_group_and_time_integrity():
    for proto in ({"split": {"kind": "group", "key": "g", "n_folds": 5}}, {"split": {"kind": "time", "key": "t"}}):
        assert checks.split_integrity(proto, frame, splits.make(proto, frame))[0]

def halves(train, target, **_):                                   # a contest's own split function
    first = np.arange(len(train)) < len(train) // 2
    return [(first, ~first)]

def test_named_split_function():
    pairs = splits.make({"split": {"fn": "test_splits.halves"}}, frame, "y")
    assert len(pairs) == 1 and pairs[0][1].sum() == 50
