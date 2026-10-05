"""Protocol validity: can a classifier tell validation rows from test rows, feature by feature?

Compares the protocol's holdout with a random holdout of the same size, and measures how strongly
the target depends on the most shifted features. Run by `research.py run`; prints JSON.
"""
import json, sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score

def _separability(a, b, col):
    x = pd.concat([a[[col]], b[[col]]], ignore_index=True)
    if not pd.api.types.is_numeric_dtype(x[col]):
        x[col] = x[col].astype("category").cat.codes.replace(-1, np.nan)
    y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    p = cross_val_predict(HistGradientBoostingClassifier(max_iter=60), x, y, cv=3, method="predict_proba")[:, 1]
    return round(float(roc_auc_score(y, p)), 3)

def check(proto, train, test, target, id_col, max_rows=20000, seed=0):
    from ..evaluation import splits
    val = train[splits.make(proto, train, target)[-1][1]]       # the last fold's validation rows (the latest, for time)
    rand = train.sample(n=len(val), random_state=seed)
    cap = lambda d: d.sample(n=min(len(d), max_rows), random_state=seed)
    val, rand, tst = cap(val), cap(rand), cap(test)
    key = proto.get("split_key")
    feats = {}
    for c in [c for c in test.columns if c not in (id_col, target)]:
        f = {"protocol": _separability(val, tst, c), "random": _separability(rand, tst, c)}
        if pd.api.types.is_numeric_dtype(train[c]) and pd.api.types.is_numeric_dtype(train[target]):
            f["target_rho"] = round(float(pd.Series(train[target].to_numpy()).corr(
                pd.Series(train[c].to_numpy()), method="spearman")), 2)
        feats[c] = f
    findings = []
    for c, f in feats.items():
        if c != key and f["protocol"] >= 0.9 and f["random"] >= 0.9:
            findings.append({"axis": "data", "feature": c,
                             "text": f"Drop or re-encode `{c}`? It separates validation from test under every holdout."})
        if max(f["protocol"], f["random"]) >= 0.75 and abs(f.get("target_rho", 0) or 0) >= 0.3:
            findings.append({"axis": "target/loss", "feature": c,
                             "text": f"Does accounting for the shift in `{c}` help? The target depends on it (rho {f['target_rho']})."})
    return {"features": feats, "findings": findings}

if __name__ == "__main__":
    from hydra import initialize, compose
    from ..evaluation import protocol
    from ..data import loading
    with initialize(version_base=None, config_path="../../../configs"):
        cfg = compose("config", overrides=sys.argv[1:])
    proto = protocol.load(cfg.protocol)
    train, test = loading.load(cfg.data)
    print(json.dumps(check(proto, train, test, cfg.data.target, cfg.data.id)))
