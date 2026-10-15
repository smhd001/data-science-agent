"""Protocol validity: does the protocol's validation set differ from its training rows the way the test set differs
from the training data? Run by `research.py run` on first use of a protocol and data, or by `research.py validity`.
Prints JSON {"features", "summary", "findings"}; each finding has a stable key, an axis, a severity and a question.

Checks (columns that are nearly unique per row, and time columns, are never reported as broken features):
  separation   per column: can a classifier tell validation rows from test rows (protocol holdout vs a random one)?
  novelty      categorical/integer columns: share of rows whose value never occurs in their training rows,
               test (vs train) against validation (vs its fold's training rows)
  missingness  missing share in test vs train, and its change across the test window
  thinning     rows per time bin across the test window: does the test set thin out at its end?
  drift        target level (or class shares) across training time: earliest vs latest
  dependence   how strongly the target depends on a column that is shifted (Spearman, eta, Cramer's V)
  adversarial  one classifier on all columns: validation vs test (protocol holdout vs random holdout)
"""
import json, sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

def _frame(a, b, cols):
    x = pd.concat([a[cols], b[cols]], ignore_index=True)
    for c in cols:
        if not pd.api.types.is_numeric_dtype(x[c]): x[c] = x[c].astype("category").cat.codes.replace(-1, np.nan)
    return x, np.r_[np.zeros(len(a)), np.ones(len(b))]

def _separability(a, b, cols):
    x, y = _frame(a, b, cols)
    # missing cells as their own lowest value: a column with few values can be empty in a CV training fold, and
    # HGB's binning breaks on an empty column
    x = x.fillna(x.min() - 1).fillna(0)
    p = cross_val_predict(HistGradientBoostingClassifier(max_iter=60), x, y, cv=3, method="predict_proba")[:, 1]
    return round(float(roc_auc_score(y, p)), 3)

def _days(s):
    """A sortable time axis in days, or None: numbers, YYYYMMDD integers, or date strings."""
    if pd.api.types.is_numeric_dtype(s):
        v = s.dropna()
        if len(v) and v.between(19000101, 21001231).all() and (v % 1 == 0).all():
            t = pd.to_datetime(s.astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
            if t.notna().mean() > 0.99: return (t - pd.Timestamp("1970-01-01")).dt.total_seconds() / 86400
        return s.astype(float)
    t = pd.to_datetime(s, errors="coerce")
    return (t - pd.Timestamp("1970-01-01")).dt.total_seconds() / 86400 if t.notna().mean() > 0.9 else None

def _novel(rows, ref):
    rows = rows.dropna()
    return float((~rows.isin(set(ref.dropna()))).mean()) if len(rows) else 0.0

def _dependence(x, target, classification):
    """Strength in [0, 1] of the target's dependence on column x."""
    ok = x.notna() & target.notna(); x, target = x[ok], target[ok]
    if len(x) < 50: return 0.0
    if classification:                                  # Cramer's V on binned x
        xb = pd.qcut(x, 10, duplicates="drop").astype(str) if pd.api.types.is_numeric_dtype(x) else x.astype(str)
        top = xb.value_counts().index[:20]; xb = xb.where(xb.isin(top), "other")
        tab = pd.crosstab(xb, target.astype(str)).to_numpy(float)
        if min(tab.shape) < 2: return 0.0
        exp = tab.sum(1, keepdims=True) * tab.sum(0, keepdims=True) / tab.sum()
        return float(np.sqrt(((tab - exp) ** 2 / exp).sum() / tab.sum() / (min(tab.shape) - 1)))
    r = target.rank()
    if pd.api.types.is_numeric_dtype(x): return abs(float(x.rank().corr(r)))
    g = r.groupby(x.astype(str))                        # eta: between-group share of the target's (rank) variance
    return float(np.sqrt(((g.mean() - r.mean()) ** 2 * g.size()).sum() / ((r - r.mean()) ** 2).sum()))

def check(proto, train, test, target, id_col, max_rows=20000, seed=0):
    from ..evaluation import splits
    classification = proto.get("task", "regression") != "regression"
    tr_mask, va_mask = splits.make(proto, train, target)[-1]            # the last fold: the latest, for time splits
    fit, val = train[tr_mask], train[va_mask]
    s = proto["split"]; tkey = proto.get("time_key") or (s.get("key") if s.get("kind") in ("time", "rolling") else None)
    cols = [c for c in test.columns if c not in (id_col, target)]
    n_all = len(train) + len(test)
    idlike = {c for c in cols if pd.concat([train[c], test[c]]).nunique() >= 0.5 * n_all}
    timeish = set()
    if tkey is not None and tkey in train:
        tt = _days(train[tkey])
        timeish = {tkey} | {c for c in cols if c != tkey and pd.api.types.is_numeric_dtype(train[c])
                            and tt is not None and abs(train[c].rank().corr(tt.rank())) >= 0.95}
    cap = lambda d: d.sample(n=min(len(d), max_rows), random_state=seed)
    rand = train.sample(n=len(val), random_state=seed)
    v_, r_, t_ = cap(val), cap(rand), cap(test)

    feats, findings = {}, []
    def find(key, axis, feature, severity, text): findings.append({"key": key, "axis": axis, "feature": feature,
                                                                   "severity": severity, "text": text})
    marks = {round(len(cols) * k / 4) for k in (1, 2, 3, 4)}
    for i, c in enumerate(cols, 1):
        if i in marks: print(f"validity: {i}/{len(cols)} columns", file=sys.stderr, flush=True)   # `run` passes it on
        f = {"protocol": _separability(v_, t_, [c]), "random": _separability(r_, t_, [c])}
        f["dependence"] = round(_dependence(train[c], train[target], classification), 2)
        f["missing"] = [round(float(train[c].isna().mean()), 3), round(float(test[c].isna().mean()), 3)]
        if not pd.api.types.is_float_dtype(train[c]) and c not in idlike | timeish:
            f["novel"] = [round(_novel(test[c], train[c]), 3), round(_novel(val[c], fit[c]), 3)]
        feats[c] = f
        if c in idlike | timeish: continue
        novel = "novel" in f and abs(f["novel"][0] - f["novel"][1]) >= 0.1          # novelty explains it more precisely
        if f["protocol"] >= 0.9 and f["random"] >= 0.9 and not novel:
            find(f"separation:{c}", "data", c, "high", f"Drop or re-encode `{c}`? It separates validation from test under every holdout.")
        if max(f["protocol"], f["random"]) >= 0.75 and f["dependence"] >= 0.3:
            find(f"dependence:{c}", "target/loss", c, "medium",
                 f"Does accounting for the shift in `{c}` help? The target depends on it (strength {f['dependence']}).")
        if "novel" in f:
            tn, vn = f["novel"]
            if tn - vn >= 0.1:
                find(f"novelty:{c}", "data", c, "high" if tn - vn >= 0.3 else "medium",
                     f"Re-encode `{c}`, or pick a holdout with the same novelty? {tn:.0%} of test rows have values unseen in "
                     f"train; {vn:.0%} of validation rows have values unseen in their training rows.")
            elif vn - tn >= 0.1:
                find(f"overlap:{c}", "validation", c, "high" if vn - tn >= 0.3 else "medium",
                     f"Does the holdout mirror `{c}`? {1 - tn:.0%} of test rows share a value with train, only {1 - vn:.0%} "
                     f"of validation rows with their training rows.")
        mtr, mte = f["missing"]
        if abs(mte - mtr) >= 0.15:
            find(f"missing:{c}", "data", c, "medium",
                 f"Account for the coverage change in `{c}`? Missing in {mtr:.0%} of training rows, {mte:.0%} of test rows.")

    summary = {}
    if tkey is not None and tkey in test and _days(test[tkey]) is not None:
        td = _days(test[tkey]); late = td >= td.quantile(0.8)
        counts = pd.cut(td, 10).value_counts(sort=False).to_numpy()
        ratio = float(counts[-1] / max(1, np.median(counts))); summary["thinning"] = round(ratio, 2)
        if ratio < 0.6:
            find("thinning", "target/loss", tkey, "high",
                 f"Was the test set assembled with a cutoff? Its latest tenth of `{tkey}` holds {ratio:.0%} of a typical "
                 f"tenth's rows; recent test rows may be a selected subset (e.g. only finished cases).")
        for c in cols:
            if c in timeish or not late.any() or late.all(): continue
            a, b = float(test.loc[late, c].isna().mean()), float(test.loc[~late, c].isna().mean())
            if a - b >= 0.2:
                find(f"cutoff:{c}", "data", c, "high", f"A cutoff in `{c}` near the end of the test window? Missing in {a:.0%} "
                     f"of the latest fifth of test rows, {b:.0%} before.")
        tt = _days(train[tkey]); order = tt.rank(method="first"); bins = pd.qcut(order, 8, labels=False)
        if classification:
            shares = pd.crosstab(bins, train[target].astype(str), normalize="index")
            change = float((shares.iloc[-1] - shares.iloc[0]).abs().max()); summary["drift"] = round(change, 3)
            if change >= 0.1:
                find("drift", "target/loss", tkey, "high", f"Does the class mix's drift over `{tkey}` matter? A class share "
                     f"moved {change:.0%} from the earliest to the latest eighth of training; the test lies later still.")
        else:
            med = train[target].groupby(bins).median(); ratio = float(med.iloc[-1] / med.iloc[0]) if med.iloc[0] else np.inf
            summary["drift"] = round(ratio, 2)
            if not 0.8 <= ratio <= 1.25:
                find("drift", "target/loss", tkey, "high", f"Does the target's drift over `{tkey}` matter? Its median moved "
                     f"{ratio:.2f}x from the earliest to the latest eighth of training; the test lies later still.")
    plain = [c for c in cols if c not in idlike | timeish]
    if plain:
        print("validity: all columns together (adversarial check)", file=sys.stderr, flush=True)
        a, b = _separability(v_, t_, plain), _separability(r_, t_, plain)
        summary["adversarial"] = {"protocol": a, "random": b}
        if a >= b + 0.05:
            find("adversarial", "validation", None, "high", f"Is the protocol's holdout less like test than a random one? All "
                 f"columns together separate it from test at AUC {a} vs {b} for a random holdout.")
    return {"features": feats, "summary": summary, "findings": findings}

if __name__ == "__main__":
    from hydra import initialize, compose
    from ..evaluation import protocol
    from ..data import loading
    with initialize(version_base=None, config_path="../../../configs"):
        cfg = compose("config", overrides=sys.argv[1:])
    proto = protocol.load(cfg.protocol)
    train, test = loading.load(cfg.data)
    print(json.dumps(check(proto, train, test, cfg.data.target, cfg.data.id)))
