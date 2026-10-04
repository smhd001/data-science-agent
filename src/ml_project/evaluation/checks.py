"""Mechanical integrity checks. Each returns (ok, message)."""
import numpy as np, pandas as pd

def split_integrity(proto, train, folds):
    s = proto["split"]
    for k in sorted(set(folds) - {-1}):
        tr, va = folds != k, folds == k
        if s["kind"] == "time" and train.loc[tr, s["key"]].max() > train.loc[va, s["key"]].min():
            return False, f"fold {k}: training rows are later than validation rows"
        if s["kind"] == "group" and set(train.loc[tr, s["key"]]) & set(train.loc[va, s["key"]]):
            return False, f"fold {k}: a group appears in both training and validation"
    return True, "ok"

def alignment(pred_ids, expected_ids, preds):
    pred_ids, expected_ids = pd.Series(pred_ids), pd.Series(expected_ids)
    if pred_ids.duplicated().any(): return False, "duplicate ids in predictions"
    if set(pred_ids) != set(expected_ids):
        return False, f"{len(set(expected_ids) - set(pred_ids))} ids missing, {len(set(pred_ids) - set(expected_ids))} unexpected"
    if pd.isna(preds).any(): return False, "NaN in predictions"
    return True, "ok"

def submission_format(sub: pd.DataFrame, sample: pd.DataFrame):
    if list(sub.columns) != list(sample.columns):
        return False, f"columns {list(sub.columns)} != sample {list(sample.columns)}"
    return alignment(sub.iloc[:, 0], sample.iloc[:, 0], sub.iloc[:, 1:].to_numpy())

def data_usage(manifest: dict, used_files: list):
    for name, entry in (manifest.get("files") or {}).items():
        role = (entry or {}).get("role")
        if role == "declined" and not entry.get("reason"):
            return False, f"{name}: declined without a reason"
        if role != "declined" and name not in used_files:
            return False, f"{name}: neither used by the data config nor declined"
    return True, "ok"
