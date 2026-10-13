"""Format a solution's test predictions like the sample submission.

kind (the data config's `submission`):
  value  the prediction itself in the sample's second column (regression; binary probability)
  label  class names in the sample's second column (binary: threshold on P(class 2); multiclass: most probable)
  proba  one probability column per class, the sample's columns named after the classes
"""
import numpy as np, pandas as pd

def build(preds_path, sample_path, out_path, kind="value", classes=None, threshold=0.5):
    sample, preds = pd.read_csv(sample_path), pd.read_csv(preds_path)
    idc = sample.columns[0]
    preds = preds.rename(columns={preds.columns[0]: idc})            # the run contract: the first column is the id
    preds = sample[[idc]].merge(preds, on=idc, how="left")          # the sample's rows, in its order
    pcols = [c for c in preds.columns if c == "pred" or c.startswith("pred_")]
    if kind == "value":
        sub = pd.DataFrame({idc: preds[idc], sample.columns[1]: preds[pcols[0]]})
    elif kind == "label":
        if pcols == ["pred"]:
            if not classes: raise ValueError("label submissions of a binary task need the protocol's classes")
            labels = np.where(preds["pred"] >= threshold, classes[1], classes[0])
        else:
            classes = classes or [c[5:] for c in pcols]
            labels = np.array(classes)[preds[[f"pred_{c}" for c in classes]].to_numpy().argmax(1)]
        sub = pd.DataFrame({idc: preds[idc], sample.columns[1]: labels})
    elif kind == "proba":
        sub = pd.DataFrame({idc: preds[idc], **{c: preds[f"pred_{c}"] for c in sample.columns[1:]}})
    else:
        raise ValueError(f"unknown submission kind {kind!r}")
    sub.to_csv(out_path, index=False)
    return sub, sample
