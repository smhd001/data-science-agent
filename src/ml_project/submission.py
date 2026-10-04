"""Format a solution's test predictions like the sample submission."""
import pandas as pd

def build(preds_path, sample_path, out_path):
    sample, preds = pd.read_csv(sample_path), pd.read_csv(preds_path)
    sub = sample[[sample.columns[0]]].merge(preds, on=sample.columns[0], how="left")[list(sample.columns)]
    sub.to_csv(out_path, index=False)
    return sub, sample
