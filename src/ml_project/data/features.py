"""Feature builders are chosen in config (features=...). Interface: Builder(drop).fit(df).transform(df).

Generic tabular features: numeric passthrough, categorical codes fitted on the training part only."""
import numpy as np, pandas as pd

class TabularFeatures:
    def __init__(self, drop):
        self.drop = set(drop)

    def fit(self, df):
        self.cols = [c for c in df.columns if c not in self.drop]
        self.cats = {c: {v: i for i, v in enumerate(pd.unique(df[c].dropna()))}
                     for c in self.cols if not pd.api.types.is_numeric_dtype(df[c])}
        return self

    def transform(self, df):
        out = pd.DataFrame(index=df.index)
        for c in self.cols:
            out[c] = df[c].map(self.cats[c]).astype(float) if c in self.cats else df[c].astype(float)
        return out.to_numpy()
