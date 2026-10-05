"""Synthetic contest with five planted problems: temporal split, vocabulary reset, coverage ramp, target trend, and a
test set that thins out at its end (as when only finished cases were extracted)."""
import numpy as np, pandas as pd, sys
from pathlib import Path

def make(out: Path, n=6000, seed=0):
    rng = np.random.default_rng(seed)
    created = rng.uniform(2010, 2026, n)
    test = created >= 2025
    sev = np.where(test, rng.integers(20, 40, n), rng.integers(0, 20, n)).astype(object)
    sev[rng.random(n) < 0.05] = 13                                       # one code shared across the reset
    sev = np.array([f"s{v}" for v in sev])
    cover = np.clip((created - 2015) / 10, 0, 0.96)
    qty = np.where(rng.random(n) < cover, rng.gamma(2, 3, n), np.nan)   # coverage ramp
    x1 = rng.normal(size=n)
    y = 300 * np.exp(0.05 * (created - 2010)) * np.exp(0.4 * x1) * rng.lognormal(0, 0.3, n)   # trend
    df = pd.DataFrame({"id": np.arange(n), "created": created, "sev": sev, "qty": qty, "x1": x1, "y": y})
    df = df[~((df.created >= 2025.85) & (rng.random(n) < 0.7))]           # the latest test rows: 70% missing
    test = (df.created >= 2025).to_numpy()
    out.mkdir(parents=True, exist_ok=True)
    df[~test].to_csv(out / "train.csv", index=False)
    df[test].drop(columns="y").to_csv(out / "test.csv", index=False)
    pd.DataFrame({"id": df.loc[test, "id"], "y": 0.0}).to_csv(out / "sample_submission.csv", index=False)

if __name__ == "__main__":
    make(Path(sys.argv[1]))
