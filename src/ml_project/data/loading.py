"""Generic CSV loading from the data config. Contest-specific joins belong in a function the config names."""
import importlib
import pandas as pd

def load(dcfg):
    train, test = pd.read_csv(dcfg.train), pd.read_csv(dcfg.test)
    if dcfg.get("prepare"):                       # e.g. "ml_project.data.contest.prepare"
        mod, fn = dcfg.prepare.rsplit(".", 1)
        train, test = getattr(importlib.import_module(mod), fn)(train, test)
    return train, test
