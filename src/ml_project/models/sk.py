"""Draft model families. Built from config via `_target_: <pkg>.models.sk.build`."""
import os
import numpy as np
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def build(kind: str, task: str = "regression", seed: int = 0, **params):
    reg = task == "regression"
    if kind in ("hgb", "lgbm", "xgb"): params = {"random_state": seed, **params}
    if kind == "catboost":           # CatBoost ignores OMP_NUM_THREADS: the run's share of the cores comes from RESEARCH_THREADS
        params = {"random_seed": seed, **({"thread_count": int(os.environ["RESEARCH_THREADS"])} if "RESEARCH_THREADS" in os.environ else {}), **params}
    if kind == "constant":
        return DummyRegressor(strategy=params.get("strategy", "median")) if reg else DummyClassifier(strategy="prior")
    if kind == "hgb":
        return (HistGradientBoostingRegressor if reg else HistGradientBoostingClassifier)(**params)
    if kind == "lgbm":
        import lightgbm as lgb
        return (lgb.LGBMRegressor if reg else lgb.LGBMClassifier)(**{"verbose": -1, **params})
    if kind == "xgb":
        import xgboost as xgb
        return (xgb.XGBRegressor if reg else xgb.XGBClassifier)(**params)
    if kind == "catboost":
        from catboost import CatBoostClassifier, CatBoostRegressor
        return (CatBoostRegressor if reg else CatBoostClassifier)(**{"verbose": 0, "allow_writing_files": False, **params})
    base = {"linear": Ridge if reg else LogisticRegression,
            "knn": KNeighborsRegressor if reg else KNeighborsClassifier}[kind](**params)
    return make_pipeline(SimpleImputer(), StandardScaler(), base)

def predict(model, X, task, n_classes: int = 2):
    """Regression: values. Binary: P(class 1). Multiclass: (n, n_classes) probabilities, columns in class order
    (a fold that lacked a class leaves that column at 0)."""
    if task == "regression": return np.asarray(model.predict(X), float)
    p, seen = model.predict_proba(X), [int(c) for c in model.classes_]
    full = np.zeros((len(p), n_classes)); full[:, seen] = p
    return full[:, 1] if task == "binary" else full
