"""Draft model families. Built from config via `_target_: <pkg>.models.sk.build`."""
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def build(kind: str, task: str = "regression", **params):
    reg = task == "regression"
    if kind == "constant":
        return DummyRegressor(strategy=params.get("strategy", "median")) if reg else DummyClassifier(strategy="prior")
    if kind == "hgb":
        return (HistGradientBoostingRegressor if reg else HistGradientBoostingClassifier)(**params)
    base = {"linear": Ridge if reg else LogisticRegression,
            "knn": KNeighborsRegressor if reg else KNeighborsClassifier}[kind](**params)
    return make_pipeline(SimpleImputer(), StandardScaler(), base)

def predict(model, X, task):
    return model.predict_proba(X)[:, 1] if task == "binary" else model.predict(X)
