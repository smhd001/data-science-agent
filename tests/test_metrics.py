import numpy as np
from ml_project.evaluation import metrics

def test_clipped_composition():
    y, p = np.array([100.0, 500.0, 3000.0]), np.array([150.0, 400.0, 2500.0])
    s, parts = metrics.score({"blocks": ["mape", "wmape"], "combine": "mean", "clip": [120, 2000]}, y, p)
    yc, pc = np.clip(y, 120, 2000), np.clip(p, 120, 2000)
    assert np.isclose(parts["mape"], np.mean(np.abs(pc - yc) / yc))
    assert np.isclose(s, (parts["mape"] + parts["wmape"]) / 2)

def test_perfect_prediction_is_zero():
    y = np.array([1.0, 2.0, 3.0])
    assert metrics.score({"blocks": ["rmse", "mae"]}, y, y)[0] == 0
