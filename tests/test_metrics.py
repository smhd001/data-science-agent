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

def test_regression_blocks():
    y, p = np.array([1.0, 2.0, 4.0]), np.array([1.0, 3.0, 2.0])
    assert np.isclose(metrics.score({"blocks": ["r2"]}, y, p)[0], 1 - 5 / np.sum((y - y.mean()) ** 2))
    assert np.isclose(metrics.score({"blocks": ["smape"]}, y, p)[0], np.mean([0, 2 / 5, 4 / 6]))
    assert np.isclose(metrics.score({"blocks": ["rmsle"]}, y, y)[0], 0)
    s, parts = metrics.score({"blocks": [{"pinball": 0.8}]}, y, p)      # a block with its parameter
    assert "pinball@0.8" in parts and np.isclose(s, np.mean([0, 0.2 * 1, 0.8 * 2]))

def test_classification_blocks():
    y = np.array([0, 1, 2, 2])
    P = np.array([[.7, .2, .1], [.1, .8, .1], [.2, .2, .6], [.5, .3, .2]])     # last row wrong
    assert np.isclose(metrics.score({"blocks": ["accuracy"]}, y, P)[0], 0.75)
    assert np.isclose(metrics.score({"blocks": ["balanced_accuracy"]}, y, P)[0], (1 + 1 + 0.5) / 3)
    assert metrics.score({"blocks": ["logloss"]}, y, P)[0] > 0
    assert -1 <= metrics.score({"blocks": ["qwk"]}, y, P)[0] <= 1
    Pb = np.column_stack([1 - np.array([.9, .2]), [.9, .2]])               # binary: column 1 = P(positive)
    assert metrics.score({"blocks": ["auc"]}, np.array([1, 0]), Pb)[0] == 1

def test_named_metric_function():
    assert metrics.score({"fn": "numpy.mean"}, np.array([1.0, 3.0]), None)[0] == 2.0
