import pandas as pd
from ml_project import submission

def test_label_and_proba_submissions(tmp_path):
    preds = pd.DataFrame({"id": [2, 1], "pred_lo": [.9, .2], "pred_hi": [.1, .8]})
    preds.to_csv(tmp_path / "p.csv", index=False)
    pd.DataFrame({"id": [1, 2], "label": ["x", "x"]}).to_csv(tmp_path / "s.csv", index=False)
    sub, _ = submission.build(tmp_path / "p.csv", tmp_path / "s.csv", tmp_path / "o.csv", kind="label", classes=["lo", "hi"])
    assert list(sub["label"]) == ["hi", "lo"]                     # the sample's row order, most probable class
    pd.DataFrame({"id": [1, 2], "hi": [0, 0], "lo": [0, 0]}).to_csv(tmp_path / "s2.csv", index=False)
    sub, _ = submission.build(tmp_path / "p.csv", tmp_path / "s2.csv", tmp_path / "o2.csv", kind="proba")
    assert list(sub.columns) == ["id", "hi", "lo"] and list(sub["hi"]) == [.8, .1]

def test_binary_label_threshold(tmp_path):
    pd.DataFrame({"id": [1, 2], "pred": [.7, .4]}).to_csv(tmp_path / "p.csv", index=False)
    pd.DataFrame({"id": [1, 2], "y": ["a", "a"]}).to_csv(tmp_path / "s.csv", index=False)
    sub, _ = submission.build(tmp_path / "p.csv", tmp_path / "s.csv", tmp_path / "o.csv", kind="label",
                              classes=["short", "long"], threshold=0.6)
    assert list(sub["y"]) == ["long", "short"]
