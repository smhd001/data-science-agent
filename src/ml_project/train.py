"""Training entrypoint. Launch only through `research.py run`, which sets RESEARCH_RUN_ID.

Writes the run contract to $RESEARCH_RUN_DIR: oof.csv (id, fold, y, predictions) and preds_test.csv (id,
predictions); the CLI scores them with the protocol's metric. Predictions are `pred` for regression (the value) and
binary (P of the protocol's second class), and `pred_<class>` per class for multiclass.
Each finished fold is checkpointed: after `research.py run --resume R-...` the run skips the folds it already has.
Config is composed with Hydra's compose API (never @hydra.main, which crashes on Python 3.14).
"""
import inspect, os, random, sys, time
from pathlib import Path
import numpy as np, pandas as pd

def main(argv):
    if not os.environ.get("RESEARCH_RUN_ID"):
        sys.exit("refusing to start: launch through `python tools/research.py run <E-ID> -- <overrides>`")
    out = Path(os.environ["RESEARCH_RUN_DIR"])
    from hydra import initialize, compose
    from hydra.utils import get_method, instantiate
    from omegaconf import OmegaConf
    from .data import loading
    from . import checkpoint
    from .evaluation import checks, protocol, splits
    from .models.sk import predict

    with initialize(version_base=None, config_path="../../configs"):
        cfg = compose("config", overrides=argv)
    (out / "config.yaml").write_text(OmegaConf.to_yaml(cfg))
    proto = protocol.load(cfg.protocol)
    task, d = proto.get("task", "regression"), cfg.data
    train, test = loading.load(d)
    if task == "regression":
        classes, y = None, train[d.target].to_numpy(float)
    else:                                  # class indices in the protocol's order (or sorted labels)
        classes = [str(c) for c in (proto.get("classes") or sorted(train[d.target].astype(str).unique()))]
        y = train[d.target].astype(str).map({c: i for i, c in enumerate(classes)})
        if y.isna().any(): sys.exit(f"labels {sorted(set(train[d.target].astype(str)) - set(classes))[:5]} not in classes {classes}")
        y = y.to_numpy(int)
    pairs = splits.make(proto, train, d.target)
    ok, msg = checks.split_integrity(proto, train, pairs)
    if not ok: sys.exit(f"split integrity: {msg}")

    t0, width = time.time(), (len(classes) if task == "multiclass" else 1)
    oof = np.full((len(train), width), np.nan)
    drop = [d.id, d.target] + list(cfg.get("exclude", []))
    seed = int(cfg.get("seed", 0)); random.seed(seed); np.random.seed(seed)
    takes_seed = "seed" in inspect.signature(get_method(cfg.model._target_)).parameters   # a builder that names `seed` gets it
    def fit(rows):
        feats = instantiate(cfg.features)(drop).fit(train[rows])
        model = instantiate(cfg.model, task=task, **({"seed": seed} if takes_seed else {}))
        return feats, model.fit(feats.transform(train[rows]), y[rows])
    def guess(feats, model, frame):
        return predict(model, feats.transform(frame), task, len(classes or [])).reshape(len(frame), width)
    steps = len(pairs) + 1                                 # fits: one per fold, then the refit
    def reseed(step):        # each fit draws from its own seed: a resumed run that skips finished folds draws the same
        random.seed(seed + step); np.random.seed(seed + step)   # numbers an uninterrupted one would
    for k, (tr, va) in enumerate(pairs):
        saved = checkpoint.load(f"fold{k}")
        if saved is not None and saved["oof"].shape == oof[va].shape:
            oof[va] = saved["oof"]; print(f"fold {k}: restored from checkpoint")
        else:
            reseed(k); feats, model = fit(tr)
            oof[va] = guess(feats, model, train[va]); checkpoint.save(f"fold{k}", oof=oof[va])
            del feats, model                               # free this fold's model before the next one is fitted
        checkpoint.progress(k + 1, steps, "fit")
    reseed(len(pairs)); feats, model = fit(np.ones(len(train), bool))   # test predictions: refit on all training rows
    test_pred = guess(feats, model, test); checkpoint.progress(steps, steps, "fit")

    cols = ["pred"] if width == 1 else [f"pred_{c}" for c in classes]
    folds = splits.fold_ids(pairs, len(train)); mask = folds >= 0
    o = pd.DataFrame({d.id: train[d.id][mask].to_numpy(), "fold": folds[mask], "y": train[d.target][mask].to_numpy()})
    t = pd.DataFrame({d.id: test[d.id].to_numpy()})
    for j, c in enumerate(cols): o[c], t[c] = oof[mask, j], test_pred[:, j]
    o.to_csv(out / "oof.csv", index=False); t.to_csv(out / "preds_test.csv", index=False)
    print(f"wrote oof.csv ({mask.sum()} rows, {len(pairs)} folds) and preds_test.csv ({len(t)} rows) in {time.time() - t0:.0f}s")

if __name__ == "__main__":
    main(sys.argv[1:])
