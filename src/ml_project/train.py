"""Training entrypoint. Launch only through `research.py run`, which sets RESEARCH_RUN_ID.

Config is composed with Hydra's compose API (never @hydra.main, which crashes on Python 3.14).
"""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd

def main(argv):
    if not os.environ.get("RESEARCH_RUN_ID"):
        sys.exit("refusing to start: launch through `python tools/research.py run <E-ID> -- <overrides>`")
    out = Path(os.environ["RESEARCH_RUN_DIR"])
    from hydra import initialize, compose
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from .data import loading
    from .evaluation import checks, metrics, protocol, splits
    from .models.sk import predict

    with initialize(version_base=None, config_path="../../configs"):
        cfg = compose("config", overrides=argv)
    (out / "config.yaml").write_text(OmegaConf.to_yaml(cfg))
    proto = protocol.load(cfg.protocol)
    task, d = proto.get("task", "regression"), cfg.data
    train, test = loading.load(d)
    y = train[d.target].to_numpy(float)
    folds = splits.make(proto, train)
    ok, msg = checks.split_integrity(proto, train, folds)
    if not ok: sys.exit(f"split integrity: {msg}")

    t0, oof, per_fold = time.time(), np.full(len(train), np.nan), {}
    drop = [d.id, d.target] + list(cfg.get("exclude", []))
    for k in sorted(set(folds) - {-1}):
        tr, va = folds != k, folds == k
        feats = instantiate(cfg.features)(drop).fit(train[tr])
        model = instantiate(cfg.model, task=task).fit(feats.transform(train[tr]), y[tr])
        oof[va] = predict(model, feats.transform(train[va]), task)
        per_fold[int(k)] = metrics.score(proto["metric"], y[va], oof[va])[0]
    mask = ~np.isnan(oof)
    total, parts = metrics.score(proto["metric"], y[mask], oof[mask])

    # test predictions follow the protocol's submission recipe
    feats = instantiate(cfg.features)(drop).fit(train)
    model = instantiate(cfg.model, task=task).fit(feats.transform(train), y)
    test_pred = predict(model, feats.transform(test), task)
    ok, msg = checks.alignment(test[d.id], test[d.id], test_pred)

    pd.DataFrame({d.id: train[d.id][mask], "fold": folds[mask], "y": y[mask], "pred": oof[mask]}).to_csv(out / "oof.csv", index=False)
    pd.DataFrame({d.id: test[d.id], d.target: test_pred}).to_csv(out / "preds_test.csv", index=False)
    (out / "metrics.json").write_text(json.dumps({
        "score": total, "blocks": parts, "per_fold": per_fold, "alignment": msg if not ok else "ok",
        "fit_seconds": round(time.time() - t0, 1)}))
    print(f"score {total:.5f}  " + "  ".join(f"{k} {v:.4f}" for k, v in parts.items()))
    print("per fold " + "  ".join(f"{k}:{v:.4f}" for k, v in per_fold.items()))

if __name__ == "__main__":
    main(sys.argv[1:])
