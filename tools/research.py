#!/usr/bin/env python3
"""research.py -- the only writer of research/log.jsonl.

Free text (instructions, ideas, reasons) is read from stdin through a quoted heredoc:
    python tools/research.py ideas <<'EOF'
    model | CatBoost with native categoricals | kaggle.com/...
    EOF
"""
from __future__ import annotations

import argparse, json, os, platform, re, resource, shutil, socket, subprocess, sys, time
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rlog
from rlog import ROOT, AXES, VERDICTS, agent, append, derive, iso, now, parse_t, hash_file, hash_tree, new_id, tools_hash

CAP_LINE, CAP_SHORT = 200, 300


# --------------------------------------------------------------------- helpers
def fail(msg):
    print(f"REFUSED: {msg}", file=sys.__stdout__); sys.exit(1)

def ident(x):
    """With --quiet, a minted ID (or path) is all a command prints, so scripts can capture it."""
    if QUIET: print(x, file=sys.__stdout__)
QUIET = False

def pkg() -> str:
    found = [p.parent.name for p in (ROOT / "src").glob("*/train.py")]
    if len(found) != 1: fail(f"expected one package with train.py under src/, found {found}")
    return found[0]

def mod(name: str):
    """A module of the project package, e.g. mod("evaluation.metrics")."""
    import importlib
    sys.path.insert(0, str(ROOT / "src"))
    return importlib.import_module(f"{pkg()}.{name}")

def project() -> dict:
    import yaml
    p = ROOT / "research" / "project.md"
    if not p.exists(): return {}
    parts = p.read_text().split("---")
    return (yaml.safe_load(parts[1]) or {}) if len(parts) >= 3 else {}

def stdin_text(cap=None, what="text", required=True) -> str:
    t = "" if sys.stdin.isatty() else sys.stdin.read().strip()
    if required and not t: fail(f"{what} required on stdin (use a quoted heredoc: <<'EOF')")
    if cap and len(t) > cap: fail(f"{what} is {len(t)} characters; the limit is {cap}. Say it shorter")
    return t

def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout

def compose(overrides):
    sys.path.insert(0, str(ROOT / "src"))
    from hydra import initialize_config_dir, compose as _compose
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "configs")):
        return _compose("config", overrides=list(overrides))

def default_choice(group: str):
    """The config group chosen in configs/config.yaml's defaults, e.g. default_choice("model") -> "constant"."""
    import yaml
    defaults = (yaml.safe_load((ROOT / "configs" / "config.yaml").read_text()) or {}).get("defaults", [])
    return next((d[group] for d in defaults if isinstance(d, dict) and group in d), None)

def protocol_path(pid) -> Path:
    return ROOT / "src" / pkg() / "evaluation" / "protocols" / f"{pid}.yaml"

def protocol(pid) -> dict:
    import yaml
    p = yaml.safe_load(protocol_path(pid).read_text()); p["id"], p["hash"] = pid, hash_file(protocol_path(pid))
    return p

def better(direction, a, b):
    return a < b if direction == "minimize" else a > b

def remaining(st):
    a = st.active_assignment(agent())
    if not a or not a.get("until"): return None
    return (parse_t(a["until"]) - now()).total_seconds() / 60

def next_candidate(st):
    fr = st.frontier()
    order = sorted(AXES, key=lambda a: (fr[a]["last"] or "", fr[a]["tested"]))
    for a in order:
        if fr[a]["open"]:
            q = st.questions[fr[a]["open"][-1]]; return f"{q['id']} ({a}) {q['text'][:70]}"
    return None

def public_of(st, vid):
    """The latest public score of a solution's uploads, or None if none was scored."""
    scored = [s for s in st.solutions[vid]["submissions"] if s.get("public") is not None]
    return scored[-1]["public"] if scored else None

JUDGES = ("local", "public_when_scored", "both")

def outcome(gain, noise) -> str:
    return "win" if gain > noise else ("lose" if gain < -noise else "tie")

def judge(st, v, c, p):
    """Each judge's view of solution v against its comparison c: (outcome, detail). Outcome is win / tie / lose
    beyond that judge's noise, 'unmeasured' when the judge has not scored both, or 'unset' when public_noise is missing.
    Local judges only under the primary protocol; public scores use the protocol's direction."""
    primary = p.get("primary_protocol")
    if v["protocol"] != primary or c["protocol"] != primary or v.get("score") is None or c.get("score") is None:
        local = ("unmeasured", f"both must be scored under the primary protocol {primary}; got {v['protocol']} and {c['protocol']}")
    elif v["protocol_hash"] != c["protocol_hash"]:
        local = ("unmeasured", f"{c['id']} was scored under an older {primary}; re-evaluate it")
    else:
        d = protocol(primary)["direction"]; noise = p.get("local_noise") or 0
        gain = (c["score"] - v["score"]) if d == "minimize" else (v["score"] - c["score"])
        local = (outcome(gain, noise), f"{v['score']:.5f} vs {c['score']:.5f}, local_noise {noise}")
    pv, pc = public_of(st, v["id"]), public_of(st, c["id"])
    noise = p.get("contest", {}).get("public_noise")
    if pv is None or pc is None:
        public = ("unmeasured", "both must have a public score")
    elif noise is None:
        public = ("unset", f"{pv} vs {pc}, public_noise not set")
    else:
        d = protocol(v["protocol"])["direction"]
        public = (outcome((pc - pv) if d == "minimize" else (pv - pc), noise), f"{pv} vs {pc}, public_noise {noise}")
    return local, public

def agreement(st) -> dict:
    """For each solution against the comparison it declared (same protocol, both scored publicly): did public move
    the way local did? Changes that leave the local score unchanged are counted apart as public-only."""
    res = {"better": [0, 0], "worse": [0, 0], "public_only": 0}
    for vid, v in st.solutions.items():
        cid = (st.experiments.get(v["e"]) or {}).get("compare")
        if cid not in st.solutions: continue
        c = st.solutions[cid]; pv, pc = public_of(st, vid), public_of(st, cid)
        if None in (pv, pc, v.get("score"), c.get("score")) or v["protocol_hash"] != c["protocol_hash"]: continue
        if v["score"] == c["score"]: res["public_only"] += 1; continue
        if pv == pc: continue
        minimize = protocol(v["protocol"])["direction"] == "minimize"
        local_better, public_better = (v["score"] < c["score"]) == minimize, (pv < pc) == minimize
        k = "better" if local_better else "worse"
        res[k][1] += 1; res[k][0] += public_better == local_better
    return res

def agreement_line(st) -> str:
    g = agreement(st); (ab, nb), (aw, nw) = g["better"], g["worse"]
    if not (nb or nw or g["public_only"]): return "no solution and its declared comparison both have public scores yet"
    return f"local better: public agreed {ab} of {nb} · local worse: public agreed {aw} of {nw} · public-only {g['public_only']}"

def others_line(st) -> str:
    """Other agents sharing this log: their live assignment and running runs."""
    import collections
    me = agent(); latest = {}
    for x in st.assignments.values():
        if x.get("by") not in (None, me): latest[x["by"]] = x
    running = collections.Counter(r["by"] for r in st.runs.values() if r["status"] == "running" and r.get("by") not in (None, me))
    out = []
    for by in sorted(set(latest) | set(running)):
        bits, x = [], latest.get(by)
        if x:
            left = (parse_t(x["until"]) - now()).total_seconds() / 60 if x.get("until") else None
            if left is None or left > 0: bits.append(f"{x['id']} " + (f"{left:.0f} min left" if left is not None else "no time limit"))
        if running[by]: bits.append(f"{running[by]} run{'s' if running[by] > 1 else ''} running")
        if bits: out.append(f"{by}: " + ", ".join(bits))
    return "; ".join(out)

def selftest_stale(st) -> bool:
    """True when tools/ differs from the code the last passing selftest ran on."""
    return not st.selftests or st.selftests[-1].get("tools") != tools_hash()

def tokens(s): return set(re.findall(r"[a-z0-9_]{3,}", (s or "").lower()))

def related(st, text, exclude=(), n=4):
    want = tokens(text); scored = []
    for q in st.questions.values():
        if q["id"] in exclude: continue
        hay = tokens(q["text"] + " " + " ".join(v.get("reason", "") for v in q["verdicts"]))
        s = len(want & hay)
        if s: scored.append((s, q["t"], q))
    return [q for _, _, q in sorted(scored, key=lambda x: (x[0], x[1]), reverse=True)[:n]]

def fmt_q(st, q):
    v = st.latest_verdict(q["id"])
    return f"{q['id']} [{q['axis']}] {q['text'][:70]}" + (f"  -> {v['value']} ({v['t'][5:10]})" if v else "  -> open")


# --------------------------------------------------------------------- creating things
def cmd_new(a):
    st = derive()
    if a.kind == "A":
        text = stdin_text(what="the user's instruction")
        until = a.until
        if until and until.startswith("+"):
            m = re.fullmatch(r"\+(\d+)([mh])", until) or fail("--until is an ISO time or +90m / +2h")
            until = iso(now() + timedelta(minutes=int(m[1]) * (60 if m[2] == "h" else 1)))
        aid = new_id("A")
        append("assign", aid, instruction=text, until=until, kind=a.budget, submissions=a.submissions)
        print(f"{aid}  until {until or '-'} ({a.budget})  submissions allowed {a.submissions}"); ident(aid)
        return
    q = st.questions.get(a.question) or fail(f"unknown question {a.question}")
    if a.compare and a.compare not in st.solutions: fail(f"unknown solution {a.compare}")
    # the stall gate lives exactly where the next experiment is chosen
    streak, began = st.stall(project().get("stagnation_k", 6))
    if began:
        fail(f"stalled: {len(streak)} comparisons without a promotion (stall began {began[5:16]}). Run an outside review: "
             "`python tools/research.py brief` prints the material; hand it to the investigate subagent (critique the "
             f"approach, search how others solved similar problems), then log at least {rlog.REVIEW_IDEAS} of its ideas with "
             "`ideas --origin review`, one citing a URL, arXiv id or DOI")
    eid = new_id("E")
    append("experiment", eid, q=q["id"], compare=a.compare)
    print(f"{eid} tests {q['id']} [{q['axis']}]" + (f", compared against {a.compare}" if a.compare else " (exploratory)")); ident(eid)
    for r in related(st, q["text"], exclude={q["id"]}, n=3): print("  related: " + fmt_q(st, r))

def cmd_ideas(a):
    st = derive(); made = []
    for line in stdin_text(what="ideas").splitlines():
        if not line.strip(): continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 2 or parts[0] not in AXES: fail(f"'{line[:60]}': expected 'axis | question | source', axis in {AXES}")
        if len(parts[1]) > CAP_LINE: fail(f"'{parts[1][:40]}...' is longer than {CAP_LINE} characters")
        qid = new_id("Q")
        append("question", qid, text=parts[1], axis=parts[0], source=parts[2] if len(parts) > 2 and parts[2] else None,
               origin=a.origin)
        made.append((qid, parts[1]))
    for qid, text in made:
        print(f"{qid}  {text[:80]}"); ident(qid)
        for r in related(st, text, n=2): print("    similar: " + fmt_q(st, r))

def cmd_verdict(a):
    st = derive()
    if a.question not in st.questions: fail(f"unknown question {a.question}")
    reason = stdin_text(CAP_SHORT, "a reason")
    append("verdict", None, q=a.question, value=a.value, evidence=a.evidence or [], reason=reason)
    print(f"{a.question} -> {a.value}")

def cmd_note(a):
    text = stdin_text(None if a.kind == "directive" else CAP_SHORT, "the note")
    append("note", None, kind=a.kind, text=text); print(f"noted ({a.kind})")


# --------------------------------------------------------------------- running
def data_identity(manifest: dict, files) -> str | None:
    """The data a config uses: its files' content hashes from the manifest (roles and reasons don't change it)."""
    entries = (manifest or {}).get("files") or {}
    used = sorted(f for f in files if f in entries)
    if not used: return None
    for f in used:
        p = ROOT / "data" / "raw" / f
        if p.exists() and entries[f].get("bytes") not in (None, p.stat().st_size):
            fail(f"data/raw/{f} changed since the manifest was built: run `manifest`")
    return rlog.short_hash(json.dumps([(f, entries[f].get("hash")) for f in used]).encode())

def validity(st, cfg, overrides, proto, data_hash):
    """The validity check, once per protocol and data; a lock keeps concurrent runs from repeating it."""
    import fcntl
    seen = lambda s: any(v["protocol_hash"] == proto["hash"] and v["data_hash"] == data_hash for v in s.validity)
    if seen(st): return
    lock = ROOT / "artifacts" / ".validity.lock"; lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        st = derive()
        if seen(st): return
        print(f"validity check for {proto['id']} on this data (first use)...")
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        out = subprocess.run([sys.executable, "-m", f"{pkg()}.evaluation.validity", *overrides], cwd=ROOT, env=env,
                             capture_output=True, text=True)
        if out.returncode: fail("validity check crashed:\n" + out.stderr[-1500:])
        res = json.loads(out.stdout.strip().splitlines()[-1])
        append("validity", None, protocol=proto["id"], protocol_hash=proto["hash"], data_hash=data_hash, **res)
        known = {q.get("finding") for q in st.questions.values()} | {q["text"] for q in st.questions.values()}
        new = [f for f in res["findings"] if f["key"] not in known and f["text"] not in known]
        for f in new:            # one question per issue, however many protocols find it
            append("question", new_id("Q"), text=f["text"], axis=f["axis"], source=None, origin="protocol-check",
                   finding=f["key"], severity=f["severity"], protocol=proto["id"])
    sm = res.get("summary", {}); adv = sm.get("adversarial") or {}
    print("  " + "  ".join(x for x in (f"adversarial AUC {adv.get('protocol')} (random holdout {adv.get('random')})" if adv else "",
                                     f"test thinning {sm['thinning']}" if "thinning" in sm else "",
                                     f"target drift {sm['drift']}" if "drift" in sm else "") if x))
    for f in sorted(res["findings"], key=lambda f: f["severity"] != "high")[:6]: print(f"  [{f['severity']}] {f['text'][:120]}")
    print(f"  {len(res['findings'])} finding(s); {len(new)} new question(s)")

def cmd_validity(a):
    """Run the validity check for protocols on demand and compare them: which holdout looks most like test?"""
    import yaml
    pids = a.protocols or sorted(p.stem for p in protocol_path("x").parent.glob("*.yaml"))
    mp = ROOT / "data" / "manifests" / "dataset.yaml"
    manifest = yaml.safe_load(mp.read_text()) if mp.exists() else {}
    rows = []
    for pid in pids:
        ov = list(a.rest) + [f"protocol={pid}"]; cfg = compose(ov); proto = protocol(pid)
        dh = data_identity(manifest, list(cfg.data.get("files", [])))
        validity(derive(), cfg, ov, proto, dh)
        ev = [v for v in derive().validity if v["protocol_hash"] == proto["hash"] and v["data_hash"] == dh][-1]
        adv = (ev.get("summary") or {}).get("adversarial") or {}; fs = ev.get("findings", [])
        rows.append((pid, adv.get("protocol"), adv.get("random"), sum(f["severity"] == "high" for f in fs), len(fs)))
    print("\nprotocol      holdout-vs-test AUC  random-vs-test AUC  findings (high)   lower AUC = holdout more like test")
    for pid, x, y, hi, n in rows: print(f"{pid:13s} {str(x):>19s}  {str(y):>18s}  {n:>8d} ({hi})")

def score_run(rdir: Path, proto: dict, ref_ids=None, bdir: Path | None = None) -> dict:
    """Score a run from the files it wrote (the run contract): oof.csv (id, fold, y, pred or pred_<class>...) and
    preds_test.csv (id and the same prediction columns), with the protocol's metric. ref_ids: the ids preds_test.csv
    must cover. A --base run that leaves oof.csv untouched gets the base's copy and is marked public-only."""
    import numpy as np, pandas as pd
    if bdir and not (rdir / "oof.csv").exists(): shutil.copyfile(bdir / "oof.csv", rdir / "oof.csv")
    for f in ("oof.csv", "preds_test.csv"):
        if not (rdir / f).exists(): return {"alignment": f"the run wrote no {f}"}
    oof, test = pd.read_csv(rdir / "oof.csv"), pd.read_csv(rdir / "preds_test.csv")
    pcols = [c for c in oof.columns if c == "pred" or c.startswith("pred_")]
    if list(oof.columns[1:3]) != ["fold", "y"] or not pcols:
        return {"alignment": "oof.csv needs columns id, fold, y, then pred or pred_<class>..."}
    if list(test.columns[1:]) != pcols: return {"alignment": f"preds_test.csv needs columns id, {', '.join(pcols)}"}
    ok, msg = mod("evaluation.checks").alignment(test.iloc[:, 0], test.iloc[:, 0] if ref_ids is None else ref_ids,
                                                 test[pcols].to_numpy())
    if not ok: return {"alignment": f"preds_test.csv: {msg}"}
    if oof[pcols].isna().any().any(): return {"alignment": "oof.csv has missing predictions"}
    task = proto.get("task", "regression")
    if task == "regression":
        y, p = oof["y"].to_numpy(float), oof[pcols[0]].to_numpy(float)
    else:
        classes = [str(c) for c in (proto.get("classes") or ([c[5:] for c in pcols] if pcols != ["pred"] else sorted(oof["y"].astype(str).unique())))]
        y = oof["y"].astype(str).map({c: i for i, c in enumerate(classes)})
        if y.isna().any(): return {"alignment": f"oof.csv labels outside the classes {classes}"}
        y = y.to_numpy(int)
        p = (np.column_stack([1 - oof["pred"], oof["pred"]]) if pcols == ["pred"]
             else oof[[f"pred_{c}" for c in classes]].to_numpy(float))
    metrics = mod("evaluation.metrics")
    total, parts = metrics.score(proto["metric"], y, p)
    folds = oof["fold"].to_numpy()
    m = {"score": total, "blocks": parts, "alignment": "ok",
         "per_fold": {int(k): metrics.score(proto["metric"], y[folds == k], p[folds == k])[0] for k in sorted(set(folds))}}
    # prediction drift: do test predictions sit where the validation predictions do?
    if task == "regression":
        po, pt = np.sort(p), np.sort(test[pcols[0]].to_numpy(float)); v = np.r_[po, pt]
        ks = float(np.max(np.abs(np.searchsorted(po, v, "right") / len(po) - np.searchsorted(pt, v, "right") / len(pt))))
        ratio = float(np.median(pt) / np.median(po)) if np.median(po) else None
        m["drift"] = {"median_ratio": None if ratio is None else round(ratio, 3), "ks": round(ks, 3),
                      "notable": ks >= 0.2 or (ratio is not None and not 0.8 <= ratio <= 1.25)}
    else:
        pt = (np.column_stack([1 - test["pred"], test["pred"]]) if pcols == ["pred"] else test[[f"pred_{c}" for c in classes]].to_numpy(float))
        share = lambda P: np.bincount(P.argmax(1), minlength=P.shape[1]) / len(P)
        gap = float(np.max(np.abs(share(pt) - share(p))))
        m["drift"] = {"class_share_gap": round(gap, 3), "notable": gap >= 0.1}
    if bdir:
        boof = pd.read_csv(bdir / "oof.csv")
        m["public_only"] = bool(list(boof.columns) == list(oof.columns) and len(boof) == len(oof)
                                and (boof.iloc[:, 0].to_numpy() == oof.iloc[:, 0].to_numpy()).all()
                                and np.allclose(boof[pcols].to_numpy(float), oof[pcols].to_numpy(float), rtol=0, atol=1e-12))
    (rdir / "metrics.json").write_text(json.dumps(m))
    return m

def cmd_run(a):
    st = derive()
    e = st.experiments.get(a.experiment) or fail(f"unknown experiment {a.experiment}")
    if e["closed"]: fail(f"{a.experiment} is closed")
    if selftest_stale(st):
        fail("framework code (tools/) has no passing selftest: run `python tools/research.py selftest`")
    if git("status", "--porcelain", "--", "src", "configs", "tests"):
        fail("uncommitted changes in src/, configs/ or tests/. Commit them so the run has a code identity")
    p = project(); cap = p.get("max_concurrent_runs", 1)
    if sum(r["status"] == "running" for r in st.runs.values()) >= cap: fail(f"{cap} runs already running")
    overrides = [x for x in a.rest if x != "--"]
    sys.path.insert(0, str(ROOT / "src"))
    base = bdir = None
    if a.base:                        # post-processing: transform an earlier run's predictions
        base = st.runs.get(a.base) or fail(f"unknown run {a.base}")
        if base["status"] != "succeeded": fail(f"{a.base} did not succeed")
        if not a.script: fail("--base needs --script: the script transforms the base run's predictions")
        if overrides: fail("--base runs take no overrides: they inherit the base run's protocol and data")
        bdir = ROOT / "artifacts" / "runs" / base["id"]
        if not (bdir / "oof.csv").exists() or not (bdir / "preds_test.csv").exists():
            fail(f"{a.base} has no oof.csv / preds_test.csv on this machine")
        proto = protocol(base["protocol"])
        if proto["hash"] != base["protocol_hash"]: fail(f"{base['protocol']} changed since {a.base} ran; re-run the base")
        data_hash = base["data_hash"]
    else:
        cfg = compose(overrides)
        proto = protocol(cfg.protocol)
        manifest_path = ROOT / "data" / "manifests" / "dataset.yaml"
        import yaml
        manifest = yaml.safe_load(manifest_path.read_text()) if manifest_path.exists() else {}
        ok, msg = mod("evaluation.checks").data_usage(manifest, list(cfg.data.get("files", [])))
        if not ok: fail(f"data usage: {msg}")
        data_hash = data_identity(manifest, list(cfg.data.get("files", [])))
        validity(st, cfg, overrides, proto, data_hash)
    ref_ids = None
    if base:
        import pandas as pd; ref_ids = pd.read_csv(bdir / "preds_test.csv").iloc[:, 0]
    elif cfg.data.get("sample_submission") and (ROOT / cfg.data.sample_submission).exists():
        import pandas as pd; ref_ids = pd.read_csv(ROOT / cfg.data.sample_submission).iloc[:, 0]

    rid = new_id("R"); rdir = ROOT / "artifacts" / "runs" / rid; snap = rdir / "snapshot"
    shutil.copytree(ROOT / "src", snap / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "configs", snap / "configs")
    if a.script:
        (rdir / "script.py").write_text(stdin_text(what="the script"))
        cmd = [sys.executable, str(rdir / "script.py")]; shown = f"python script.py  (saved in {rid})"
    else:
        cmd = [sys.executable, "-m", f"{pkg()}.train", *overrides]; shown = f"python -m {pkg()}.train " + " ".join(overrides)
    model = None if a.script else next((o.split("=", 1)[1] for o in overrides if o.startswith("model=")), default_choice("model"))
    env = {**os.environ, "RESEARCH_RUN_ID": rid, "RESEARCH_RUN_DIR": str(rdir), "PYTHONPATH": str(snap / "src"),
           **({"RESEARCH_BASE_RUN": base["id"], "RESEARCH_BASE_DIR": str(bdir)} if base else {})}
    t0 = time.time()
    with open(rdir / "log.txt", "w") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        append("run_start", rid, e=e["id"], command=shown, overrides=overrides,
               code={"commit": git("rev-parse", "HEAD").strip()[:12], "tree": hash_tree(ROOT / "src", ROOT / "configs")},
               protocol=proto["id"], protocol_hash=proto["hash"], data_hash=data_hash,
               host=socket.gethostname(), pid=proc.pid, model=model, **({"base": base["id"]} if base else {}))
        rc = proc.wait()
    m = score_run(rdir, proto, ref_ids, bdir) if rc == 0 else {}       # the CLI scores every run
    status = "succeeded" if rc == 0 and m.get("alignment", "ok") == "ok" else "failed"
    tail = (rdir / "log.txt").read_text().strip().splitlines()[-4:]
    arts = {f.name: hash_file(f) for f in rdir.iterdir() if f.is_file() and f.name != "log.txt"}
    append("run_end", rid, status=status, score=m.get("score"), metrics=m,
           resources={"seconds": round(time.time() - t0, 1),
                      "max_rss_mb": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024)},
           artifacts=arts, error=None if status == "succeeded" else (m.get("alignment") if rc == 0 else f"exit {rc}"),
           **({"public_only": m.get("public_only")} if base else {}))
    print(f"{rid} {status} in {time.time() - t0:.0f}s" + (f"  score {m['score']:.5f}" if m.get("score") is not None else "")
          + (f"  public-only (validation predictions unchanged from {base['id']})" if m.get("public_only") else ""))
    if status == "failed": print(f"  error: {m.get('alignment') if rc == 0 else f'exit {rc}'}")
    if (m.get("drift") or {}).get("notable"):
        print("  note: test predictions sit elsewhere than validation predictions: "
              + ", ".join(f"{k} {v}" for k, v in m["drift"].items() if k != "notable"))
    for line in tail[-(2 if status == "succeeded" else 4):]: print("  " + line[:150])
    print(f"  full log: artifacts/runs/{rid}/log.txt")
    if status == "failed": sys.exit(1)


# --------------------------------------------------------------------- closing and promoting
def cmd_close(a):
    st = derive()
    e = st.experiments.get(a.experiment) or fail(f"unknown experiment {a.experiment}")
    if e["closed"]: fail(f"{a.experiment} is already closed")
    reason = stdin_text(CAP_SHORT, "a reason for the verdict")
    runs = [st.runs[r] for r in e["runs"] if st.runs[r]["status"] == "succeeded"]
    append("verdict", None, q=e["q"], value=a.verdict, evidence=[r["id"] for r in runs], reason=reason, e=e["id"])
    append("close", e["id"])
    print(f"{e['id']} closed; {e['q']} -> {a.verdict}")
    axis = st.questions[e["q"]]["axis"]
    if runs and all(r.get("base") for r in runs) and axis != "postprocess":
        qev = next(x["id"] for x in st.events if x["type"] == "question" and x["ref"] == e["q"])
        print(f"  note: {e['id']} only post-processed predictions (--base) but {e['q']} is on `{axis}`; "
              f"if `postprocess` fits, relabel it: amend {qev} --set axis=postprocess")
    if a.changed:
        if not runs: fail("no succeeded run to build a solution from")
        # scores from different protocols are not comparable: mint from the primary protocol's runs if any,
        # otherwise from the runs that share the latest run's protocol
        same = ([r for r in runs if r["protocol"] == project().get("primary_protocol")]
                or [r for r in runs if r["protocol_hash"] == runs[-1]["protocol_hash"]])
        proto = protocol(same[-1]["protocol"])
        scored = [r for r in same if r.get("score") is not None] or same
        best_run = scored[0]
        for r in scored[1:]:
            if better(proto["direction"], r["score"], best_run["score"]): best_run = r
        vid = new_id("V")
        append("solution", vid, e=e["id"], parents=[e["compare"] or st.best()] if (e["compare"] or st.best()) else [],
               run=best_run["id"], code=best_run["code"], protocol=best_run["protocol"],
               protocol_hash=best_run["protocol_hash"], data_hash=best_run["data_hash"], score=best_run.get("score"),
               external=a.external, pretrained=a.pretrained)
        print(f"  minted {vid} (score {best_run.get('score')})"); ident(vid)
    st = derive(); left = remaining(st)
    if left is not None: print(f"  assignment: {left:.0f} min {'left' if left >= 0 else 'over'} ({st.active_assignment(agent())['kind']})")
    nxt = next_candidate(st)
    if nxt: print(f"  next open: {nxt}")

def cmd_promote(a):
    st = derive()
    v = st.solutions.get(a.solution) or fail(f"unknown solution {a.solution}")
    reason = stdin_text(CAP_SHORT, "a one-line rationale")
    if st.suspect(v["id"]): fail(f"{v['id']} depends on something invalidated")
    if not any(x["protocol_hash"] == v["protocol_hash"] and x["data_hash"] == v["data_hash"] for x in st.validity):
        fail("the validity check has not run for this protocol and data")
    live = [p for p in st.promotions if not p.get("retracted")]
    e = st.experiments[v["e"]]; axis = st.questions[e["q"]]["axis"]
    evidence = None
    if live:                                             # the first promotion is the root baseline
        if not e.get("compare"): fail(f"{e['id']} declared no comparison before its runs; exploratory results cannot promote")
        if len(live) == 1 and len(st.model_drafts()) < 3:
            fail(f"draft at least 3 model families before refining: ran {sorted(st.model_drafts()) or 'none'} besides the baseline")
        c = st.solutions[e["compare"]]
        p = project(); policy = p.get("promotion_judge")
        if policy not in JUDGES: fail(f"set promotion_judge in research/project.md to one of {', '.join(JUDGES)}")
        local, public = judge(st, v, c, p)
        if policy == "local": deciding = [local]
        elif policy == "public_when_scored": deciding = [public if public[0] != "unmeasured" else local]
        else: deciding = [j for j in (local, public) if j[0] != "unmeasured"]
        if any(j[0] == "unset" for j in deciding):
            fail("public scores decide here: set contest.public_noise in research/project.md (the public gap between two seeds of one recipe)")
        wins = [j for j in deciding if j[0] == "win"]
        if not wins or any(j[0] == "lose" for j in deciding):
            fail(f"{v['id']} vs {c['id']} under promotion_judge={policy}: local {local[0]} ({local[1]}); public {public[0]} ({public[1]})")
        evidence = "+".join(n for n, j in (("local", local), ("public", public)) if j in wins)
    append("promote", None, v=v["id"], replaced=st.best(), compare=e.get("compare"), axis=None if not live else axis,
           evidence=evidence, reason=reason)
    print(f"{v['id']} promoted" + (f" on {evidence} evidence" if evidence else "") + (f", replacing {st.best()}" if st.best() else " (root)"))


# --------------------------------------------------------------------- contest
def cmd_submit(a):
    st = derive(); p = project(); c = p.get("contest", {})
    v = st.solutions.get(a.solution) or fail(f"unknown solution {a.solution}")
    asg = st.active_assignment(agent()) or fail("no assignment of yours: submissions need the user's authorisation")
    used = sum(1 for s in st.submissions if s.get("assignment") == asg["id"])
    if used >= (asg.get("submissions") or 0): fail(f"assignment {asg['id']} allows {asg.get('submissions') or 0} submissions; {used} used")
    q = c.get("submission_quota")
    if q:
        inwin = st.quota_used(c.get("quota_window_hours", 24), c.get("failed_submissions_count", False))
        if len(inwin) >= q:
            reset = parse_t(min(s["t"] for s in inwin)) + timedelta(hours=c.get("quota_window_hours", 24))
            fail(f"contest quota {q} per {c.get('quota_window_hours', 24)}h used; next slot {iso(reset)}")
    if st.suspect(v["id"]): fail(f"{v['id']} is suspect")
    if v.get("external") and not c.get("external_data_allowed", False): fail("this solution uses external data; the rules forbid it")
    if v.get("pretrained") and not c.get("pretrained_allowed", True): fail("this solution uses pretrained weights; the rules forbid it")
    sys.path.insert(0, str(ROOT / "src"))
    sub_mod = __import__(f"{pkg()}.submission", fromlist=["x"]); checks = __import__(f"{pkg()}.evaluation.checks", fromlist=["x"])
    r = st.runs[v["run"]]
    while r.get("base"): r = st.runs[r["base"]]           # the configuration the solution was trained with
    cfg = compose(r.get("overrides") or [])
    out = Path(a.file) if a.file else ROOT / "artifacts" / "submissions" / f"{v['id']}_{now():%Y%m%dT%H%M%S}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not a.file:
        pr = protocol(v["protocol"])
        sub, sample = sub_mod.build(ROOT / "artifacts" / "runs" / v["run"] / "preds_test.csv", ROOT / cfg.data.sample_submission,
                                    out, kind=cfg.data.get("submission", "value"), classes=pr.get("classes"),
                                    threshold=pr.get("threshold", 0.5))
    else:
        import pandas as pd; sub, sample = pd.read_csv(out), pd.read_csv(ROOT / cfg.data.sample_submission)
    ok, msg = checks.submission_format(sub, sample)
    if not ok: fail(f"submission format: {msg}")
    if a.check: print(f"OK: {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out} passes all submission checks"); return
    append("submit", None, v=v["id"], file=str(out.relative_to(ROOT)) if out.is_relative_to(ROOT) else str(out),
           hash=hash_file(out), recipe=protocol(v["protocol"]).get("submission_recipe"), assignment=asg["id"])
    print(f"recorded submission of {v['id']}: upload {out.name}, then `score {v['id']} --public <x>`")

def cmd_score(a):
    st = derive()
    if not any(s["v"] == a.solution and s.get("public") is None for s in st.submissions):
        fail(f"no unscored submission of {a.solution}")
    scale = project().get("contest", {}).get("public_scale", 1)
    append("score", None, v=a.solution, public=a.public, public_norm=a.public / scale)
    print(f"{a.solution} public {a.public}")

def cmd_final(a):
    st = derive()
    for v in a.solutions:
        if v not in st.solutions: fail(f"unknown solution {v}")
    append("final", None, vs=a.solutions); print("final nominations: " + " ".join(a.solutions))


# --------------------------------------------------------------------- corrections
def cmd_amend(a):
    st = derive()
    target = next((e for e in st.events if e["id"] == a.event), None) or fail(f"unknown event {a.event}")
    sets = dict(s.split("=", 1) for s in (a.set or []))
    bad = set(sets) & (rlog.PROTECTED | {"compare"})
    if bad: fail(f"{sorted(bad)} cannot be amended: invalidate the run and re-run instead")
    if a.retract and target["type"] != "promote": fail("only promotions can be retracted")
    append("amend", None, target=a.event, set=sets, retract=a.retract, reason=stdin_text(CAP_SHORT, "a reason"))
    print(f"amended {a.event}")

def cmd_invalidate(a):
    append("invalidate", a.ref, reason=stdin_text(CAP_SHORT, "a reason"))
    st = derive(); hit = [v for v in st.solutions if st.suspect(v)]
    print(f"invalidated {a.ref}; suspect now: {', '.join(hit) or 'none'}")

def cmd_manifest(a):
    import yaml
    path = ROOT / "data" / "manifests" / "dataset.yaml"
    m = yaml.safe_load(path.read_text()) if path.exists() else {}
    files = m.get("files") or {}
    path.parent.mkdir(parents=True, exist_ok=True)       # git does not keep the empty data/manifests/
    for f in sorted((ROOT / "data" / "raw").glob("*")):
        if f.is_file():
            entry = files.get(f.name) or {}
            entry.update({"bytes": f.stat().st_size, "hash": hash_file(f)}); entry.setdefault("role", None)
            files[f.name] = entry
    path.write_text(yaml.safe_dump({"files": files}, sort_keys=True))
    print(f"{len(files)} file(s) in the manifest; set role: used | declined (+ reason) for any that are null")


# --------------------------------------------------------------------- reading
def resources_line():
    mem = ""
    try:
        info = dict(l.split(":", 1) for l in open("/proc/meminfo"))
        mem = f"mem {int(info['MemAvailable'].split()[0]) / 1e6:.1f}/{int(info['MemTotal'].split()[0]) / 1e6:.1f} GB free"
    except Exception: pass
    du = shutil.disk_usage(ROOT)
    gpu = "gpu yes" if shutil.which("nvidia-smi") else "gpu none"
    return f"{socket.gethostname()}  cores {os.cpu_count()}  {mem}  disk {du.free / 1e9:.0f} GB free  {gpu}  py {platform.python_version()}"

def cmd_status(a):
    st = derive(); p = project(); c = p.get("contest", {}); env = rlog.env_stamp()
    asg = st.active_assignment(agent()); left = remaining(st)
    print(f"assignment  {asg['id'] + '  ' + (f'{left:.0f} min left' if left is not None else 'no time limit') + '  (' + asg['kind'] + ')' if asg else 'none'}")
    oth = others_line(st)
    if oth: print(f"others      {oth}")
    b = st.best()
    if b:
        pub = public_of(st, b)
        ev = next((p.get("evidence") for p in reversed(st.promotions) if p["v"] == b and not p.get("retracted")), None)
        print(f"best        {b}  local {st.solutions[b]['score']:.5f}" + (f"  public {pub}" if pub is not None else "")
              + (f"  (promoted on {ev} evidence)" if ev else ""))
    else:
        print("best        none")
    sus = [v for v in st.solutions if st.suspect(v)]
    if sus: print(f"suspect     {', '.join(sus)}")
    print(f"judge       {p.get('promotion_judge') or 'UNSET (promote refuses)'}  primary {p.get('primary_protocol')}  "
          f"noise local {p.get('local_noise') or 0} / public {c.get('public_noise')}")
    fr = st.frontier()
    print("frontier    " + "  ".join(f"{ax} {len(f['open'])}/{f['tested']}" for ax, f in fr.items()) + "   (open/tested)")
    nxt = next_candidate(st)
    if nxt: print(f"next open   {nxt}")
    k = p.get("stagnation_k", 6); streak, began = st.stall(k)
    print(f"stagnation  {len(streak)}/{k} comparisons since the last promotion or review"
          + ("  -> stalled: run `brief` and an outside review (see `new E`)" if began else ""))
    if st.submissions: print(f"agreement   {agreement_line(st)}")
    if c.get("submission_quota"):
        used = len(st.quota_used(c.get("quota_window_hours", 24), c.get("failed_submissions_count", False)))
        print(f"quota       {c['submission_quota'] - used}/{c['submission_quota']} left in {c.get('quota_window_hours', 24)}h window")
    if c.get("deadline") and c.get("started_at"):
        s0, d0 = parse_t(c["started_at"]), parse_t(c["deadline"])
        if now() >= s0 + 0.9 * (d0 - s0) and not st.finals: print("final       90% of contest time elapsed: nominate with `final V-...`")
    live = [r for r in st.runs.values() if r["status"] == "running"]
    if live: print("running     " + ", ".join(f"{r['id']}@{r['host']}" + (f" ({r['by']})" if r.get("by") else "") for r in live))
    if selftest_stale(st): print("selftest    tools/ has no passing selftest: `run` refuses until `selftest` passes")
    open_f = [q for q in st.questions.values() if q.get("origin") == "protocol-check" and not q["verdicts"]]
    if open_f:
        mine = [q for q in open_f if q.get("protocol") in (p.get("primary_protocol"), None)] or open_f
        high = [q for q in mine if q.get("severity") == "high"]; top = (high or mine)[0]
        print(f"validity    {len(mine)} open finding(s), {len(high)} high: {top['id']} {top['text'][:90]}")
    print(f"resources   {resources_line()}")
    for n in [n for n in st.notes if n["kind"] == "directive"][-3:]:
        print("directive   " + (f"[{n['by']}] " if n.get("by") else "") + n["text"][:110])
    envn = [n for n in st.notes if n["kind"] == "environment"]
    for n in envn[-3:]:
        print(f"environment {'' if n['env'] == env else '[recheck] '}{n['text'][:100]}")
    man = ROOT / "data" / "manifests" / "dataset.yaml"
    if man.exists():
        import yaml
        files = (yaml.safe_load(man.read_text()) or {}).get("files") or {}
        gone = [n for n, e in files.items() if (e or {}).get("role") != "declined" and not (ROOT / "data" / "raw" / n).exists()]
        if gone: print(f"data        missing on this machine: {', '.join(gone[:5])}")
    if st.corrupt: print(f"log         {st.corrupt} unreadable line(s) skipped")
    if a.full:
        for q in st.questions.values(): print("  " + fmt_q(st, q))

def cmd_show(a):
    st = derive(); i = a.id
    ent = (st.questions.get(i) or st.experiments.get(i) or st.runs.get(i) or st.solutions.get(i) or st.assignments.get(i))
    if not ent: fail(f"unknown id {i}")
    skip = {"env", "verdicts", "type", "ref", "artifacts", "metrics", "features"}
    print("  ".join(f"{k}={v}" for k, v in ent.items() if k not in skip and v not in (None, [], {}, ""))[:900])
    if i in st.questions:
        for v in st.verdicts(i): print(f"  {v['t'][:16]} {v['value']:11s} {v.get('reason', '')[:110]}")
        best = st.best()
        v = st.latest_verdict(i)
        if v and best and v.get("e"):
            vs = st.solutions[best]; runs = [st.runs[r] for r in v.get("evidence", []) if r in st.runs]
            if runs and runs[0]["protocol_hash"] != vs["protocol_hash"]: print("  scope: latest verdict used a different protocol than the current best")
            base = st.experiments[v["e"]].get("compare")
            if base and base != best: print(f"  scope: latest verdict compared against {base}; current best is {best}")

def cmd_search(a):
    st = derive()
    for q in related(st, " ".join(a.terms), n=10):
        if not a.axis or q["axis"] == a.axis: print(fmt_q(st, q))

def cmd_brief(a):
    """Material for an outside review of the search; hand it to the investigate subagent."""
    import collections
    st = derive(); p = project(); b = st.best(); streak, began = st.stall(p.get("stagnation_k", 6))
    out = ["# Review brief", "",
           "You are reviewing a machine-learning contest search with fresh eyes. Critique the current approach: what does "
           "it assume, what has not been tried, which rejected ideas deserve another look. Then search how others solved "
           "similar problems. Return new ideas, one per line, as `axis | question | source` (axis one of "
           + ", ".join(AXES) + "); give a URL, arXiv id or DOI as the source of any idea from outside.", ""]
    pm = ROOT / "research" / "project.md"; text = pm.read_text() if pm.exists() else ""
    out += ["## Task", (text.split("---", 2)[2] if text.count("---") >= 2 else text).strip()[:1500], "", "## Best"]
    if b:
        v = st.solutions[b]; q = st.questions[st.experiments[v["e"]]["q"]]; pub = public_of(st, b)
        out.append(f"{b}: local {v['score']:.5f} under {v['protocol']}" + (f", public {pub}" if pub is not None else "")
                   + f"; from {q['id']} [{q['axis']}] {q['text']}")
        chain, r = [], st.runs.get(v["run"])
        while r: chain.append(f"{r['id']}: {r['command']}"); r = st.runs.get(r.get("base"))
        out.append("recipe: " + "  <-  ".join(chain))
    else:
        out.append("none yet")
    out += ["", "## Judge", f"promotion_judge {p.get('promotion_judge')}, primary protocol {p.get('primary_protocol')}, "
            f"noise local {p.get('local_noise') or 0} / public {p.get('contest', {}).get('public_noise')}", "", "## Search so far"]
    out.append("  ".join(f"{ax} {len(f['open'])} open / {f['tested']} tested" for ax, f in st.frontier().items()))
    if began:
        axes = collections.Counter(st.questions[e["q"]]["axis"] for e in streak)
        out.append(f"stalled since {began[5:16]}: {len(streak)} comparisons without a promotion, on "
                   + ", ".join(f"{ax} {n}" for ax, n in axes.most_common()))
    out += ["", "## Recent verdicts (newest last)"]
    for v in [e for e in st.events if e["type"] == "verdict" and e["q"] in st.questions][-15:]:
        q = st.questions[v["q"]]; out.append(f"- [{q['axis']}] {q['text'][:110]} -> {v['value']}: {v.get('reason', '')[:160]}")
    out += ["", "## Rejected ideas whose conditions changed since"]
    for qid in st.retest_candidates() or []:
        q = st.questions[qid]; v = q["verdicts"][-1]
        out.append(f"- {qid} [{q['axis']}] {q['text'][:110]} (rejected {v['t'][:10]}: {v.get('reason', '')[:120]})")
    if not st.retest_candidates(): out.append("none")
    out += ["", "## Open validity findings"]
    vf = [q for q in st.questions.values() if q.get("origin") == "protocol-check" and not q["verdicts"]]
    out += [f"- {q['id']} [{q.get('severity', '?')}] {q['text'][:150]}" for q in sorted(vf, key=lambda q: q.get("severity") != "high")] or ["none"]
    out += ["", "## Open questions (newest first)"]
    out += [f"- {q['id']} [{q['axis']}] {q['text'][:110]}" for q in [q for q in st.questions.values() if not q["verdicts"]][-10:][::-1]] or ["none"]
    print("\n".join(out))

def cmd_report(a):
    st = derive(); b = st.best()
    print("# Report\n")
    print(f"**Best:** {b} (local {st.solutions[b]['score']:.5f})\n" if b else "**Best:** none\n")
    subs = [s for s in st.submissions if s.get("public") is not None]
    if subs:
        print("| submitted | local | public |\n| --- | --- | --- |")
        for s in subs: print(f"| {s['v']} | {st.solutions[s['v']]['score']:.5f} | {s['public']} |")
        print(f"\nAgreement on declared comparisons: {agreement_line(st)}.\n")
    print("## Questions by axis\n")
    for ax in AXES:
        qs = [q for q in st.questions.values() if q["axis"] == ax]
        if not qs: continue
        print(f"**{ax}**")
        for q in qs:
            v = st.latest_verdict(q["id"])
            print(f"- {q['text']} — {v['value'] + ': ' + v.get('reason', '') if v else 'open'}")
        print()
    for kind in ("directive", "environment", "framework_issue"):
        ns = [n for n in st.notes if n["kind"] == kind]
        if ns:
            print(f"## {kind.replace('_', ' ').title()}s\n"); [print(f"- {n['t'][:10]} {n['text']}") for n in ns]; print()

def cmd_reconcile(a):
    st = derive(); host = socket.gethostname(); n = 0
    for r in st.runs.values():
        if r["status"] != "running": continue
        if r["host"] != host: print(f"{r['id']} runs on {r['host']}: can't verify from here"); continue
        alive = Path(f"/proc/{r['pid']}").exists()
        if not alive:
            append("run_end", r["id"], status="failed", error="process gone (reconciled)"); n += 1
            print(f"{r['id']} was not running: marked failed")
    print(f"reconciled {n} run(s)")

def cmd_worktree(a):
    """A checkout for a parallel agent: its own code branch, sharing the main checkout's log, runs, data and .venv."""
    main = rlog.main_root()
    if main != ROOT: fail("create worktrees from the main checkout")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", a.name): fail("a worktree name uses letters, digits and - _ .")
    path = main.parent / f"{main.name}-{a.name}"
    log = main / "research" / "log.jsonl"
    if subprocess.run(["git", "ls-files", "--error-unmatch", "research/log.jsonl"], cwd=main, capture_output=True).returncode:
        fail("commit research/log.jsonl in the main checkout first: worktrees share it, so git must already track it")
    if not path.exists():
        branch = ([a.name] if git("branch", "--list", a.name).strip() else ["-b", a.name])
        r = subprocess.run(["git", "worktree", "add", str(path), *branch], cwd=main, capture_output=True, text=True)
        if r.returncode: fail("git worktree add failed: " + r.stderr.strip()[-300:])
    # the shared paths are links inside the worktree; keep them out of git whatever the project's .gitignore says
    # (excludes never touch tracked files, so the main checkout's tracked log is unaffected)
    excl = Path(git("rev-parse", "--path-format=absolute", "--git-common-dir").strip()) / "info" / "exclude"
    have = excl.read_text().splitlines() if excl.exists() else []
    missing = [x for x in ("/artifacts", "/data/raw", "/.venv", "/research/log.jsonl") if x not in have]
    if missing: excl.parent.mkdir(parents=True, exist_ok=True); excl.write_text("\n".join(have + missing) + "\n")
    for rel, target in {"research/log.jsonl": log, "artifacts": main / "artifacts", "data/raw": main / "data" / "raw",
                        ".venv": main / ".venv"}.items():
        if rel == ".venv" and not target.exists(): continue
        if rel in ("artifacts", "data/raw"): target.mkdir(parents=True, exist_ok=True)
        dst = path / rel
        if dst.is_symlink():
            if dst.resolve() == target.resolve(): continue
            dst.unlink()
        elif dst.exists():
            if rel != "research/log.jsonl": fail(f"{dst} exists and is not a link to the main checkout; move it away first")
            # the branch's checked-out copy of the log gives way to the shared one; git stops tracking changes to it here
            subprocess.run(["git", "update-index", "--skip-worktree", rel], cwd=path, capture_output=True); dst.unlink()
        dst.parent.mkdir(parents=True, exist_ok=True); dst.symlink_to(target)
    print(f"worktree {path} (branch {a.name}): its own code; log, runs, data and .venv shared with {main}"); ident(path)
    print(f"  start an agent there: ./launch.sh attended opus --worktree {a.name}   (or cd there and start any agent)")

def cmd_selftest(a):
    h = tools_hash()
    rc = subprocess.call([sys.executable, str(ROOT / "tools" / "selftest" / "run.py")])
    if rc == 0 and tools_hash() == h:
        append("selftest", None, tools=h); print(f"recorded: tools/ {h} passes the selftest")
    sys.exit(rc)


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(prog="research.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    x = sp.add_parser("ideas"); x.add_argument("--origin", default="agent", choices=["agent", "user", "review"])
    x.add_argument("-q", "--quiet", action="store_true", help="print only the new IDs")
    x = sp.add_parser("new"); x.add_argument("kind", choices=["A", "E"]); x.add_argument("question", nargs="?")
    x.add_argument("-q", "--quiet", action="store_true", help="print only the new ID")
    x.add_argument("--compare"); x.add_argument("--until"); x.add_argument("--budget", default="target", choices=["target", "cap"])
    x.add_argument("--submissions", type=int, default=0)
    x = sp.add_parser("run"); x.add_argument("experiment"); x.add_argument("--script", action="store_true")
    x.add_argument("--base", metavar="R-ID", help="post-process this run's predictions (with --script; the CLI scores the result)")
    x.add_argument("rest", nargs="*", help="config overrides, best given after --")
    x = sp.add_parser("close"); x.add_argument("experiment"); x.add_argument("--verdict", required=True, choices=VERDICTS)
    x.add_argument("-q", "--quiet", action="store_true", help="print only the minted solution ID")
    x.add_argument("--changed", action="store_true"); x.add_argument("--external", action="store_true"); x.add_argument("--pretrained", action="store_true")
    x = sp.add_parser("verdict"); x.add_argument("question"); x.add_argument("--value", required=True, choices=VERDICTS)
    x.add_argument("--evidence", nargs="*")
    x = sp.add_parser("promote"); x.add_argument("solution")
    x = sp.add_parser("submit"); x.add_argument("solution"); x.add_argument("--file"); x.add_argument("--check", action="store_true")
    x = sp.add_parser("score"); x.add_argument("solution"); x.add_argument("--public", type=float, required=True)
    x = sp.add_parser("final"); x.add_argument("solutions", nargs="+")
    x = sp.add_parser("note"); x.add_argument("--kind", required=True, choices=["directive", "environment", "framework_issue"])
    x = sp.add_parser("amend"); x.add_argument("event"); x.add_argument("--set", nargs="*"); x.add_argument("--retract", action="store_true")
    x = sp.add_parser("invalidate"); x.add_argument("ref")
    sp.add_parser("manifest")
    x = sp.add_parser("status"); x.add_argument("--full", action="store_true")
    x = sp.add_parser("show"); x.add_argument("id")
    x = sp.add_parser("search"); x.add_argument("terms", nargs="+"); x.add_argument("--axis", choices=AXES)
    sp.add_parser("report"); sp.add_parser("brief"); sp.add_parser("reconcile"); sp.add_parser("selftest")
    x = sp.add_parser("validity", help="run or compare the validity check per protocol")
    x.add_argument("protocols", nargs="*"); x.set_defaults(rest=[])
    x = sp.add_parser("worktree", help="a checkout for a parallel agent"); x.add_argument("name")
    x.add_argument("-q", "--quiet", action="store_true", help="print only the worktree path")
    argv = sys.argv[1:]                 # options may follow the ID; only what comes after -- is a config override
    argv, extra = (argv[:argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, [])
    a = ap.parse_args(argv)
    if hasattr(a, "rest"): a.rest = list(a.rest) + extra
    elif extra: fail(f"{a.cmd} takes no config overrides")
    if getattr(a, "quiet", False):
        global QUIET; QUIET = True; sys.stdout = open(os.devnull, "w")
    if a.cmd == "new" and a.kind == "E" and not a.question: fail("new E needs a question: new E Q-XXXXXX")
    globals()[f"cmd_{a.cmd}"](a)

if __name__ == "__main__":
    main()
