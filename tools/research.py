#!/usr/bin/env python3
"""research.py -- the only writer of research/log.jsonl.

Free text (instructions, ideas, reasons) is read from stdin through a quoted heredoc:
    python tools/research.py ideas <<'EOF'
    model | CatBoost with native categoricals | kaggle.com/...
    EOF
"""
from __future__ import annotations

import argparse, hashlib, json, os, platform, re, resource, shutil, signal, socket, subprocess, sys, time
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rlog
from rlog import ROOT, AXES, VERDICTS, agent, append, derive, iso, now, parse_t, hash_file, hash_tree, new_id, tools_hash

CAP_LINE, CAP_SHORT = 200, 300


# --------------------------------------------------------------------- helpers
def fail(msg):
    # with --quiet, stdout carries only a minted ID for `X=$(...)`: a refusal there would become the next command's ID
    print(f"REFUSED: {msg}", file=sys.__stderr__ if QUIET else sys.__stdout__); sys.exit(1)

def ident(x):
    """With --quiet, a minted ID (or path) is all a command prints, so scripts can capture it."""
    if QUIET: print(x, file=sys.__stdout__)
QUIET = False

SRC = ROOT / "src"           # the package code the CLI imports; a run's supervisor points it at the run's snapshot

def pkg() -> str:
    found = [p.parent.name for p in SRC.glob("*/train.py")]
    if len(found) != 1: fail(f"expected one package with train.py under src/, found {found}")
    return found[0]

def mod(name: str):
    """A module of the project package, e.g. mod("evaluation.metrics")."""
    import importlib
    sys.path.insert(0, str(SRC))
    return importlib.import_module(f"{pkg()}.{name}")

def project() -> dict:
    import yaml
    p = ROOT / "research" / "project.md"
    if not p.exists(): return {}
    parts = p.read_text().split("---")
    return (yaml.safe_load(parts[1]) or {}) if len(parts) >= 3 else {}

def stdin_text(cap=None, what="text", required=True) -> str:
    """Free text from stdin (a heredoc). An agent's shell may give commands a stdin that stays open and silent: wait a
    few seconds for text to start, then treat it as empty, instead of blocking until the tool's timeout."""
    import select
    t = ""
    if not sys.stdin.isatty() and select.select([sys.stdin], [], [], 3)[0]: t = sys.stdin.read().strip()
    if required and not t:                     # show the very command again, with the heredoc it lacked
        import shlex
        fail(f"{what} required on stdin. Run it as:\n  python tools/research.py {shlex.join(sys.argv[1:])} <<'EOF'\n  <{what}>\n  EOF")
    if cap and len(t) > cap: fail(f"{what} is {len(t)} characters; the limit is {cap}. Say it shorter")
    return t

def unknown(st, kind, i):
    """Refuse an ID that doesn't exist, showing where real ones come from and the agent's own open ones: agents tend
    to type the next ID before the command that makes it has printed one."""
    me = agent()
    if kind == "experiment":
        mine = [f"{e['id']} ({st.questions[e['q']]['text'][:40]})" for e in st.experiments.values()
                if not e.get("closed") and e.get("by") == me and e["q"] in st.questions][-6:]
    else:
        mine = [f"{q['id']} ({q['text'][:40]})" for q in st.questions.values() if q.get("by") == me and not q["verdicts"]][-6:]
    fail(f"unknown {kind} {i}. IDs come from the command that makes them, e.g. "
         "E=$(python tools/research.py new E Q-… -q)" + (f". Your open {kind}s: " + ", ".join(mine) if mine else ""))

def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout

def compose_fixing(overrides):
    """(config, overrides as used): an override of a key the config lacks (`key=v`) or already has (`+key=v`) becomes
    `++key=v`, which sets it either way, so agents needn't know Hydra's prefixes."""
    ov = list(overrides)
    for _ in range(len(ov) + 1):
        try: return compose(ov), ov
        except Exception as ex:
            m = re.search(r"Could not override '([\w.]+)'|already at '([\w.]+)'", str(ex))
            key = m and (m.group(1) or m.group(2))
            i = next((i for i, o in enumerate(ov) if key and override_key(o) == key and not o.startswith("++")), None)
            if i is None: raise
            ov[i] = "++" + ov[i].lstrip("+")
    raise RuntimeError("overrides could not be composed")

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

def minutes_left(x):
    """Minutes until an assignment ends (negative once over); None without a time limit."""
    return (parse_t(x["until"]) - now()).total_seconds() / 60 if x and x.get("until") else None

def remaining(st):
    return minutes_left(st.active_assignment(agent()))

def subs_used(st, aid) -> int:
    """Submissions counted against an assignment: not withdrawn, not failed."""
    return sum(1 for s in st.submissions if s.get("assignment") == aid and not s.get("withdrawn") and not s.get("failed"))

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
    """Other agents sharing this log and their live assignments (their runs are listed with everyone's)."""
    me = agent(); latest, seen = {}, {}
    for x in st.assignments.values():
        if x.get("by") not in (None, me): latest[x["by"]] = x
    for e in st.events: seen[e.get("by")] = e["t"]          # an agent that stopped (a limit, a crash) goes quiet here
    out = []
    for by, x in sorted(latest.items()):
        left = minutes_left(x)
        if left is None or left > 0:
            out.append(f"{by}: {x['id']} " + (f"{left:.0f} min left" if left is not None else "no time limit")
                       + f", last active {dur((now() - parse_t(seen[by])).total_seconds())} ago")
    return "; ".join(out)

def selftest_stale(st) -> bool:
    """True when tools/ differs from the code the last passing selftest ran on."""
    return not st.selftests or st.selftests[-1].get("tools") != tools_hash()

def tokens(s): return set(re.findall(r"[a-z0-9_]{3,}", (s or "").lower()))

def text_match(query: str, hay: str, inside=False) -> int:
    """How well a text matches a query: words they share; with inside, also each query word found within the text
    (so `45-90` or `severity_12` match inside longer strings)."""
    return len(tokens(query) & tokens(hay)) + (sum(w.lower() in (hay or "").lower() for w in query.split()) if inside else 0)

def related(st, text, exclude=(), n=4, inside=False, axis=None):
    """The questions most like a text (their text, source and verdict reasons), best first."""
    scored = [(text_match(text, q["text"] + " " + (q.get("source") or "") + " " + " ".join(v.get("reason", "") for v in q["verdicts"]), inside),
               q["t"], q) for q in st.questions.values() if q["id"] not in exclude and (not axis or q["axis"] == axis)]
    return [q for s, _, q in sorted(scored, key=lambda x: (x[0], x[1]), reverse=True) if s][:n]

def fmt_q(st, q):
    v = st.latest_verdict(q["id"])
    return f"{q['id']} [{q['axis']}] {q['text'][:70]}" + (f"  -> {v['value']} ({v['t'][5:10]})" if v else "  -> open")


# --------------------------------------------------------------------- creating things
def cmd_new(a):
    st = derive()
    if a.kind == "A":
        text = stdin_text(what="the user's instruction")
        until = parse_until(a.until)
        aid = new_id("A")
        append("assign", aid, instruction=text, until=until, kind=a.budget, submissions=a.submissions)
        print(f"{aid}  until {until or '-'} ({a.budget})  submissions allowed {a.submissions}"); ident(aid)
        return
    q = st.questions.get(a.question) or unknown(st, "question", a.question)
    if a.compare and a.compare not in st.solutions: fail(f"unknown solution {a.compare}")
    _, began = st.stall(project().get("stagnation_k", 6), agent())
    if began and not endgame(st): print(f"note: {STALL_RULE}")
    eid = new_id("E")
    append("experiment", eid, q=q["id"], compare=a.compare)
    print(f"{eid} tests {q['id']} [{q['axis']}]" + (f", compared against {a.compare}" if a.compare else " (exploratory)")); ident(eid)
    already = [x["id"] for x in st.experiments.values() if x["q"] == q["id"] and not x["closed"]]
    if already: print(f"  note: {q['id']} already has open {', '.join(already)}: continue there, or close it (`--verdict skip` if abandoned)")
    for r in related(st, q["text"], exclude={q["id"]}, n=3): print("  related: " + fmt_q(st, r))

def cmd_ideas(a):
    st = derive(); made, rows, bad = [], [], []
    for line in stdin_text(what="ideas").splitlines():          # all lines checked first: a batch is saved whole or not
        if not line.strip(): continue                           # at all, so a resent batch can't duplicate its first half
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 2 or parts[0] not in AXES: bad.append(f"'{line[:60]}': expected 'axis | question | source', axis in {AXES}")
        elif len(parts[1]) > CAP_LINE: bad.append(f"'{parts[1][:40]}...' is longer than {CAP_LINE} characters")
        else: rows.append(parts)
    if bad: fail("nothing saved; fix these lines and send the whole batch again:\n  " + "\n  ".join(bad))
    for parts in rows:
        qid = new_id("Q")
        append("question", qid, text=parts[1], axis=parts[0], source=parts[2] if len(parts) > 2 and parts[2] else None,
               origin=a.origin)
        made.append((qid, parts[1]))
    for qid, text in made:
        print(f"{qid}  {text[:80]}"); ident(qid)
        for r in related(st, text, n=2): print("    similar: " + fmt_q(st, r))

def cmd_verdict(a):
    st = derive()
    if a.question not in st.questions: unknown(st, "question", a.question)
    reason = stdin_text(CAP_SHORT, "a reason")
    ev = append("verdict", None, q=a.question, value=a.value, evidence=a.evidence or [], reason=reason)
    print(f"{a.question} -> {a.value} ({ev['id']})")

def cmd_note(a):
    text = stdin_text({"directive": None, "message": 2 * CAP_SHORT}.get(a.kind, CAP_SHORT), "the note")
    ev = append("note", None, kind=a.kind, text=text); print(f"noted ({a.kind}) {ev['id']}; retire it later: amend {ev['id']} --retract <<'EOF' (and why)")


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
        env = {"OMP_WAIT_POLICY": "passive", **os.environ, "PYTHONPATH": str(ROOT / "src")}     # it may overlap runs
        import tempfile
        with tempfile.TemporaryFile("w+") as res_out:      # the result to a file, so a long one can't fill a pipe
            p = subprocess.Popen([sys.executable, "-m", f"{pkg()}.evaluation.validity", *overrides], cwd=ROOT, env=env,
                                 stdout=res_out, stderr=subprocess.PIPE, text=True)
            tail = []
            for line in p.stderr:                          # its progress passes through: a long check doesn't look hung
                if line.startswith("validity: "): print("  " + line.rstrip(), flush=True)
                else: tail = (tail + [line])[-60:]
            p.wait(); res_out.seek(0); stdout = res_out.read()
        if p.returncode: fail("validity check crashed:\n" + "".join(tail)[-1500:])
        res = json.loads(stdout.strip().splitlines()[-1])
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
    pids = a.protocols or sorted(p.stem for p in protocol_path("x").parent.glob("*.yaml"))
    manifest = load_manifest()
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
    if a.resume: return resume(a, st)
    if not a.experiment: fail("run needs an experiment: run E-... -- overrides  (or run --resume R-...)")
    e = st.experiments.get(a.experiment) or unknown(st, "experiment", a.experiment)
    if e["closed"]: fail(f"{a.experiment} is closed")
    if selftest_stale(st):
        fail("framework code (tools/) has no passing selftest: run `python tools/research.py selftest`")
    if git("status", "--porcelain", "--", "src", "configs"):
        fail("uncommitted changes in src/ or configs/. Commit them so the run has a code identity")
    gpu_guard_available()
    overrides = [x for x in a.rest if x != "--"]
    bad = [o for o in overrides if "=" not in o and not o.startswith("~")]
    if bad: fail(f"after -- only key=value settings ({' '.join(bad)} isn't one); put options like -q before --")
    script = stdin_text(what="the script") if a.script else None
    like = None
    if a.like:                        # a variant: R's command, script and inputs, with these overrides on top
        like = st.runs.get(a.like) or fail(f"unknown run {a.like}")
        if script is None and like["command"].startswith("python script.py"):
            f = RUNS / like["id"] / "script.py"
            script = f.read_text() if f.exists() else fail(f"{a.like}'s script.py isn't on this machine")
        if not a.base and like.get("base"): a.base = ",".join(like.get("bases") or [like["base"]])
        keys = {override_key(o) for o in overrides}
        overrides = [o for o in like.get("overrides") or [] if override_key(o) not in keys] + overrides
    sys.path.insert(0, str(ROOT / "src"))
    combos = sweep_combos(a.sweep)
    for extra in combos if len(combos) > 1 and not a.base else []:   # check every combination before queueing any
        keys = {override_key(o) for o in extra}
        try: compose_fixing([o for o in overrides if override_key(o) not in keys] + extra)
        except Exception as ex: fail(f"--sweep {' '.join(extra)}: {str(ex).splitlines()[0][:200]}")
    rids = []
    for extra in combos:              # one run per combination of swept values (just one without --sweep)
        keys = {override_key(o) for o in extra}
        rids.append(queue_run(derive(), e, a, [o for o in overrides if override_key(o) not in keys] + extra, script, like))
    launched(rids, a)

def sweep_combos(sweeps) -> list[list[str]]:
    """--sweep key=a,b,c (repeatable): every combination, as lists of overrides; [[]] without --sweep."""
    import itertools
    axes = []
    for sw in sweeps or []:
        k, _, vals = sw.partition("=")
        if not k or not vals: fail(f"--sweep takes key=value1,value2,...; got {sw!r}")
        axes.append([f"{k}={v.strip()}" for v in vals.split(",")])
    return [list(c) for c in itertools.product(*axes)] if axes else [[]]

def queue_run(st, e, a, overrides, script, like) -> str:
    """Check, snapshot and record one run (run_queued); its supervisor is started by `launched`."""
    bases, base, bdir, params = [], None, None, []
    if a.base:                        # post-processing: transform (or combine) earlier runs' predictions
        for bid in [x for x in re.split(r"[,\s]+", a.base) if x]:
            b = st.runs.get(bid) or fail(f"unknown run {bid}")
            if b["status"] != "succeeded": fail(f"{bid} did not succeed")
            if not (RUNS / bid / "oof.csv").exists() or not (RUNS / bid / "preds_test.csv").exists():
                fail(f"{bid} has no oof.csv / preds_test.csv on this machine")
            bases.append(b)
        if script is None: fail("--base needs --script: the script transforms the input runs' predictions")
        if any(selects_inputs(o) for o in overrides):
            fail(f"a --base run takes its inputs' protocol and data ({bases[0]['protocol']} here): give inputs run under the "
                 "protocol you want")
        params = [o.lstrip("+") for o in overrides]   # the script's own settings, key=value in its sys.argv
        if len({b["protocol_hash"] for b in bases}) > 1:
            fail("the input runs used different protocols (different folds): give inputs from one protocol")
        base = bases[0]; bdir = RUNS / base["id"]
        proto = protocol(base["protocol"])
        if proto["hash"] != base["protocol_hash"]: fail(f"{base['protocol']} changed since {base['id']} ran; re-run it")
        data_hash = base["data_hash"]
    elif script is not None:          # a training script: protocol= and data= pick the inputs, the rest are its settings
        params = [o.lstrip("+") for o in overrides if not selects_inputs(o)]
        cfg, used = compose_fixing([o for o in overrides if selects_inputs(o)]); overrides = used + params
    else:
        cfg, overrides = compose_fixing(overrides); used = overrides
    if not base:
        proto = protocol(cfg.protocol)
        manifest = load_manifest()
        ok, msg = mod("evaluation.checks").data_usage(manifest, list(cfg.data.get("files", [])))
        if not ok: fail(f"data usage: {msg}")
        data_hash = data_identity(manifest, list(cfg.data.get("files", [])))
        validity(st, cfg, used, proto, data_hash)
    ref = None                        # the ids preds_test.csv must cover
    if base: ref = bdir / "preds_test.csv"
    elif cfg.data.get("sample_submission") and (ROOT / cfg.data.sample_submission).exists(): ref = ROOT / cfg.data.sample_submission

    model = None if script is not None else next((o.split("=", 1)[1] for o in overrides if o.startswith("model=")), default_choice("model"))
    shash = hashlib.sha256(script.encode()).hexdigest()[:12] if script is not None else None
    move = "new" if a.new else "refine"            # the agent's own label: a new direction or a refinement of the best
    if move == "refine" and st.stall(project().get("stagnation_k", 6), agent())[1] and not endgame(st): fail(STALL_RULE)
    rid = new_id("R"); rdir = RUNS / rid; snap = rdir / "snapshot"
    shutil.copytree(ROOT / "src", snap / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "configs", snap / "configs")
    if script is not None:
        (rdir / "script.py").write_text(script)
        cmd = [sys.executable, str(rdir / "script.py"), *params]
        shown = "python script.py" + "".join(" " + x for x in params) + f"  (saved in {rid})"
    else:
        cmd = [sys.executable, "-m", f"{pkg()}.train", *overrides]; shown = f"python -m {pkg()}.train " + " ".join(overrides)
    launch = {"cmd": cmd, "protocol": proto, "ref_ids": str(ref) if ref else None, "base_dir": str(bdir) if bdir else None,
              "data_files": None if base else list(cfg.data.get("files", [])),
              "env": {"RESEARCH_RUN_ID": rid, "RESEARCH_RUN_DIR": str(rdir), "PYTHONPATH": str(snap / "src"),
                      **({"RESEARCH_BASE_RUN": base["id"], "RESEARCH_BASE_DIR": str(bdir),
                          "RESEARCH_BASE_RUNS": ",".join(b["id"] for b in bases),
                          "RESEARCH_BASE_DIRS": os.pathsep.join(str(RUNS / b["id"]) for b in bases)} if base else {})}}
    (rdir / "launch.json").write_text(json.dumps(launch, indent=1, default=str))
    append("run_queued", rid, e=e["id"], command=shown, overrides=overrides,
           code={"commit": git("rev-parse", "HEAD").strip()[:12], "tree": hash_tree(ROOT / "src", ROOT / "configs")},
           protocol=proto["id"], protocol_hash=proto["hash"], data_hash=data_hash, host=socket.gethostname(),
           model=model, timeout_min=a.timeout, move=move, **({"base": base["id"], "bases": [b["id"] for b in bases]} if base else {}),
           **({"script_hash": shash} if script is not None else {}),
           **({"like": like["id"]} if like else {}))
    return rid

STALL_RULE = ("stalled: only runs marked `--new` run until an experiment with one closes. Mark a run `--new` when it is a "
              "new direction, not derived from the best solution: a new view of the data, model family, objective or "
              "ensemble member. Tuning, seeds, re-weighting and variants of the best are refinements. `handoff --review`, "
              "handed to a fresh agent, can suggest new directions")

def endgame(st) -> bool:
    """The last fifth of the agent's assignment: final selection may refine freely."""
    a = st.active_assignment(agent()); left = minutes_left(a)
    if left is None or not a.get("t"): return False
    return left <= 0.2 * (parse_t(a["until"]) - parse_t(a["t"])).total_seconds() / 60

def seed_gaps(st, pid):
    """Measured noise under protocol pid: the score gap between a run and its `--like` variant that differs only in
    seed, on the same data and script. [(gap, run, other)], largest first."""
    out = []
    for x in st.runs.values():
        y = st.runs.get(x.get("like") or "")
        if not y or x.get("protocol") != pid or any(z["status"] != "succeeded" or z.get("score") is None for z in (x, y)): continue
        diff = set(x.get("overrides") or []) ^ set(y.get("overrides") or [])
        if diff and all(override_key(o) == "seed" for o in diff) and all(x.get(k) == y.get(k) for k in ("protocol_hash", "data_hash", "script_hash")):
            out.append((abs(x["score"] - y["score"]), x["id"], y["id"]))
    return sorted(out, reverse=True)

def seed_gap_line(gaps, noise) -> str:
    """The measured seed gaps against local_noise. The median decides: one recipe that varies more (an artefact, an
    unstable model) shouldn't raise the floor that judges every comparison."""
    top = gaps[0]; med = sorted(g[0] for g in gaps)[len(gaps) // 2]
    if len(gaps) == 1:
        return f"; measured local seed gap {top[0]:.5f} ({top[1]} vs {top[2]})" + (": above local_noise, raise it" if top[0] > noise else "")
    return (f"; measured local seed gaps: median {med:.5f} of {len(gaps)}, largest {top[0]:.5f} ({top[1]} vs {top[2]})"
            + (": the median is above local_noise, raise it" if med > noise else
               ": only the largest is above local_noise, so that recipe is noisier than the rest" if top[0] > noise else ""))

def selects_inputs(o: str) -> bool:
    """An override that picks a run's protocol or data, as opposed to a script's own setting."""
    k = override_key(o); return k in ("protocol", "data") or k.startswith("data.")

def override_key(o: str) -> str:
    """The config key an override sets: `+model.alpha=10` -> `model.alpha`."""
    return o.split("=", 1)[0].lstrip("+~")

def resume(a, st):
    """Start a failed, stopped or timed-out run again in its own folder, with the code snapshot and command it was
    launched with, and RESEARCH_RESUME=1 so the code can skip the steps it saved (train.py skips finished folds)."""
    rid = a.resume; r = st.runs.get(rid) or fail(f"unknown run {rid}"); rdir = RUNS / rid
    if a.experiment not in (None, r["e"]): fail(f"{rid} belongs to {r['e']}")
    if r["status"] not in ("failed", "stopped", "timed_out"):
        fail(f"{rid} is {r['status']}: only a failed, stopped or timed-out run resumes")
    if a.script or a.base or a.like or a.rest: fail("--resume starts the run again as it was: no overrides, --script, --base or --like")
    if st.experiments[r["e"]]["closed"]: fail(f"{r['e']} is closed")
    if r.get("host") != socket.gethostname(): fail(f"{rid} ran on {r.get('host')}: resume it there")
    if not (rdir / "launch.json").exists(): fail(f"{rid} predates resumable runs (it has no launch.json): start a new run")
    if selftest_stale(st): fail("framework code (tools/) has no passing selftest: run `python tools/research.py selftest`")
    gpu_guard_available()
    files = json.loads((rdir / "launch.json").read_text()).get("data_files")
    if files is not None and data_identity(load_manifest(), files) != r["data_hash"]:
        fail(f"the data changed since {rid} started: start a new run")
    for f in ("heartbeat", "stop.json"): (rdir / f).unlink(missing_ok=True)
    append("run_resumed", rid, **({"timeout_min": a.timeout} if a.timeout is not None else {}))
    launched([rid], a)

def launched(rids, a):
    """Start the runs' supervisors, say where each stands, and with --wait wait for them."""
    st = derive(); cap = project().get("max_concurrent_runs", 1)
    pos = {rid: queue_position(st, st.runs[rid]) for rid in rids}       # before any supervisor starts one
    for rid in rids: spawn_supervisor(rid); ident(rid)
    for rid in rids:
        (ahead, running), r = pos[rid], st.runs[rid]
        label = " ".join(o for o in r.get("overrides") or [] if len(rids) > 1 and o in sweep_values(a))
        print(f"{rid} launched" + (f" ({label})" if label else "")
              + (f", queued: {running} running, {ahead} ahead of it (max_concurrent_runs {cap})" if ahead or running >= cap else ""))
    print(("They run" if len(rids) > 1 else "It runs") + " in the background and outlive this command and this session.")
    qline = queue_line(derive())
    if qline and "more than fits" in qline: print(f"  warning: the queue holds {qline}")
    if a.wait: sys.exit(wait_for(rids, WAIT_MIN))
    print(f"  wait:  python tools/research.py wait {' '.join(rids)}   (up to {WAIT_MIN} min; `wait --timeout 0` waits "
          "to the end: start that as a background command)")
    print(f"  log:   artifacts/runs/{rids[0]}/log.txt" + (" (and the others')" if len(rids) > 1 else ""))

def sweep_values(a) -> set:
    return {o for combo in sweep_combos(getattr(a, "sweep", None)) for o in combo}


# --------------------------------------------------------------------- runs in the background
# `run` queues a run and starts its supervisor: a detached process (its own session, so closing the agent's shell
# can't end it) that waits for a slot (max_concurrent_runs, and min_free_gpu_mb if set), starts the run in its own
# process group, enforces --timeout, honours `stop`, then scores the run and records its end, as the launching agent.
# Liveness is a heartbeat file the supervisor touches, not a process id: agents in different sandboxes or process
# namespaces share the disk, not their process tables.
RUNS = ROOT / "artifacts" / "runs"
LIVE = ("queued", "running")
WAIT_MIN = 9                          # `wait` gives up after this by default: under a 10-minute tool-call limit
HEARTBEAT_S, STALE_S = 2, 15          # a supervisor beats every 2 s; 15 s without a beat means it is gone

def load_manifest() -> dict:
    import yaml
    p = ROOT / "data" / "manifests" / "dataset.yaml"
    return yaml.safe_load(p.read_text()) if p.exists() else {}

def gpu_guard_available():
    if project().get("min_free_gpu_mb") and not shutil.which("nvidia-smi"):
        fail("min_free_gpu_mb is set in research/project.md, but there is no nvidia-smi to measure free GPU memory")

def ram_reserve(p):
    """min_free_ram_mb in MB: a number, or `auto` (10% of this machine's memory, at least 2000); None or 0: off."""
    v = p.get("min_free_ram_mb")
    if v != "auto": return v
    try: return max(2000, next(int(l.split()[1]) // 1024 for l in open("/proc/meminfo") if l.startswith("MemTotal:")) // 10)
    except (OSError, StopIteration, ValueError): return None

def ram_available_mb():
    """Memory available to new processes (MemAvailable), in MB; None where /proc/meminfo doesn't exist."""
    try: return next(int(l.split()[1]) // 1024 for l in open("/proc/meminfo") if l.startswith("MemAvailable:"))
    except (OSError, StopIteration, ValueError): return None

def gpu_free_mb():
    """The most free memory on any GPU, in MB (None if nvidia-smi gives no reading)."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30)
        vals = [float(x) for x in r.stdout.split() if re.fullmatch(r"\d+(\.\d+)?", x)]
        return int(max(vals)) if r.returncode == 0 and vals else None
    except (OSError, subprocess.TimeoutExpired):
        return None

def alive(pid) -> bool:
    """Whether a process exists on this machine (a finished one not yet reaped counts as gone)."""
    try: os.kill(int(pid), 0)
    except (ProcessLookupError, TypeError, ValueError): return False
    except PermissionError: return True
    try: return open(f"/proc/{int(pid)}/stat").read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError): return True

def owns(pid, rid) -> bool:
    """Whether process pid is visibly run rid's own (its environment names the run); False when it can't be seen."""
    try: return f"RESEARCH_RUN_ID={rid}".encode() in open(f"/proc/{int(pid)}/environ", "rb").read().split(b"\0")
    except (OSError, TypeError, ValueError): return False

def supervisor_alive(r) -> bool:
    """While the run's supervisor lives its heartbeat file stays fresh; a run just queued gets 30 s to start one."""
    try: return time.time() - (RUNS / r["id"] / "heartbeat").stat().st_mtime < STALE_S
    except OSError: return r["status"] == "queued" and (now() - parse_t(r.get("queued_at") or r["t"])).total_seconds() < 30

def heartbeat(rdir: Path):
    """The supervisor's heartbeat, from a thread so that slow work (scoring a big run) never makes it look dead."""
    import threading
    def beat():
        while True: (rdir / "heartbeat").touch(); time.sleep(HEARTBEAT_S)
    threading.Thread(target=beat, daemon=True).start()

SPAWN = ("import subprocess, sys; out = open(sys.argv[1], 'a'); print(subprocess.Popen(sys.argv[2:], stdin=subprocess.DEVNULL,"
         " stdout=out, stderr=out, start_new_session=True).pid)")

def spawn_supervisor(rid):
    """Start the run's supervisor in its own session and outside this process's tree (a short-lived helper starts it
    and exits), so neither closing the agent's shell nor a tool killing this command's process tree ends it. A helper
    process, not fork(): this process may already run library threads, and forking those can deadlock."""
    rdir = RUNS / rid; env = {**os.environ, "RESEARCH_AGENT": agent()}
    cmd = [sys.executable, str(Path(__file__).resolve()), "_supervise", rid]
    p = subprocess.run([sys.executable, "-c", SPAWN, str(rdir / "supervisor.txt"), *cmd], cwd=ROOT, env=env,
                       stdin=subprocess.DEVNULL, capture_output=True, text=True)
    if p.returncode or not p.stdout.strip():
        fail(f"could not start the supervisor of {rid}: {p.stderr.strip()[-300:]}; then `reconcile`")

def on_host(st, status):
    h = socket.gethostname()
    return [r for r in st.runs.values() if r["status"] == status and r.get("host") == h]

def fast(r) -> bool:
    """A post-processing run (--base): it only reads earlier runs' predictions, so it has a lane of its own."""
    return bool(r.get("base"))

def queue_position(st, r) -> tuple[int, int]:
    """(supervised queued runs ahead of r, runs running) in r's lane on this machine. Post-processing runs (--base) have
    their own lane, with its own max_concurrent_runs slots, so a blend that takes seconds never waits behind trainings.
    Runs evicted for memory go first; then the agents take turns: each agent's runs in the order it queued them, the
    next turn going to the agent with the fewest runs going, then to the one whose last run started longest ago, so one
    agent's sweep doesn't hold up another's."""
    h = socket.gethostname(); running = [x for x in on_host(st, "running") if supervisor_alive(x) and fast(x) == fast(r)]
    load, last, queues = {}, {}, {}
    for x in running: load[x.get("by")] = load.get(x.get("by"), 0) + 1
    for x in st.runs.values():
        if x.get("host") == h and x.get("started_i") is not None: last[x.get("by")] = max(last.get(x.get("by"), -1), x["started_i"])
    for q in sorted((q for q in on_host(st, "queued") if (supervisor_alive(q) or q["id"] == r["id"]) and fast(q) == fast(r)),
                    key=lambda q: q["_qi"]):
        queues.setdefault(q.get("by"), []).append(q)
    evicted = lambda q: q.get("evicted_at") is not None and q.get("evicted_at") == q.get("queued_at")
    order, turn = [], 1 << 40
    while any(queues.values()):
        a = min((b for b in queues if queues[b]), key=lambda b: (not evicted(queues[b][0]), load.get(b, 0), last.get(b, -1), queues[b][0]["_qi"]))
        order.append(queues[a].pop(0)["id"]); load[a] = load.get(a, 0) + 1; turn += 1; last[a] = turn
    return order.index(r["id"]) if r["id"] in order else len(order), len(running)

def run_seconds(st, r):
    """How long run r is expected to take, in seconds: the run it repeats (--like), else the median of the last three
    succeeded runs of its kind (the same model, or the same script), else of the last ten in its lane; None without
    history."""
    sec = lambda x: (x.get("resources") or {}).get("seconds")
    like = st.runs.get(r.get("like") or "") or {}
    if sec(like): return sec(like)
    done = sorted((x for x in st.runs.values() if x["status"] == "succeeded" and sec(x) and x.get("host") == r.get("host")),
                  key=lambda x: x.get("ended") or "")
    kind = lambda x: x.get("script_hash") or x.get("model")
    for pool in ([x for x in done if kind(x) and kind(x) == kind(r)][-3:], [x for x in done if fast(x) == fast(r)][-10:]):
        if pool: return sorted(sec(x) for x in pool)[len(pool) // 2]
    return None

def queue_line(st):
    """How long the queued trainings will take at max_concurrent_runs (from run_seconds, less what the running ones have
    done), and whether that outlasts the caller's assignment; None with nothing queued."""
    cap = project().get("max_concurrent_runs", 1)
    q = [x for x in on_host(st, "queued") if supervisor_alive(x) and not fast(x)]
    if not q: return None
    run = [x for x in on_host(st, "running") if supervisor_alive(x) and not fast(x)]
    est = [run_seconds(st, x) for x in q]; known = [e for e in est if e]
    if not known: return f"{len(q)} queued; no finished run yet to say how long they take"
    total = sum(e or sorted(known)[len(known) // 2] for e in est)
    total += sum(max(0, (run_seconds(st, x) or 0) - (now() - parse_t(x["started"])).total_seconds()) for x in run)
    secs = total / max(1, cap); left = remaining(st)
    return (f"{len(q)} queued: about {dur(secs)} at {cap} at a time" + (
        f"; your assignment ends in {dur(left * 60)}: more than fits, `stop` what matters least" if left is not None and secs > left * 60 else ""))

PAGE_MB = os.sysconf("SC_PAGE_SIZE") / 2 ** 20

def group_rss_mb(pgid) -> int:
    """Resident memory of a run's process group (the run and its workers), in MB; 0 where /proc doesn't exist."""
    try: pids = [d for d in os.listdir("/proc") if d.isdigit()]
    except OSError: return 0
    total = 0
    for d in pids:
        try: f = open(f"/proc/{d}/stat").read().rsplit(")", 1)[1].split()
        except (OSError, IndexError): continue
        if f[2] == str(pgid): total += int(f[21])
    return round(total * PAGE_MB)

def rss_now(r) -> int:
    """A running run's memory, in MB, as its supervisor measured it in the last second."""
    try: return int((RUNS / r["id"] / "memory").read_text())
    except (OSError, ValueError): return 0

def mem_estimate(st, r):
    """(MB, source): the memory run r is expected to take at its peak, from its own earlier attempts, the run it
    repeats (--like), or the largest of the last three succeeded runs of its kind on this machine: train.py runs of
    the same model, or runs of the same script; failing those, of its lane (post-processing or training), so a new
    script is judged by its lane's recent runs. (None, None) without any history in its lane."""
    if r.get("peak_mb"): return r["peak_mb"], "its earlier attempt"
    like = st.runs.get(r.get("like") or "") or {}
    if like.get("peak_mb"): return like["peak_mb"], f"{like['id']}, which it repeats"
    kind = lambda x: ("script", x["script_hash"]) if x.get("script_hash") else ("model", x.get("model"))
    same = sorted((x for x in st.runs.values() if x["status"] == "succeeded" and x.get("peak_mb") and kind(x) == kind(r)
                   and x.get("host") == r.get("host") and (x.get("model") or x.get("script_hash"))), key=lambda x: x.get("ended") or "")[-3:]
    what = ("runs of the same script" if r.get("script_hash") else f"{r.get('model')} runs")
    if not same:
        same = sorted((x for x in st.runs.values() if x["status"] == "succeeded" and x.get("peak_mb") and fast(x) == fast(r)
                       and x.get("host") == r.get("host")), key=lambda x: x.get("ended") or "")[-3:]
        what = "post-processing runs" if fast(r) else "training runs"
    if not same: return None, None
    top = max(same, key=lambda x: x["peak_mb"])
    return top["peak_mb"], f"{top['id']}, the largest of the last {len(same)} {what}"

def memory_wait(st, r, live, ram):
    """Why run r must wait for memory, else None. What is available, less what r is expected to take at its peak and
    what the running runs are expected to add to what they hold now, must leave min_free_ram_mb."""
    free = ram_available_mb()
    if free is None: return None
    grow = 0
    for x in live:
        est, _ = mem_estimate(st, x)
        if est is not None: grow += max(0, est - rss_now(x))
        elif (now() - parse_t(x["started"])).total_seconds() < 60:
            return f"waiting: {x['id']} started under a minute ago with no earlier run to say how much memory it takes"
    est, src = mem_estimate(st, r) if live else (None, None)    # with nothing running, waiting wouldn't make room
    if free - grow - (est or 0) >= ram: return None
    return (f"waiting for memory: {free} MB available" + (f", the running runs expected to take {grow} MB more" if grow else "")
            + (f", this run about {est} MB ({src})" if est else "") + f"; min_free_ram_mb {ram} must remain")

def blocked(st, r):
    """Why queued run r can't start yet; None when it can. Runs start in queue order."""
    p = project(); cap = p.get("max_concurrent_runs", 1)
    ahead, running = queue_position(st, r)
    if ahead:
        turns = len({q.get("by") for q in on_host(st, "queued") if supervisor_alive(q)}) > 1
        return f"waiting in line: {ahead} queued ahead" + (" (agents take turns)" if turns else "") + f", {running} running"
    if running >= cap: return f"waiting for a slot: {running} running (max_concurrent_runs {cap})"
    live = [x for x in on_host(st, "running") if supervisor_alive(x)]
    solo = next((x["id"] for x in live if x.get("alone")), None)
    if solo: return f"waiting: {solo} runs alone (evicted twice for memory)"
    if r.get("alone") and live: return f"waiting to run alone (evicted twice for memory): {len(live)} running"
    ram, need = ram_reserve(p), p.get("min_free_gpu_mb")
    if ram:
        why = memory_wait(st, r, live, ram)
        if why: return why
    if need:
        recent = [x["id"] for x in live if (now() - parse_t(x["started"])).total_seconds() < 60]
        if recent: return f"waiting: {recent[-1]} started under a minute ago, and its GPU memory use may not show yet"
        free = gpu_free_mb()
        if free is None: return "waiting: nvidia-smi gives no reading of free GPU memory"
        if free < need: return f"waiting for GPU memory: {free} MB free, min_free_gpu_mb {need}"
    return None

_RAM = [0.0, None]

def evict_for_memory(rid, peak):
    """When memory nearly runs out while runs share the machine, the run that holds the most, of those that started
    after the oldest, makes room. If that is run rid, record its eviction and return the reason; else None. Evicted,
    it goes back to the front of the queue and starts again once its peak fits, resuming from its checkpoints."""
    if time.time() - _RAM[0] > 10: _RAM[:] = [time.time(), ram_reserve(project())]   # the setting, re-read every 10 s
    ram, avail = _RAM[1], ram_available_mb()
    if not ram or avail is None or avail >= ram / 2: return None
    with queue_lock():                           # one decision at a time, and none while the last eviction frees memory
        ram = ram_reserve(project()); _RAM[:] = [time.time(), ram]        # the setting now, not as cached: it may have
        if not ram or avail >= ram / 2: return None                       # been relaxed since (a contest agent's fix)
        st = derive(); live = [x for x in on_host(st, "running") if supervisor_alive(x)]
        if len(live) < 2 or any((now() - parse_t(x["evicted_at"])).total_seconds() < 10 for x in st.runs.values() if x.get("evicted_at")):
            return None
        oldest = min(live, key=lambda x: x.get("started_i", 0))
        victim = max((x for x in live if x is not oldest), key=lambda x: (rss_now(x), x.get("started_i", 0)))
        if victim["id"] != rid: return None
        why = (f"evicted: {avail} MB of memory available, under half of min_free_ram_mb {ram}; of the runs that started "
               f"after the oldest ({oldest['id']}) it held the most ({rss_now(victim)} MB); back at the front of the queue, "
               "to resume from its checkpoints once its peak fits")
        append("run_evicted", rid, reason=why, peak_mb=peak)
        return why

@contextmanager
def queue_lock():
    """One supervisor at a time decides on and records a start, so the slots are never over-filled."""
    import fcntl
    RUNS.mkdir(parents=True, exist_ok=True)
    with open(RUNS / ".queue.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX); yield

def kill_group(pid, grace=10):
    """End a run's process group, workers included: SIGTERM, then SIGKILL after `grace` seconds."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(int(pid), sig)
        except ProcessLookupError: return
        except PermissionError:
            try: os.kill(int(pid), sig)
            except OSError: return
        t = time.time()
        while time.time() - t < grace and alive(pid): time.sleep(0.2)

def read_progress(rdir: Path) -> dict:
    """progress.json, which the run's code rewrites as it goes: {"done": 3, "total": 6, "unit": "fold"}."""
    try: return json.loads((rdir / "progress.json").read_text()) or {}
    except (OSError, ValueError): return {}

def last_line(p: Path) -> str:
    try:
        with open(p, "rb") as f:
            f.seek(max(0, f.seek(0, 2) - 4096)); lines = f.read().decode(errors="ignore").strip().splitlines()
        return lines[-1].strip() if lines else ""
    except OSError:
        return ""

def stop_reason(rdir: Path) -> str:
    try: s = json.loads((rdir / "stop.json").read_text())
    except (OSError, ValueError): return "stopped: the supervisor was terminated"
    return f"stopped by {s.get('by')}" + (f": {s['reason']}" if s.get("reason") else "")

def dur(s: float) -> str:
    s = int(s); return f"{s}s" if s < 60 else f"{s // 60}m" if s < 3600 else f"{s // 3600}h{s % 3600 // 60:02d}m"

def live_line(r, log=False) -> str:
    """A queued or running run in one line: why it waits, or its elapsed time, progress and ETA."""
    rdir = RUNS / r["id"]; host = socket.gethostname()
    out = r["id"] + (f"@{r['host']}" if r.get("host") != host else "")
    if r["status"] == "queued":
        why = last_line(rdir / "supervisor.txt"); out += f"  {why[9:] if why[:2].isdigit() else 'waiting to start'}"
    else:
        el = (now() - parse_t(r["started"])).total_seconds(); pr = read_progress(rdir); bits = [dur(el)]
        if pr.get("total"):
            d, n, d0 = pr.get("done") or 0, pr["total"], r.get("progress_from") or 0
            bits.append(f"{pr.get('unit') or 'step'} {d}/{n}")
            if n > d > d0: bits.append(f"ETA {dur(el * (n - d) / (d - d0))}")
        mb = rss_now(r)
        if mb: bits.append(f"{mb / 1024:.1f} GB" if mb >= 1024 else f"{mb} MB")
        if r.get("timeout_min"): bits.append(f"timeout {r['timeout_min']:g}m")
        if (r.get("attempts") or 1) > 1: bits.append(f"attempt {r['attempts']}")
        out += "  " + ", ".join(bits)
    if r.get("host") == host and not supervisor_alive(r): out += "  -- nothing supervises it: run `reconcile`"
    out += f"  ({r['by']})" if r.get("by") else ""
    tail = last_line(rdir / "log.txt") if log and r["status"] == "running" else ""
    return out + (f"\n      last log line: {tail[:130]}" if tail else "")

def resumable(r) -> bool:
    return (RUNS / r["id"] / "launch.json").exists() and (
        r["status"] in ("stopped", "timed_out") or re.match(r"exit -\d|process gone", r.get("error") or "") is not None)

def report_end(r):
    m = r.get("metrics") or {}; ok = r["status"] == "succeeded"; secs = (r.get("resources") or {}).get("seconds")
    print(f"{r['id']} {r['status']}" + (f" in {secs:.0f}s" if secs is not None else "")
          + (f"  score {r['score']:.5f}" if r.get("score") is not None else "")
          + (f"  public-only (validation predictions unchanged from {r['base']})" if r.get("public_only") else ""))
    if not ok and r.get("error"): print(f"  error: {r['error']}")
    if (m.get("drift") or {}).get("notable"):
        print("  note: test predictions sit elsewhere than validation predictions: "
              + ", ".join(f"{k} {v}" for k, v in m["drift"].items() if k != "notable"))
    log = RUNS / r["id"] / "log.txt"
    for line in (log.read_text(errors="ignore").strip().splitlines() if log.exists() else [])[-(2 if ok else 4):]:
        print("  " + line[:150])
    print(f"  full log: artifacts/runs/{r['id']}/log.txt")
    if resumable(r): print(f"  continue it where it stopped: run --resume {r['id']}")

def wait_for(ids, minutes) -> int:
    """Wait until the runs end (exit 0 if all succeeded, else 1) or `minutes` pass (exit 3; the runs go on)."""
    t0 = time.time(); pending = list(ids); rc = 0; host = socket.gethostname(); lost = dict.fromkeys(ids, 0)
    while True:
        st = derive()
        for rid in list(pending):
            r = st.runs[rid]
            if r["status"] not in LIVE:
                report_end(r); pending.remove(rid); rc = rc or int(r["status"] != "succeeded")
                continue
            lost[rid] = lost[rid] + 1 if r.get("host") == host and not supervisor_alive(r) else 0
            if lost[rid] >= 3:                       # three looks in a row, not one unlucky read
                print(f"{rid} is {r['status']}, but nothing supervises it: run `reconcile`"); pending.remove(rid); rc = 1
        if not pending: return rc
        if minutes and time.time() - t0 >= 60 * minutes:
            print(f"still going after {minutes:g} min (the runs go on):")
            for rid in pending: print(f"  {st.runs[rid]['status']:8s} {live_line(st.runs[rid], log=True)}")
            print("  `wait` again, or start `wait --timeout 0` as a background command to hear when they end")
            return 3
        time.sleep(0.5 if time.time() - t0 < 60 else 2)

def cmd_wait(a):
    st = derive()
    for rid in a.runs:
        if rid not in st.runs: fail(f"unknown run {rid}")
    ids = a.runs or [r["id"] for r in st.runs.values() if r["status"] in LIVE and r.get("by") == agent()]
    if not ids: print(f"no queued or running runs of yours ({agent()})"); return
    sys.exit(wait_for(ids, WAIT_MIN if a.timeout is None else a.timeout))

def cmd_stop(a):
    st = derive(); host = socket.gethostname()
    for rid in a.runs:
        r = st.runs.get(rid) or fail(f"unknown run {rid}")
        if r["status"] not in LIVE: fail(f"{rid} is {r['status']}, not queued or running")
        if r.get("host") != host: fail(f"{rid} runs on {r['host']}: stop it there")
    reason = stdin_text(CAP_SHORT, "a reason", required=False)
    for rid in a.runs:
        r = st.runs[rid]; rdir = RUNS / rid
        (rdir / "stop.json").write_text(json.dumps({"by": agent(), "reason": reason}))   # its supervisor ends the run
        if not supervisor_alive(r):                          # nothing supervises it: end it from here
            if r["status"] == "running" and owns(r.get("pid"), rid): kill_group(r["pid"])
            append("run_end", rid, status="stopped", error=stop_reason(rdir))
    t0 = time.time()
    while time.time() - t0 < 40:
        st = derive()
        if all(st.runs[rid]["status"] not in LIVE for rid in a.runs): break
        time.sleep(0.3)
    for rid in a.runs:
        r = st.runs[rid]
        print(f"{rid} {r['status']}" + ("  (still ending: see `status`)" if r["status"] in LIVE else "")
              + (f"; continue it later: run --resume {rid}" if resumable(r) and r.get("attempts") else ""))

def cmd__supervise(a):
    """A run's supervisor (`run`, `run --resume` and `reconcile` start it). Its output goes to supervisor.txt."""
    global SRC
    rid = a.run; rdir = RUNS / rid; L = json.loads((rdir / "launch.json").read_text())
    SRC = rdir / "snapshot" / "src"                         # score with the code the run was launched with
    term = []; signal.signal(signal.SIGTERM, lambda *_: term.append(1)); signal.signal(signal.SIGHUP, signal.SIG_IGN)
    stopping = lambda: bool(term) or (rdir / "stop.json").exists()       # `stop` writes stop.json
    heartbeat(rdir); said = [None]
    def say(msg):
        if msg != said[0]: print(f"{iso(now())[11:19]} {msg}", flush=True); said[0] = msg
    child = None; peak = 0
    try:
        while True:
            while True:                                      # 1. wait for a slot
                with queue_lock():
                    st = derive(); r = st.runs.get(rid)
                    if not r or r["status"] != "queued": return say(f"nothing to do: the run is {r and r['status']}")
                    if stopping(): append("run_end", rid, status="stopped", error=stop_reason(rdir)); return say("stopped in the queue")
                    why = blocked(st, r)
                    if not why: child, t0, attempt = start(rid, rdir, L, r); break
                say(why); time.sleep(2)
            say(f"started attempt {attempt}: pid {child.pid}")
            limit, end, evicted = 60 * (r.get("timeout_min") or 0), None, None   # 2. watch
            while True:
                try: rc = child.wait(timeout=1); break
                except subprocess.TimeoutExpired: pass
                rss = group_rss_mb(child.pid); peak = max(peak, rss)     # measured each second, for status and eviction
                (rdir / ".memory").write_text(str(rss)); os.replace(rdir / ".memory", rdir / "memory")
                if stopping() or (limit and time.time() - t0 > limit):
                    end = ("stopped", stop_reason(rdir)) if stopping() else ("timed_out", f"timed out after {r['timeout_min']:g} min")
                    say(end[1]); kill_group(child.pid); rc = child.wait(); break
                evicted = evict_for_memory(rid, peak)        # memory nearly gone: make room if this run should
                if evicted: say(evicted); kill_group(child.pid); child.wait(); break
            if not evicted: break
        finish(rid, rdir, L, rc, end, t0, peak); say(f"recorded the end (exit {rc})")   # 3. score and record
    except Exception as ex:
        import traceback; traceback.print_exc()
        if child and child.poll() is None: kill_group(child.pid)
        if derive().runs.get(rid, {}).get("status") in LIVE:
            append("run_end", rid, status="failed", error=f"supervisor: {ex!r}"[:CAP_SHORT])

def start(rid, rdir, L, r):
    attempt = (r.get("attempts") or 0) + 1
    # each run gets its share of the cores, cores / max_concurrent_runs: OpenMP libraries (HistGradientBoosting, LightGBM,
    # XGBoost, torch) obey OMP_NUM_THREADS; others take RESEARCH_THREADS as their n_jobs / thread_count. Passive waiting
    # keeps idle OpenMP threads off the cores. Set any of these yourself to override.
    n = str(max(1, (os.cpu_count() or 1) // max(1, int(project().get("max_concurrent_runs", 1)))))
    env = {"OMP_WAIT_POLICY": "passive", "OMP_NUM_THREADS": n, "MKL_NUM_THREADS": n, "OPENBLAS_NUM_THREADS": n,
           "RESEARCH_THREADS": n, **{k: v for k, v in os.environ.items() if k != "RESEARCH_RESUME"}}
    env.update(L["env"], RESEARCH_ATTEMPT=str(attempt), **({"RESEARCH_RESUME": "1"} if attempt > 1 else {}))
    done0 = read_progress(rdir).get("done") or 0
    with open(rdir / "log.txt", "a" if attempt > 1 else "w") as log:
        if attempt > 1: log.write(f"\n--- attempt {attempt}: resumed (RESEARCH_RESUME=1) ---\n"); log.flush()
        child = subprocess.Popen(L["cmd"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True)
    append("run_start", rid, pid=child.pid, progress_from=done0)       # attempts: derive counts the starts
    return child, time.time(), attempt

def finish(rid, rdir, L, rc, end, t0, peak=0):
    """Score the run from the files it wrote (the CLI scores every run) and record its end."""
    bdir = Path(L["base_dir"]) if L.get("base_dir") else None; m = {}
    if end: status, err = end
    else:
        ref = None
        if L.get("ref_ids") and Path(L["ref_ids"]).exists():
            import pandas as pd; ref = pd.read_csv(L["ref_ids"]).iloc[:, 0]
        m = score_run(rdir, L["protocol"], ref, bdir) if rc == 0 else {}
        status = "succeeded" if rc == 0 and m.get("alignment", "ok") == "ok" else "failed"
        err = None if status == "succeeded" else (m.get("alignment") if rc == 0 else f"exit {rc}")
    append("run_end", rid, status=status, score=m.get("score"), metrics=m,
           resources={"seconds": round(time.time() - t0, 1),
                      "max_rss_mb": max(peak, round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024))},
           error=err, **({"public_only": m.get("public_only")} if bdir else {}))


# --------------------------------------------------------------------- closing and promoting
def comparison(st, e, runs, p):
    """An experiment's runs against its declared comparison, under that solution's protocol: the best run's change,
    its folds, every run's change, and the verdict the numbers suggest. None for an exploratory experiment."""
    c = st.solutions.get(e.get("compare"))
    if not c: return None
    try: d = protocol(c["protocol"])["direction"]
    except OSError: d = "minimize"
    noise = p.get("local_noise") or 0
    out = {"vs": c["id"], "protocol": c["protocol"], "direction": d, "base": c.get("score"), "noise": noise}
    same = [r for r in runs if r["protocol_hash"] == c["protocol_hash"] and r.get("score") is not None]
    if not same or c.get("score") is None:
        return {**out, "suggests": None, "note": f"no run of {e['id']} scored under {c['protocol']}, as {c['id']} was"}
    gain = lambda x, y: (y - x) if d == "minimize" else (x - y)          # > 0: x is better than y
    best = same[0]
    for r in same[1:]:
        if better(d, r["score"], best["score"]): best = r
    pf = lambda r: {str(k): v for k, v in ((r.get("metrics") or {}).get("per_fold") or {}).items()}
    bf, cf = pf(best), pf(st.runs.get(c["run"]) or {})
    fg = [gain(bf[k], cf[k]) for k in bf if bf[k] is not None and cf.get(k) is not None]
    folds = {"better": sum(g > noise for g in fg), "worse": sum(g < -noise for g in fg), "tied": sum(abs(g) <= noise for g in fg)}
    g = gain(best["score"], c["score"])
    sug = (None if best.get("public_only") else "supported" if g > noise and not folds["worse"]
           else "unsupported" if g <= noise and not folds["better"] else "mixed")
    return {**out, "run": best["id"], "score": best["score"], "delta": best["score"] - c["score"], "folds": folds,
            "public_only": bool(best.get("public_only")), "suggests": sug,
            "runs": {r["id"]: r["score"] - c["score"] for r in same}}

def comparison_line(cmp) -> str:
    if cmp.get("note"): return f"vs {cmp['vs']}: {cmp['note']}"
    g = -cmp["delta"] if cmp["direction"] == "minimize" else cmp["delta"]; f = cmp["folds"]
    word = "better" if g > cmp["noise"] else "worse" if g < -cmp["noise"] else "a tie"
    return (f"vs {cmp['vs']} under {cmp['protocol']} ({'lower' if cmp['direction'] == 'minimize' else 'higher'} is better): "
            f"{cmp['run']} {cmp['score']:.5f} vs {cmp['base']:.5f}, {cmp['delta']:+.5f}: {word} "
            + (f"beyond" if word != "a tie" else "within") + f" local_noise {cmp['noise']}"
            + (f"; folds {f['better']} better, {f['worse']} worse, {f['tied']} tied" if sum(f.values()) else "")
            + ("; validation predictions unchanged (public-only): public decides" if cmp.get("public_only") else ""))

def cmp_short(cmp) -> str:
    """A verdict's comparison in a few characters, for lists of verdicts."""
    if not cmp or cmp.get("note"): return ""
    f = cmp["folds"]
    return (f"  [{cmp['delta']:+.5f} vs {cmp['vs']}" + (f", folds {f['better']}+/{f['worse']}-" if sum(f.values()) else "")
            + (", public-only" if cmp.get("public_only") else "") + "]")

def mint(st, e, runs, a):
    """A solution from an experiment's best run: under the primary protocol if any ran under it, else under the latest
    run's protocol (scores from different protocols don't compare)."""
    if not runs: fail("no succeeded run to build a solution from")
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

def cmd_close(a):
    st = derive()
    e = st.experiments.get(a.experiment) or unknown(st, "experiment", a.experiment)
    runs = [st.runs[r] for r in e["runs"] if st.runs[r]["status"] == "succeeded"]
    if e["closed"]:                                   # minting later: closed without --mint, the runs still stand
        if not a.changed: fail(f"{a.experiment} is already closed (`close {a.experiment} --mint` mints from it later)")
        made = [v["id"] for v in st.solutions.values() if v["e"] == e["id"]]
        if made: fail(f"{a.experiment} is closed and already minted {', '.join(made)}")
        print(f"{e['id']} was closed; minting from its runs"); return mint(st, e, runs, a)
    if not a.verdict: fail("close needs --verdict (supported, unsupported, mixed or skip)")
    live = [r for r in e["runs"] if st.runs[r]["status"] in LIVE]
    if live: fail(f"{', '.join(live)} still queued or running: `wait` for them, or `stop` them, before closing")
    reason = stdin_text(CAP_SHORT, "a reason for the verdict")
    cmp = comparison(st, e, runs, project())          # the numbers are the CLI's; the reason is the agent's judgment
    ev = append("verdict", None, q=e["q"], value=a.verdict, evidence=[r["id"] for r in runs], reason=reason, e=e["id"],
                **({"comparison": cmp} if cmp else {}))
    append("close", e["id"])
    print(f"{e['id']} closed; {e['q']} -> {a.verdict} ({ev['id']})")
    if cmp:
        print("  " + comparison_line(cmp))
        if len(cmp.get("runs") or {}) > 1:
            common = set.intersection(*(set(st.runs[r].get("overrides") or []) for r in cmp["runs"]))
            for rid, dlt in sorted(cmp["runs"].items(), key=lambda x: x[1] if cmp["direction"] == "minimize" else -x[1]):
                diff = " ".join(o for o in st.runs[rid].get("overrides") or [] if o not in common)
                print(f"    {rid}  {st.runs[rid]['score']:.5f} ({dlt:+.5f})  {diff}")
        if cmp.get("suggests") and {a.verdict, cmp["suggests"]} == {"supported", "unsupported"}:
            print(f"  warning: the numbers suggest {cmp['suggests']}; the verdict stays {a.verdict}. If other evidence "
                  "decides (public scores, another protocol), say so in the reason.")
    axis = st.questions[e["q"]]["axis"]
    if runs and all(r.get("base") for r in runs) and axis != "postprocess":
        print(f"  note: {e['id']} ran only --base scripts, but {e['q']} is on `{axis}`. If they only transformed earlier "
              f"runs' predictions (no training), relabel it: amend {e['q']} --set axis=postprocess <<'EOF' (and why)")
    if a.changed: mint(st, e, runs, a)
    elif runs and a.verdict == "supported":
        print(f"  no solution minted: `close {e['id']} --mint` makes its best run one, to compare against, promote and submit")
    st = derive(); left = remaining(st)
    if left is not None: print(f"  assignment: {abs(left):.0f} min {'left' if left >= 0 else 'over'} ({st.active_assignment(agent())['kind']})")
    nxt = next_candidate(st)
    if nxt: print(f"  next open: {nxt}")

def cmd_promote(a):
    st = derive()
    v = st.solutions.get(a.solution) or fail(f"unknown solution {a.solution}")
    reason = stdin_text(CAP_SHORT, "a one-line rationale")
    if st.suspect(v["id"]): fail(f"{v['id']} depends on something invalidated")
    if not any(x["protocol_hash"] == v["protocol_hash"] and x["data_hash"] == v["data_hash"] for x in st.validity):
        fail("the validity check has not run for this protocol and data")
    live = st.promotions
    e = st.experiments[v["e"]]; axis = st.questions[e["q"]]["axis"]
    evidence = None
    if live:                                             # the first promotion is the root baseline
        if not e.get("compare"): fail(f"{e['id']} declared no comparison before its runs; exploratory results cannot promote")
        if len(live) == 1 and len(st.model_drafts()) < 3:
            fail(f"draft at least 3 model families before refining: ran {sorted(st.model_drafts()) or 'none'} besides the baseline")
        c = st.solutions[e["compare"]]
        p = project(); policy = p.get("promotion_judge")
        if policy not in JUDGES: fail(f"set promotion_judge in research/project.md to one of {', '.join(JUDGES)}")
        def decide(other):
            local, public = judge(st, v, other, p)
            if policy == "local": deciding = [local]
            elif policy == "public_when_scored": deciding = [public if public[0] != "unmeasured" else local]
            else: deciding = [j for j in (local, public) if j[0] != "unmeasured"]
            if any(j[0] == "unset" for j in deciding):
                fail("public scores decide here: set contest.public_noise in research/project.md (the public gap between two seeds of one recipe)")
            return deciding, local, public
        deciding, local, public = decide(c)
        wins = [j for j in deciding if j[0] == "win"]
        if not wins or any(j[0] == "lose" for j in deciding):
            fail(f"{v['id']} vs {c['id']} under promotion_judge={policy}: local {local[0]} ({local[1]}); public {public[0]} ({public[1]})")
        b = st.best()                                    # another agent may have promoted since the comparison was declared
        if b and b != c["id"]:
            bd, bl, bp = decide(st.solutions[b])
            if any(j[0] == "lose" for j in bd):
                fail(f"the best moved to {b} since {e['id']} declared {c['id']}, and {v['id']} loses to it: local {bl[0]} ({bl[1]}); "
                     f"public {bp[0]} ({bp[1]}). Compare against {b}")
        evidence = "+".join(n for n, j in (("local", local), ("public", public)) if j in wins)
    ev = append("promote", None, v=v["id"], compare=e.get("compare"), axis=None if not live else axis,
                evidence=evidence, reason=reason)
    print(f"{v['id']} promoted" + (f" on {evidence} evidence" if evidence else "") + (f", replacing {st.best()}" if st.best() else " (root)")
          + f" ({ev['id']})")


# --------------------------------------------------------------------- contest
QUEUE = ROOT / "artifacts" / "submit_queue"
UPLOAD_VIA = ("manual", "command", "kaggle", "queue")

def queue_dir() -> Path:
    """The hand-off to uploaders (tools/uploaders/QUEUE.md): pending -> taken -> results -> done."""
    for d in ("pending", "taken", "results", "done"): (QUEUE / d).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "tools" / "uploaders" / "QUEUE.md", QUEUE / "PROTOCOL.md")
    return QUEUE

def next_slot(times, q: int, win: timedelta, t0):
    """The earliest time >= t0 at which one more upload keeps at most q in any rolling window: after every scheduled
    one, and a window (plus 30 s for the platform's clock) after the q-th most recent."""
    times = sorted(times); slot = t0
    if times and times[-1] > slot: slot = times[-1] + timedelta(minutes=1)
    if len(times) >= q: slot = max(slot, times[len(times) - q] + win + timedelta(seconds=30))
    return slot

def content_hash(df) -> str:
    """Identity of a submission's predictions: its values, not its bytes (row order and float formatting don't count)."""
    import pandas as pd
    d = df.sort_values(df.columns[0]).reset_index(drop=True)
    num = d.select_dtypes("number").columns; d[num] = d[num].astype(float).round(9)
    return rlog.short_hash(pd.util.hash_pandas_object(d, index=False).to_numpy().tobytes())

def enqueue(ev: dict, out: Path, not_before) -> str:
    q = queue_dir()
    seen = [int(f.name[:4]) for d in ("pending", "taken", "done") for f in (q / d).glob("*.json") if f.name[:4].isdigit()]
    name = f"{max(seen, default=0) + 1:04d}_{out.stem}"            # filename order is upload order
    shutil.copyfile(out, q / "pending" / f"{name}.csv")
    (q / "pending" / f"{name}.json").write_text(json.dumps({
        "name": name, "v": ev["v"], "submission": ev["id"], "file": f"{name}.csv", "recorded_at": ev["t"],
        "not_before_utc": ev.get("not_before"), "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}))
    return name

def run_adapter(name: str, up: dict):
    """A local adapter (`command`, or the `kaggle` preset): take the pending file, upload it, write its result."""
    import shlex
    q = queue_dir()
    for ext in ("csv", "json"): (q / "pending" / f"{name}.{ext}").rename(q / "taken" / f"{name}.{ext}")
    if up.get("via") == "kaggle":
        if not up.get("competition"): fail("set contest.upload.competition (the Kaggle competition slug) in research/project.md")
        cmd = (f"{shlex.quote(sys.executable)} tools/uploaders/kaggle.py {{file}} --message {{message}} "
               f"--competition {shlex.quote(str(up['competition']))} --wait-minutes {up.get('wait_minutes', 30)}")
    else:
        cmd = up.get("command") or fail("set contest.upload.command in research/project.md")
    print(f"uploading {name} ...", flush=True)
    r = subprocess.run(cmd.format(file=shlex.quote(str(q / "taken" / f"{name}.csv")), message=shlex.quote(name)),
                       shell=True, cwd=ROOT, capture_output=True, text=True)
    try: res = json.loads(r.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError): res = {"status": "failed", "message": (r.stderr or r.stdout).strip()[-300:] or f"exit {r.returncode}"}
    if r.returncode and res.get("status") != "failed": res = {"status": "failed", "message": res.get("message") or f"exit {r.returncode}"}
    (q / "results" / f"{name}.json").write_text(json.dumps({**res, "name": name}))

def collect_results() -> int:
    """Turn uploader results into log events; return how many were recorded."""
    q = queue_dir(); n = 0
    for f in sorted((q / "results").glob("*.json")):
        try: r = json.loads(f.read_text())
        except ValueError: print(f"skip {f.name}: not JSON"); continue
        name = r.get("name") or f.stem
        man = next((json.loads(m.read_text()) for m in (q / "taken" / f"{name}.json", q / "pending" / f"{name}.json",
                    q / "done" / f"{name}.json", q / "done" / f"{name}.withdrawn.json") if m.exists()), {})
        st = derive(); sub = next((x for x in st.submissions if x["id"] == man.get("submission")), None)
        if sub is None: print(f"skip {f.name}: no recorded submission matches it"); continue
        status = r.get("status")
        if status == "scored" and r.get("public") is not None:
            append("score", None, v=sub["v"], submission=sub["id"], public=float(r["public"]), uploaded_at=r.get("uploaded_at"),
                   via="queue")
            print(f"{sub['v']} public {r['public']}" + ("  (it had been withdrawn, but the platform scored it: withdrawal cleared)"
                                                       if sub.get("withdrawn") else ""))
        elif status in ("uploaded", "failed"):
            append("upload", None, v=sub["v"], submission=sub["id"], status=status, uploaded_at=r.get("uploaded_at"),
                   message=str(r.get("message") or "")[:300])
            print(f"{sub['v']} {status}" + (f": {r.get('message')}" if r.get("message") else "; score pending"))
        else:
            print(f"skip {f.name}: unknown status {status!r}"); continue
        f.rename(q / "done" / f"{name}.{status}.json"); n += 1
        if status != "uploaded":                 # final: the taken files are done too
            for ext in ("csv", "json"):
                if (q / "taken" / f"{name}.{ext}").exists(): (q / "taken" / f"{name}.{ext}").rename(q / "done" / f"{name}.{ext}")
    return n

def submission_file(st, rid, proto, out, built=False):
    """Run rid's test predictions as the contest's submission file at out (built=True: out is an existing file to check),
    checked against the sample submission."""
    import pandas as pd
    sub_mod, checks = mod("submission"), mod("evaluation.checks")
    r = st.runs[rid]
    while r.get("base"): r = st.runs[r["base"]]           # the configuration the predictions were trained with
    cfg = compose(r.get("overrides") or [])
    out.parent.mkdir(parents=True, exist_ok=True)
    if not built:
        pr = protocol(proto)
        sub, sample = sub_mod.build(ROOT / "artifacts" / "runs" / rid / "preds_test.csv", ROOT / cfg.data.sample_submission,
                                    out, kind=cfg.data.get("submission", "value"), classes=pr.get("classes"),
                                    threshold=pr.get("threshold", 0.5))
    else:
        sub, sample = pd.read_csv(out), pd.read_csv(ROOT / cfg.data.sample_submission)
    ok, msg = checks.submission_format(sub, sample)
    if not ok: fail(f"submission format: {msg}")
    return sub

def cmd_best(a):
    """The best finished run by local evidence (the primary protocol's score), judged or not, written as a submission
    file to upload by hand when no agent can (a usage limit, a crash). Records nothing."""
    st = derive(); prim = project().get("primary_protocol") or fail("research/project.md names no primary_protocol")
    d = protocol(prim)["direction"]
    runs = [r for r in st.runs.values() if r["status"] == "succeeded" and r.get("score") is not None and r.get("protocol") == prim
            and not {r["id"], r.get("protocol_hash"), r.get("data_hash")} & set(st.invalid)
            and (ROOT / "artifacts" / "runs" / r["id"] / "preds_test.csv").exists()]
    if not runs: fail(f"no finished run under {prim} has test predictions")
    b = runs[0]
    for r in runs[1:]:
        if better(d, r["score"], b["score"]): b = r
    out = Path(a.file) if a.file else ROOT / "artifacts" / "submissions" / f"best_{b['id']}_{now():%Y%m%dT%H%M%S}.csv"
    submission_file(st, b["id"], prim, out)
    v = next((s["id"] for s in st.solutions.values() if s["run"] == b["id"]), None)
    print(f"best run under {prim}: {b['id']} ({b.get('by')}), local {b['score']:.5f}, finished {(b.get('ended') or '')[:16]}"
          + (f", solution {v}" if v else ", not minted"))
    print(f"wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}: it passes the submission checks. "
          "Upload it by hand; nothing is recorded.")

def cmd_submit(a):
    st = derive(); p = project(); c = p.get("contest", {}); up = c.get("upload") or {"via": "manual"}
    via = up.get("via", "manual")
    if via not in UPLOAD_VIA: fail(f"contest.upload.via is {via!r}; one of {', '.join(UPLOAD_VIA)}")
    v = st.solutions.get(a.solution) or fail(f"unknown solution {a.solution}")
    asg = st.active_assignment(agent()) or fail("no assignment of yours: submissions need the user's authorisation")
    used = subs_used(st, asg["id"])
    if used >= (asg.get("submissions") or 0): fail(f"assignment {asg['id']} allows {asg.get('submissions') or 0} submissions; {used} used")
    q, not_before = c.get("uploads_per_window"), None
    if q:
        win = timedelta(hours=c.get("quota_window_hours", 24))
        slot = next_slot([parse_t(rlog.upload_t(s)) for s in st.quota_used(c.get("quota_window_hours", 24), c.get("failed_submissions_count", False))],
                         q, win, now())
        if slot > now() + timedelta(seconds=5):
            if via != "queue": fail(f"contest quota {q} per {c.get('quota_window_hours', 24)}h used; next slot {iso(slot)}")
            if asg.get("until") and slot > parse_t(asg["until"]): fail(f"the next free slot {iso(slot)} is after assignment {asg['id']} ends")
            not_before = iso(slot)
    if st.suspect(v["id"]): fail(f"{v['id']} is suspect")
    if v.get("external") and not c.get("external_data_allowed", False): fail("this solution uses external data; the rules forbid it")
    if v.get("pretrained") and not c.get("pretrained_allowed", True): fail("this solution uses pretrained weights; the rules forbid it")
    out = Path(a.file) if a.file else ROOT / "artifacts" / "submissions" / f"{v['id']}_{now():%Y%m%dT%H%M%S}.csv"
    sub = submission_file(st, v["run"], v["protocol"], out, built=bool(a.file))
    ch = content_hash(sub)
    dup = next((s for s in st.submissions if s.get("content_hash") == ch and not s.get("withdrawn") and not s.get("failed")), None)
    same = dup and f"same predictions as the submission of {dup['v']} at {dup['t'][:16]}"
    if a.check:                       # a check uploads nothing: a duplicate is worth knowing, not a refusal
        print(f"OK: {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out} passes all submission checks"
              + (f" ({same}; a real submit needs --again)" if dup and not a.again else "")); return
    if dup and not a.again: fail(f"{out.name} has the {same}; pass --again if a duplicate is intended (e.g. a replicate)")
    ev = append("submit", None, v=v["id"], file=str(out.relative_to(ROOT)) if out.is_relative_to(ROOT) else str(out),
                content_hash=ch, assignment=asg["id"], via=via, **({"not_before": not_before} if not_before else {}))
    if via == "manual":
        print(f"recorded submission of {v['id']}: upload {out.name}, then `score {v['id']} --public <x>`")
    else:
        name = enqueue(ev, out, not_before)
        if via == "queue":
            print(f"queued {name} for the uploader ({'at ' + not_before + ' UTC' if not_before else 'due now'}); "
                  "`collect --wait MIN` records its result")
        else: run_adapter(name, up); collect_results()
    if not st.finals:
        print("  no final pick named yet: `final V-…` records yours now (name it again when it changes), so the record "
              "holds it even if your session ends without warning")

def cmd_collect(a):
    """Record uploader results; with --wait, first wait (bounded) for one to arrive."""
    q = queue_dir()
    if a.wait:
        deadline = time.time() + 60 * a.wait
        while not list((q / "results").glob("*.json")) and time.time() < deadline: time.sleep(min(15, max(1, deadline - time.time())))
    n = collect_results()
    pend = sorted(f.stem for f in (q / "pending").glob("*.json")); taken = sorted(f.stem for f in (q / "taken").glob("*.json"))
    print(f"recorded {n} result(s); pending {', '.join(pend) or 'none'}; with the uploader {', '.join(taken) or 'none'}")

def cmd_withdraw(a):
    """A recorded submission that will not be uploaded: its queued file is removed, unless an uploader has taken it."""
    st = derive()
    sub = next((s for s in reversed(st.submissions) if s["v"] == a.solution and s.get("public") is None
                and not s.get("withdrawn") and not s.get("failed")), None) or fail(f"no open submission of {a.solution} to withdraw")
    reason = stdin_text(CAP_SHORT, "why it will not be uploaded")
    if sub.get("via") not in (None, "manual"):
        q = queue_dir()
        mine = lambda d: [f for f in (q / d).glob("*.json") if json.loads(f.read_text()).get("submission") == sub["id"]]
        pending = mine("pending")
        try:                                   # rename is atomic: either we withdraw the file or the uploader has it
            for f in pending:
                f.with_suffix(".csv").rename(q / "done" / f"{f.stem}.withdrawn.csv"); f.rename(q / "done" / f"{f.stem}.withdrawn.json")
        except FileNotFoundError: pending = []
        if not pending and mine("taken"):
            fail(f"{a.solution}'s file is already with the uploader; its result will arrive through `collect`")
    ev = append("withdraw", None, v=sub["v"], submission=sub["id"], reason=reason)
    print(f"withdrew the submission of {a.solution} recorded {sub['t'][:16]} ({ev['id']})")

def cmd_uploader_prompt(a):
    """A prompt for an agent that uploads from the queue (a browser agent here, or one on another machine)."""
    c = project().get("contest", {}); up = c.get("upload") or {}; q = queue_dir()
    quota = f"{c.get('uploads_per_window')} uploads per {c.get('quota_window_hours', 24)} h" if c.get("uploads_per_window") else "no stated quota"
    print(f"""You upload contest submissions from a queue folder and report what the platform says. Upload nothing else.

Queue: {q}  (on host {socket.gethostname()}; reach it over SSH if you run elsewhere)
Platform submission page: {up.get('url') or '(ask the user)'}
Quota: {quota}. Never upload a file before its manifest's not_before_utc.
Protocol: follow {q / 'PROTOCOL.md'} exactly. In short:
  1. While a file STOP exists in the queue, upload nothing.
  2. Take files from pending/ in filename order, one at a time; move the .csv and .json to taken/ before uploading.
  3. Upload the .csv unchanged on the submission page.
  4. Write results/<name>.json: {{"name": "<name>", "status": "scored|uploaded|failed", "public": <score shown>,
     "uploaded_at": "<UTC time, ISO 8601 ending in Z>", "message": "<the platform's words if it failed>"}}.
     If the score appears later, write the file again with status scored.
Check pending/ every few minutes; the research agent records your results with `research.py collect`.""")

def cmd_score(a):
    st = derive()
    if a.fix:                         # a mistyped score: replace the latest one of this solution
        sub = next((s for s in reversed(st.submissions) if s["v"] == a.solution and s.get("public") is not None), None)
        if not sub: fail(f"{a.solution} has no public score to fix")
        append("score", None, v=a.solution, submission=sub["id"], public=a.public)
        print(f"{a.solution} public {a.public} (was {sub['public']})"); return
    if not any(s["v"] == a.solution and s.get("public") is None and not s.get("failed") for s in st.submissions):
        fail(f"no unscored submission of {a.solution} (uploaded a file outside the CLI? record it first: `submit {a.solution} --file PATH`;"
             " a wrong score: `score ... --fix`)")
    late = not any(s["v"] == a.solution and s.get("public") is None and not s.get("withdrawn") and not s.get("failed") for s in st.submissions)
    append("score", None, v=a.solution, public=a.public)
    print(f"{a.solution} public {a.public}" + ("  (it had been withdrawn, but it was scored: withdrawal cleared)" if late else ""))

def cmd_final(a):
    st = derive(); n = project().get("contest", {}).get("final_selection_count")
    for v in a.solutions:
        if v not in st.solutions: fail(f"unknown solution {v}")
    if n and len(a.solutions) > n: fail(f"the contest takes {n} final selection(s); you named {len(a.solutions)}")
    p = project(); b = st.best(); lines = []
    for i, vid in enumerate(a.solutions):           # each nominee against the record's best, with both judges' noise
        if not b or vid == b: continue
        (lo, ld), (po, pd) = judge(st, st.solutions[vid], st.solutions[b], p)
        lines.append(f"  {vid} vs the best {b}: local {lo} ({ld}); public {po} ({pd})")
        if i == 0 and lo == "lose" and po != "win":   # the main pick; a second pick may hedge
            fail(f"{vid} is locally worse than the best {b} beyond local_noise, and its public score doesn't beat it beyond "
                 f"public_noise: a choice on noise.\n" + lines[-1] + "\nNominate the best, a local tie, or one whose public "
                 "gain exceeds public_noise")
    ev = append("final", None, vs=a.solutions); print("final nominations: " + " ".join(a.solutions) + f" ({ev['id']})")
    if lines: print("\n".join(lines))


# --------------------------------------------------------------------- corrections
AMENDABLE = {"question": {"text", "axis", "source", "origin"}, "assign": {"until", "kind", "submissions", "instruction"},
             "solution": {"external", "pretrained"}, "note": {"text", "kind"}, "verdict": {"value", "reason"},
             "score": {"uploaded_at"}}
CHOICES = {("question", "axis"): AXES, ("question", "origin"): ["agent", "user", "review", "protocol-check"],
           ("verdict", "value"): VERDICTS, ("note", "kind"): ["directive", "message", "environment", "framework_issue"],
           ("assign", "kind"): ["target", "cap"]}
CREATED_BY = {"Q": "question", "A": "assign", "E": "experiment", "V": "solution", "R": "run_queued"}
INSTEAD = {"run_queued": "runs are facts: `stop`, `invalidate` or run again", "run_end": "runs are facts: `invalidate` or run again",
           "experiment": "close it (`--verdict skip` if abandoned) and open another", "solution": "`invalidate` it",
           "submit": "`withdraw` it", "question": "close it with a `skip` verdict"}

def parse_until(s):
    """An ISO time, +90m / +2h from now, or now."""
    if s in (None, "", "none", "null"): return None
    if s == "now": return iso(now())
    m = re.fullmatch(r"\+(\d+)([mh])", s)
    if m: return iso(now() + timedelta(minutes=int(m[1]) * (60 if m[2] == "h" else 1)))
    try: return iso(parse_t(s))
    except ValueError: fail("a time is an ISO time, +90m / +2h, or now")

def cmd_amend(a):
    """Correct a record (--set) or undo it (--retract), by the ID you see: Q-, A-, E-, V-, or the ev- id that the CLI
    prints next to verdicts, notes, promotions, submissions, scores, finals and invalidations."""
    st = derive(); kind = CREATED_BY.get(a.event.split("-")[0])
    target = next((e for e in st.events if e["id"] == a.event or (kind and e["type"] == kind and e.get("ref") == a.event)), None)
    if not target: fail(f"unknown record {a.event}")
    t = target["type"]; why = f" ({INSTEAD[t]})" if t in INSTEAD else ""
    if a.retract:
        if a.set: fail("--retract undoes the whole record; give no --set")
        if t not in rlog.RETRACTABLE: fail(f"a {t} record can't be retracted{why}")
        sets = {}
    else:
        sets = dict(x.split("=", 1) for x in (a.set or []) if "=" in x) or fail("give --set key=value, or --retract")
        allowed = AMENDABLE.get(t, set())
        if set(sets) - allowed:
            fail(f"{sorted(set(sets) - allowed)} cannot be amended on {'an' if t[0] in 'aeiou' else 'a'} {t}" + (f"; amendable: {', '.join(sorted(allowed))}" if allowed else why))
        for k, val in sets.items():
            if CHOICES.get((t, k)) and val not in CHOICES[(t, k)]: fail(f"{t}.{k} must be one of {', '.join(CHOICES[(t, k)])}, not {val!r}")
        if "until" in sets: sets["until"] = parse_until(sets["until"])
        if "submissions" in sets: sets["submissions"] = int(sets["submissions"])
        for k in {"external", "pretrained"} & set(sets): sets[k] = sets[k].lower() in ("1", "true", "yes")
    append("amend", None, target=target["id"], set=sets, retract=a.retract, reason=stdin_text(CAP_SHORT, "a reason"))
    print(("retracted " if a.retract else f"amended {', '.join(f'{k}={v}' for k, v in sets.items())} on ") + a.event
          + (f" ({target['id']})" if target["id"] != a.event else ""))

def cmd_invalidate(a):
    st = derive(); r = a.ref
    hashes = {h for x in list(st.runs.values()) + list(st.solutions.values()) for h in (x.get("data_hash"), x.get("protocol_hash"))}
    if not (r in st.runs or r in st.solutions or r in hashes or (re.fullmatch(r"[\w.-]+", r) and protocol_path(r).exists())):
        fail(f"{r} is not a protocol, run, solution, protocol hash or data hash in the record")
    ev = append("invalidate", r, reason=stdin_text(CAP_SHORT, "a reason"))
    st = derive(); hit = [v for v in st.solutions if st.suspect(v)]
    print(f"invalidated {r} ({ev['id']}); suspect now: {', '.join(hit) or 'none'}; undo: amend {ev['id']} --retract <<'EOF' (and why)")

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
    print(f"assignment  {asg['id'] + '  ' + (f'{abs(left):.0f} min ' + ('left' if left >= 0 else 'over') if left is not None else 'no time limit') + '  (' + asg['kind'] + ')' if asg else 'none'}")
    oth = others_line(st)
    if oth: print(f"others      {oth}")
    b = st.best()
    if b:
        pub = public_of(st, b)
        ev = next((p.get("evidence") for p in reversed(st.promotions) if p["v"] == b), None)
        print(f"best        {b}  local {st.solutions[b]['score']:.5f}" + (f"  public {pub}" if pub is not None else "")
              + (f"  (promoted on {ev} evidence)" if ev else ""))
    else:
        print("best        none")
    sus = [v for v in st.solutions if st.suspect(v)]
    if sus: print(f"suspect     {', '.join(sus)}")
    gaps = seed_gaps(st, p.get("primary_protocol")); noise = p.get("local_noise") or 0
    print(f"judge       {p.get('promotion_judge') or 'UNSET (promote refuses)'}  primary {p.get('primary_protocol')}  "
          f"noise local {noise} / public {c.get('public_noise')}"
          + (seed_gap_line(gaps, noise) if gaps else "; local seed gap not measured yet (`run E-… --like R-… -- seed=1`)"))
    fr = st.frontier()
    print("frontier    " + "  ".join(f"{ax} {len(f['open'])}/{f['tested']}" for ax, f in fr.items()) + "   (open/tested)")
    nxt = next_candidate(st)
    if nxt: print(f"next open   {nxt}")
    k = p.get("stagnation_k", 6); streak, began = st.stall(k, agent())
    print(f"stagnation  {len(streak)}/{k} comparisons since the last promotion or new direction"
          + ("  -> stalled: only `run --new` until one closes" + (" (last fifth: refinements allowed)" if endgame(st) else "")
             + "; `handoff --review` for ideas" if began else ""))
    if st.submissions: print(f"agreement   {agreement_line(st)}")
    ql = quota_line(st, c)
    if ql: print(f"quota       {ql}")
    if c.get("deadline") and c.get("started_at"):
        s0, d0 = parse_t(c["started_at"]), parse_t(c["deadline"])
        if now() >= s0 + 0.9 * (d0 - s0) and not st.finals: print("final       90% of contest time elapsed: nominate with `final V-...`")
    qline = queue_line(st)
    if qline: print(f"queue       {qline}")
    for r in sorted((r for r in st.runs.values() if r["status"] in LIVE), key=lambda r: (r["status"] != "running", r["_qi"] if "_qi" in r else 0)):
        print(f"{r['status']:12s}{live_line(r)}")
    mine = [e for e in st.experiments.values() if not e["closed"] and e.get("by") in (None, agent())]
    if mine:
        print(f"open        {len(mine)} experiment(s): " + ", ".join(
            f"{e['id']} {dur((now() - parse_t(e['t'])).total_seconds())} {len(e['runs'])} run(s)" for e in mine[-5:])
              + (", ..." if len(mine) > 5 else "") + "  (close each, `--verdict skip` if abandoned)")
    if selftest_stale(st): print("selftest    tools/ has no passing selftest: `run` refuses until `selftest` passes")
    open_f = [q for q in st.questions.values() if q.get("origin") == "protocol-check" and not q["verdicts"]]
    if open_f:
        mine = [q for q in open_f if q.get("protocol") in (p.get("primary_protocol"), None)] or open_f
        high = [q for q in mine if q.get("severity") == "high"]; top = (high or mine)[0]
        print(f"validity    {len(mine)} open finding(s), {len(high)} high: {top['id']} {top['text'][:90]}")
    print(f"resources   {resources_line()}")
    for n in [n for n in st.notes if n["kind"] == "message" and n.get("by") != agent()][-3:]:
        print("message     " + f"[{n.get('by') or '?'} {dur((now() - parse_t(n['t'])).total_seconds())} ago] " + n["text"][:110]
              + ("…" if len(n["text"]) > 110 else "") + f"  ({n['id']}" + (": `show` it for the rest)" if len(n["text"]) > 110 else ")"))
    for n in [n for n in st.notes if n["kind"] == "directive"][-3:]:
        print("directive   " + (f"[{n['by']}] " if n.get("by") else "") + n["text"][:110] + f"  ({n['id']})")
    envn = [n for n in st.notes if n["kind"] == "environment"]
    for n in envn[-3:]:
        print(f"environment {'' if n.get('env') == env else '[recheck] '}{n['text'][:100]}  ({n['id']})")
    man = ROOT / "data" / "manifests" / "dataset.yaml"
    if man.exists():
        import yaml
        files = (yaml.safe_load(man.read_text()) or {}).get("files") or {}
        gone = [n for n, e in files.items() if (e or {}).get("role") != "declined" and not (ROOT / "data" / "raw" / n).exists()]
        if gone: print(f"data        missing on this machine: {', '.join(gone[:5])}")
    if st.corrupt: print(f"log         {st.corrupt} unreadable line(s) skipped")
    if a.full:
        for q in st.questions.values(): print("  " + fmt_q(st, q))

def when(t) -> str:
    return (t or "-")[5:16].replace("T", " ")

def since_t(s):
    """--since: 90m / 3h / 2d ago, HH:MM (UTC, today) or an ISO time."""
    if not s: return None
    m = re.fullmatch(r"(\d+)([mhd])", s)
    if m: return iso(now() - timedelta(minutes=int(m[1]) * {"m": 1, "h": 60, "d": 1440}[m[2]]))
    if re.fullmatch(r"\d\d:\d\d", s): return iso(now())[:11] + s + ":00Z"
    try: return iso(parse_t(s))
    except ValueError: fail("--since takes 90m / 3h / 2d, HH:MM (UTC, today) or an ISO time")

def sub_status(s) -> str:
    if s.get("withdrawn"): return "withdrawn"
    if s.get("failed"): return "failed" + (f": {s['failed']}" if isinstance(s["failed"], str) else "")
    if s.get("public") is not None: return f"scored {s['public']}"
    if s.get("uploaded_at"): return "uploaded, no score yet"
    if s.get("not_before") and s["not_before"] > iso(now()): return f"scheduled {when(s['not_before'])}"
    return "waiting for the uploader" if s.get("via") == "queue" else "recorded"

def quota_line(st, c):
    q = c.get("uploads_per_window")
    if not q: return None
    win = c.get("quota_window_hours", 24); used = st.quota_used(win, c.get("failed_submissions_count", False))
    out = f"{max(0, q - len(used))}/{q} left in {win}h window"
    if len(used) >= q:
        slot = next_slot([parse_t(rlog.upload_t(s)) for s in used], q, timedelta(hours=win), now())
        out += f"; next free slot {when(iso(slot))} UTC"
    return out

def run_line(st, r, ref=None) -> str:
    """A run in one line; with ref (a solution), its change against it under the same protocol."""
    sc = f"{r['score']:.5f}" if r.get("score") is not None else r["status"]
    if ref and r.get("score") is not None and ref.get("score") is not None and r["protocol_hash"] == ref["protocol_hash"]:
        sc += f" ({r['score'] - ref['score']:+.5f})"
    elif ref and r.get("score") is not None: sc += f" (under {r['protocol']}, not comparable)"
    return (f"{r['id']}  {sc}" + ("  public-only" if r.get("public_only") else "") + f"  {r['command'][:80]}"
            + (f"  inputs {', '.join(r.get('bases') or [r['base']])}" if r.get("base") else ""))

def show_q(st, q):
    print(f"{q['id']} [{q['axis']}] {q['text']}")
    print(f"  {q.get('origin', 'agent')} idea by {q.get('by') or '?'}, {when(q['t'])}" + (f"; source {q['source']}" if q.get("source") else "")
          + (f"; severity {q['severity']}" if q.get("severity") else ""))
    for e in [e for e in st.experiments.values() if e["q"] == q["id"]]:
        c = st.solutions.get(e.get("compare"))
        print(f"  {e['id']} " + (f"vs {c['id']}" if c else "(exploratory)") + (f", closed {when(e['closed'])}" if e["closed"] else ", open"))
        for rid in e["runs"]: print("    " + run_line(st, st.runs[rid], c))
        for v in [v for v in st.solutions.values() if v["e"] == e["id"]]:
            pub = public_of(st, v["id"]); print(f"    minted {v['id']}" + (f", public {pub}" if pub is not None else "") + ("  (best)" if v["id"] == st.best() else ""))
    for v in st.verdicts(q["id"]): print(f"  {when(v['t'])} {v['value']:11s} {v.get('reason', '')[:200]}{cmp_short(v.get('comparison'))}  ({v['id']})")
    best = st.best(); v = st.latest_verdict(q["id"])
    if v and best and v.get("e"):
        vs = st.solutions[best]; runs = [st.runs[r] for r in v.get("evidence", []) if r in st.runs]
        if runs and runs[0]["protocol_hash"] != vs["protocol_hash"]: print("  scope: latest verdict used a different protocol than the current best")
        base = st.experiments[v["e"]].get("compare")
        if base and base != best: print(f"  scope: latest verdict compared against {base}; current best is {best}")

def show_e(st, e):
    q = st.questions.get(e["q"]) or {}; c = st.solutions.get(e.get("compare"))
    print(f"{e['id']}  {e['q']} [{q.get('axis', '?')}] {q.get('text', '')[:110]}")
    pc = public_of(st, c["id"]) if c else None
    print("  " + (f"vs {c['id']}: local {c['score']:.5f} under {c['protocol']}" + (f", public {pc}" if pc is not None else "") if c and c.get("score") is not None
                  else f"vs {c['id']}" if c else "exploratory (no declared comparison)")
          + (f"; closed {when(e['closed'])}" if e["closed"] else "; open") + (f"; by {e['by']}" if e.get("by") else ""))
    for rid in e["runs"]:
        r = st.runs[rid]; print("  " + run_line(st, r, c))
        if r["status"] in LIVE: print(f"    {r['status']}: {live_line(r)}")
    for v in [v for v in st.verdicts(e["q"]) if v.get("e") == e["id"]]:
        print(f"  verdict {v['value']}: {v.get('reason', '')}")
        if v.get("comparison"): print("    " + comparison_line(v["comparison"]))
    for v in [v for v in st.solutions.values() if v["e"] == e["id"]]: print(f"  minted {v['id']}")

def show_r(st, r):
    print(f"{r['id']}  {r['status']}" + (f"  score {r['score']:.5f}" if r.get("score") is not None else "") + f"  under {r['protocol']}"
          + f"  in {r['e']}" + (f"  by {r['by']}" if r.get("by") else ""))
    print(f"  {r['command']}" + (f"   (commit {(r.get('code') or {}).get('commit')})" if r.get("code") else ""))
    m = r.get("metrics") or {}
    if m.get("per_fold"): print("  folds: " + ", ".join(f"{k}: {v:.5f}" for k, v in m["per_fold"].items() if v is not None))
    if (m.get("drift") or {}).get("notable"): print("  drift: " + ", ".join(f"{k} {v}" for k, v in m["drift"].items() if k != "notable"))
    res = r.get("resources") or {}
    if res: print(f"  took {res.get('seconds')} s, {res.get('max_rss_mb')} MB" + (f", attempt {r['attempts']}" if (r.get("attempts") or 1) > 1 else ""))
    if r.get("error"): print(f"  error: {r['error']}")
    if r.get("base"): print(f"  inputs: {', '.join(r.get('bases') or [r['base']])}")
    if r.get("like"): print(f"  variant of {r['like']}")
    for label, xs in (("variants", [x["id"] for x in st.runs.values() if x.get("like") == r["id"]]),
                      ("input to", [x["id"] for x in st.runs.values() if r["id"] in (x.get("bases") or [x.get("base")])]),
                      ("solutions", [v["id"] for v in st.solutions.values() if v["run"] == r["id"]])):
        if xs: print(f"  {label}: {', '.join(xs)}")
    if r["status"] in LIVE: print(f"  {r['status']}: {live_line(r, log=True)}")

def show_v(st, v):
    pub = public_of(st, v["id"]); q = st.questions.get((st.experiments.get(v["e"]) or {}).get("q")) or {}
    print(f"{v['id']}  local {'-' if v.get('score') is None else format(v['score'], '.5f')} under {v['protocol']}"
          + (f"  public {pub}" if pub is not None else "") + ("  best" if v["id"] == st.best() else "") + ("  SUSPECT" if st.suspect(v["id"]) else ""))
    print(f"  from {v['e']}: {q.get('id')} [{q.get('axis', '?')}] {q.get('text', '')[:100]}")
    print(f"  run {v['run']}" + (f"; parent {', '.join(v['parents'])}" if v.get("parents") else "; no parent")
          + f"; commit {(v.get('code') or {}).get('commit')}" + ("; external data" if v.get("external") else ""))
    for s in v["submissions"]:
        ids = ", ".join(f"{k} {s[k + '_ev']}" for k in ("score", "withdraw") if s.get(k + "_ev"))
        print(f"  submitted {when(s['t'])} ({s['id']}): {sub_status(s)}" + (f" (uploaded {when(s['uploaded_at'])})" if s.get("uploaded_at") else "")
              + f", {s.get('via', 'manual')}, {s.get('assignment') or 'no assignment'}" + (f"  [{ids}]" if ids else ""))
        if s.get("public") is None and not s.get("withdrawn") and s.get("file"): print(f"    file: {s['file']}")
    for p in [p for p in st.promotions if p["v"] == v["id"]]:
        print(f"  promoted {when(p['t'])}" + (f" on {p['evidence']} evidence" if p.get("evidence") else "") + f" ({p['id']})")
    if v["id"] in (st.finals or []): print(f"  nominated as final ({st.finals_ev})")
    for dep in sorted({v["id"], v.get("protocol_hash"), v.get("data_hash"), v.get("run"), v.get("protocol")} & set(st.invalid)):
        x = st.invalid[dep]; print(f"  suspect: {dep} invalidated {when(x['t'])} ({x['id']}): {x.get('reason', '')[:100]}")
    print(f"  how it's built: recipe {v['id']}")

def show_a(st, x):
    left = minutes_left(x)
    print(f"{x['id']}  by {x.get('by') or '?'}: {x.get('kind')} budget, "
          + ("no time limit" if left is None else f"until {when(x['until'])} ({abs(left):.0f} min {'left' if left >= 0 else 'over'})")
          + f", {x.get('submissions', 0)} submission(s) allowed, {subs_used(st, x['id'])} used")
    print(f"  {x.get('instruction', '')}")

def show_proto(st, pid):
    """A protocol: its file, the runs scored under it, and its latest validity check."""
    p, f = protocol(pid), protocol_path(pid)
    print(f"{pid}  {f.relative_to(ROOT)}  hash {p['hash'][:12]}" + ("  (primary)" if project().get("primary_protocol") == pid else ""))
    print("  " + f.read_text().strip().replace("\n", "\n  "))
    runs = [r for r in st.runs.values() if r.get("protocol") == pid and r.get("score") is not None]
    if runs:
        best = runs[0]
        for r in runs[1:]:
            if better(p.get("direction", "minimize"), r["score"], best["score"]): best = r
        old = sum(r["protocol_hash"] != p["hash"] for r in runs)
        print(f"  {len(runs)} scored runs; best {best['id']} {best['score']:.5f}" + (f"; {old} under an earlier version of the file" if old else ""))
    ev = [v for v in st.validity if v.get("protocol_hash") == p["hash"]]
    if ev:
        adv = (ev[-1].get("summary") or {}).get("adversarial") or {}; fs = ev[-1].get("findings", [])
        print(f"  validity: holdout-vs-test AUC {adv.get('protocol')}, random-vs-test {adv.get('random')}; "
              f"{len(fs)} findings ({sum(x['severity'] == 'high' for x in fs)} high)  (`validity {pid}` for the details)")

def show_event(st, eid):
    """Any event by its ev- ID, in full: a note's or message's whole text (status and handoff shorten them), a verdict,
    a promotion, a submission, with amendments applied."""
    e = next((x for x in st.events if x["id"] == eid), None) or fail(f"unknown id {eid}")
    am = [x for x in st.events if x["type"] == "amend" and x.get("target") == eid]
    for x in am: e = {**e, **{k: v for k, v in (x.get("set") or {}).items() if k not in rlog.PROTECTED}}
    print(f"{eid}  {e['type']}" + (f" [{e['kind']}]" if e.get("kind") else "") + f"  {when(e['t'])}  by {e.get('by') or '?'}"
          + (f"  on {e['ref']}" if e.get("ref") else "") + ("  (retracted)" if any(x.get("retract") for x in am) else ""))
    if e.get("text"): print("  " + e["text"].replace("\n", "\n  "))
    for k, v in e.items():
        if k not in ("id", "t", "type", "by", "ref", "text", "kind", "env"): print(f"  {k}: {json.dumps(v, default=str)[:600]}")

def cmd_show(a):
    st = derive(); i = a.id
    if i.startswith("proto-") and protocol_path(i).exists(): return show_proto(st, i)
    if i.startswith("ev-"): return show_event(st, i)
    ent = (st.questions.get(i) or st.experiments.get(i) or st.runs.get(i) or st.solutions.get(i) or st.assignments.get(i))
    if not ent: fail(f"unknown id {i}")
    if a.raw:                         # the stored fields, for questions about what the log holds
        print("\n".join(f"{k}: {json.dumps(v, default=str)[:600]}" for k, v in ent.items() if not k.startswith("_"))); return
    {"Q": show_q, "E": show_e, "R": show_r, "V": show_v, "A": show_a}[i.split("-")[0]](st, ent)

def cmd_submissions(a):
    st = derive(); c = project().get("contest", {}); t0 = since_t(a.since)
    subs = [s for s in st.submissions if (not a.solutions or s["v"] in a.solutions) and (not t0 or s["t"] >= t0)]
    if not subs: print("no submissions" + (" match" if a.solutions or t0 else " yet"))
    else: print(f"{'recorded':12s} {'solution':9s} {'local':>9s} {'public':>9s}  {'status':28s} assignment  via")
    for s in subs[-a.last:]:
        v = st.solutions.get(s["v"]) or {}
        print(f"{when(s['t']):12s} {s['v']:9s} " + (f"{v['score']:9.5f}" if v.get("score") is not None else f"{'-':>9s}")
              + f" {str(s['public']) if s.get('public') is not None else '-':>9s}  {sub_status(s)[:28]:28s} {s.get('assignment') or '-':11s} {s.get('via', 'manual')}")
    ql = quota_line(st, c)
    if ql: print(f"quota: {ql}")

def event_line(st, e) -> str:
    t, ref = e["type"], e.get("ref")
    q = lambda qid: (st.questions.get(qid) or {}).get("text", "")[:70]
    return {
        "assign": lambda: f"assignment {ref}: {e.get('instruction', '')[:100]}",
        "question": lambda: f"idea {ref} [{e.get('axis')}] {e.get('text', '')[:90]}",
        "experiment": lambda: f"experiment {ref} on {e.get('q')}" + (f" vs {e['compare']}" if e.get("compare") else "") + f": {q(e.get('q'))}",
        "run_queued": lambda: f"run {ref} queued in {e.get('e')}: {e.get('command', '')[:80]}",
        "run_start": lambda: f"run {ref} started",
        "run_resumed": lambda: f"run {ref} resumed",
        "run_evicted": lambda: f"run {ref} evicted for memory (back at the front of the queue)",
        "run_end": lambda: f"run {ref} {e.get('status')}" + (f" {e['score']:.5f}" if e.get("score") is not None else f": {e.get('error') or ''}"[:80]),
        "verdict": lambda: f"verdict {e.get('q')} {e.get('value')}: {e.get('reason', '')[:90]}{cmp_short(e.get('comparison'))}",
        "close": lambda: f"closed {ref}",
        "solution": lambda: f"solution {ref} from {e.get('e')}, local {e.get('score')}",
        "promote": lambda: f"promoted {e.get('v')}" + (f" on {e['evidence']} evidence" if e.get("evidence") else ""),
        "submit": lambda: f"submitted {e.get('v')} via {e.get('via', 'manual')}",
        "score": lambda: f"public score {e.get('v')} {e.get('public')}",
        "upload": lambda: f"upload {e.get('v')} {e.get('status')}",
        "withdraw": lambda: f"withdrew {e.get('v')}",
        "note": lambda: f"note [{e.get('kind')}] {e.get('text', '')[:100]}",
        "validity": lambda: f"validity check {e.get('protocol')}: {len(e.get('findings') or [])} finding(s)",
        "final": lambda: f"final {', '.join(e.get('vs') or [])}",
        "selftest": lambda: "selftest passed",
        "amend": lambda: f"amended {e.get('target')}" + (" (retracted)" if e.get("retract") else f": {e.get('set')}"),
        "invalidate": lambda: f"invalidated {ref}",
    }.get(t, lambda: f"{t} {ref or ''}")()

def cmd_timeline(a):
    st = derive(); t0 = since_t(a.since)
    evs = [e for e in st.events if (not t0 or e["t"] >= t0) and (not a.by or (e.get("by") or "").startswith(a.by))]
    for e in evs[-a.last:] if not t0 else evs: print(f"{when(e['t'])} {e.get('by') or '?':14s} {event_line(st, e)}")
    if not evs: print("no events" + (" since then" if t0 else ""))

def cmd_search(a):
    """Questions (text, source, verdict reasons) first, then runs, notes and assignments, ranked by the terms they share."""
    st = derive(); text = " ".join(a.terms); low = [t.lower() for t in a.terms]
    score = lambda hay: text_match(text, hay, inside=True)
    qs = related(st, text, n=10, inside=True, axis=a.axis)
    for q in qs: print(fmt_q(st, q))
    if a.axis: return
    other = [(score(r.get("command", "") + " " + " ".join(r.get("overrides") or []) + " " + (r.get("error") or "")), r["t"],
              f"{r['id']} run {r['score']:.5f}" if r.get("score") is not None else f"{r['id']} run {r['status']}", r.get("command", ""))
             for r in st.runs.values()]
    other += [(score(n["text"]), n["t"], f"note [{n['kind']}] {when(n['t'])}", n["text"]) for n in st.notes]
    other += [(score(x.get("instruction")), x["t"], f"{x['id']} assignment", x.get("instruction", "")) for x in st.assignments.values()]
    hits = sorted((o for o in other if o[0]), key=lambda o: (o[0], o[1]), reverse=True)[:10]
    if hits and qs: print()
    def snippet(body):                # the text around the first match, when it lies past the start
        at = min([i for i in (body.lower().find(t) for t in low) if i >= 0] or [0])
        return body[:110] if at < 70 else "..." + body[at - 40: at + 70]
    for _, _, head, body in hits: print(f"{head}: {snippet(body)}")
    if not qs and not hits: print("nothing matches")


# --------------------------------------------------------------------- recipes and handoffs
def flat(d, pre=""):
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict): out.update(flat(v, f"{pre}{k}."))
        else: out[f"{pre}{k}"] = v
    return out

def settings_lines(rdir: Path) -> list[str]:
    """The resolved settings of the config groups a run chose, from the config.yaml it wrote."""
    import textwrap, yaml
    try: cfg = yaml.safe_load((rdir / "config.yaml").read_text()) or {}
    except (OSError, yaml.YAMLError): return []
    out = []
    for group in ("model", "features", "data"):
        if not isinstance(cfg.get(group), dict): continue
        keys = flat(cfg[group]); t = keys.pop("_target_", None); keys.pop("_partial_", None)
        if group == "data": keys = {k: v for k, v in keys.items() if k in ("train", "target", "prepare", "submission")}
        label = f"{group} ({'.'.join(str(t).split('.')[-2:])})" if t else group
        text = ", ".join(f"{k}={v}" for k, v in keys.items() if v not in (None, "", [], {}))
        out += textwrap.wrap(f"{label}: {text}" if text else label, 112, subsequent_indent="    ")
    top = {k: cfg[k] for k in ("seed", "exclude") if cfg.get(k) not in (None, 0, [])}
    if top: out.append(", ".join(f"{k}={v}" for k, v in top.items()))
    return out

def script_line(rdir: Path) -> str:
    """What a run's script says it does: its first comment or docstring line."""
    try: lines = (rdir / "script.py").read_text().splitlines()
    except OSError: return "script: not on this machine"
    first = next((l.strip() for l in lines if l.strip()), "")
    desc = first.lstrip("#").strip() if first.startswith("#") else first.strip("\"' ") if first.startswith(('"""', "'''")) else ""
    return f"script ({len(lines)} lines): " + (desc or "no description (start a script with a # line saying what it does)")

def build_lines(st, rid, depth=1, seen=None) -> list[str]:
    """How a run was built: its command, settings or script, code commit; then its input runs, the same way."""
    seen = set() if seen is None else seen; pad = "  " * depth; r = st.runs.get(rid)
    if not r: return [f"{pad}{rid}: not in the log"]
    if rid in seen: return [f"{pad}{rid} (above)"]
    seen.add(rid); rdir = RUNS / rid
    out = [f"{pad}{rid}  {r['command']}" + (f"   score {r['score']:.5f}" if r.get("score") is not None else f"   {r['status']}")
           + f"   commit {(r.get('code') or {}).get('commit', '?')}" + (f"   variant of {r['like']}" if r.get("like") else "")]
    if r["command"].startswith("python script.py"):
        out.append(f"{pad}    {script_line(rdir)}")
        if r.get("overrides"): out.append(f"{pad}    overrides: {' '.join(r['overrides'])}")
    out += [f"{pad}    {l}" for l in settings_lines(rdir)]
    for b in r.get("bases") or ([r["base"]] if r.get("base") else []):
        out += build_lines(st, b, depth + 1, seen)
    return out

def variant_lines(st, rid) -> list[str]:
    r0 = st.runs[rid]; mine = set(r0.get("overrides") or []); out = []
    for r in (r for r in st.runs.values() if r.get("like") == rid):
        diff = " ".join(o for o in r.get("overrides") or [] if o not in mine) or "(same overrides)"
        sc = (f"score {r['score']:.5f}" + (f" ({r['score'] - r0['score']:+.5f})" if r0.get("score") is not None else "")
              if r.get("score") is not None else r["status"])
        out.append(f"  {r['id']}  {diff}   {sc}")
    return out

def change_lines(st, vid) -> list[str]:
    """The accepted solutions from the baseline to vid, each with its change against its parent."""
    chain, v = [], st.solutions.get(vid)
    while v and v not in chain: chain.append(v); v = st.solutions.get((v.get("parents") or [None])[0])
    out, prev = [], None
    for v in reversed(chain):
        q = st.questions.get((st.experiments.get(v["e"]) or {}).get("q")) or {}
        loc, pub = v.get("score"), public_of(st, v["id"]); ppub = public_of(st, prev["id"]) if prev else None
        dl = ("" if not prev else " (other protocol)" if v.get("protocol_hash") != prev.get("protocol_hash")
              else f" ({loc - prev['score']:+.5f})" if loc is not None and prev.get("score") is not None else "")
        dp = f" ({pub - ppub:+.4g})" if pub is not None and ppub is not None else ""
        out.append(f"  {v['id']}  " + f"local {'-' if loc is None else f'{loc:.5f}'}{dl}".ljust(34)
                   + f"public {'-' if pub is None else pub}{dp}".ljust(24) + f"[{q.get('axis', '?')}] {q.get('text', '')[:80]}")
        prev = v
    return out

def recipe_lines(st, ref) -> list[str]:
    """A solution (or run): how it is built, its variants, and what each accepted change added."""
    if ref in st.runs:
        var = variant_lines(st, ref)
        return ["built by"] + build_lines(st, ref) + ([f"variants of {ref} (run --like)"] + var if var else [])
    v = st.solutions[ref]; pub = public_of(st, ref)
    try: way = {"minimize": ", lower is better", "maximize": ", higher is better"}.get(protocol(v["protocol"]).get("direction"), "")
    except OSError: way = ""
    out = [f"{ref}  local {'-' if v.get('score') is None else format(v['score'], '.5f')}" + (f"  public {pub}" if pub is not None else "")
           + f"  ({v['protocol']}{way})" + ("  best" if ref == st.best() else "") + ("  SUSPECT" if st.suspect(ref) else ""),
           "built by"] + build_lines(st, v["run"])
    var = variant_lines(st, v["run"])
    if var: out += [f"variants of {v['run']} (run --like)"] + var
    return out + ["changes, each against the one above"] + change_lines(st, ref)

def cmd_recipe(a):
    st = derive(); ref = a.id or st.best() or fail("no best solution yet: name one, recipe V-... (or a run, R-...)")
    if ref not in st.solutions and ref not in st.runs: fail(f"unknown solution or run {ref}")
    print("\n".join(recipe_lines(st, ref)))

def sec_task():
    pm = ROOT / "research" / "project.md"; text = pm.read_text() if pm.exists() else ""
    return ["## Task", (text.split("---", 2)[2] if text.count("---") >= 2 else text).strip()[:1500] or "(no brief in research/project.md)", ""]

def sec_best(st):
    b = st.best(); return ["## Best"] + (recipe_lines(st, b) if b else ["none yet"]) + [""]

def sec_judge(p):
    return ["## Judge", f"promotion_judge {p.get('promotion_judge')}, primary protocol {p.get('primary_protocol')}, "
            f"noise local {p.get('local_noise') or 0} / public {p.get('contest', {}).get('public_noise')}", ""]

def sec_search(st, p):
    import collections
    streak, began = st.stall(p.get("stagnation_k", 6), agent())
    out = ["## Search so far", "  ".join(f"{ax} {len(f['open'])} open / {f['tested']} tested" for ax, f in st.frontier().items())]
    if began:
        axes = collections.Counter(st.questions[e["q"]]["axis"] for e in streak)
        out.append(f"stalled since {began[5:16]}: {len(streak)} comparisons without a promotion, on "
                   + ", ".join(f"{ax} {n}" for ax, n in axes.most_common()))
    return out + [""]

def sec_verdicts(st, n=15):
    out = ["## Recent verdicts (newest last)"]
    for v in sorted((v for q in st.questions.values() for v in q["verdicts"]), key=lambda v: v["_i"])[-n:]:   # retracted ones are gone
        q = st.questions[v["q"]]; out.append(f"- [{q['axis']}] {q['text'][:110]} -> {v['value']}: {v.get('reason', '')[:160]}{cmp_short(v.get('comparison'))}")
    return out + [""]

def sec_findings(st):
    vf = [q for q in st.questions.values() if q.get("origin") == "protocol-check" and not q["verdicts"]]
    return (["## Open validity findings"] + ([f"- {q['id']} [{q.get('severity', '?')}] {q['text'][:150]}"
            for q in sorted(vf, key=lambda q: q.get("severity") != "high")] or ["none"]) + [""])

def sec_open(st):
    qs = [q for q in st.questions.values() if not q["verdicts"]][-10:][::-1]
    return ["## Open questions (newest first)"] + ([f"- {q['id']} [{q['axis']}] {q['text'][:110]}" for q in qs] or ["none"]) + [""]

def review_brief(st, p):
    """`handoff --review`: a brief for an outside review by a fresh agent. Blind first: the task, the data and the rules,
    with the search record in a file read only in step 2, so the reviewer looks at the data before the incumbent's
    framing. It reports signals with evidence, not verdicts from a quick test (tested on a stall: reviewers that judged
    by their own quick test dropped the direction that mattered; told not to, they ranked it first)."""
    rec = ROOT / "artifacts" / "review" / f"record_{now():%Y%m%dT%H%M%S}.md"; rec.parent.mkdir(parents=True, exist_ok=True)
    body = sec_best(st) + sec_judge(p) + sec_search(st, p) + sec_verdicts(st)
    body += ["## Rejected ideas whose conditions changed since"]
    for qid in st.retest_candidates() or []:
        q = st.questions[qid]; v = q["verdicts"][-1]
        body.append(f"- {qid} [{q['axis']}] {q['text'][:110]} (rejected {v['t'][:10]}: {v.get('reason', '')[:120]})")
    if not st.retest_candidates(): body.append("none")
    rec.write_text("\n".join(["# The search record"] + body + [""] + sec_findings(st) + sec_open(st)).rstrip() + "\n")
    out = ["# Review brief", "",
           "You are a fresh reviewer of a machine-learning contest search. Work in two steps.",
           "STEP 1, blind: from the task, the data and the rules below only (do not open the record yet), study the data "
           "and write down the directions you would pursue. Report every pattern you find that relates to the target, with "
           "its evidence, even when your quick test of it shows no gain: you have minutes and the search has hours, and a "
           "quick test often uses the wrong form, too little data or too few rounds. Never drop a direction for a null quick "
           "test; say how you tested it and what a full test should look like.",
           f"STEP 2: read the search record, {rec.relative_to(ROOT)}. Drop a direction only if the record tried it in that "
           "form. Bring back an idea the record rejected only when something changed since that bears on why it failed "
           "(e.g. it lacked a signal that a new data view now supplies, or a fixed bug spoiled its test): name the change "
           "and the reason it removes. The record lists candidates under 'Rejected ideas whose conditions changed since'; "
           "most won't qualify.",
           "Stay within the contest's rules on outside material (some forbid looking up the data's origin or solutions to "
           "it); papers and documentation on methods are fine. Write nothing into the repository but a scratch folder.",
           "Return directions one per line as `axis | direction | evidence or source` (axis one of " + ", ".join(AXES) +
           "), new directions first; give a URL, arXiv id or DOI for any idea from outside.", ""]
    out += sec_task() + ["## Data", f"{ROOT / 'data' / 'raw'} (read only)", ""]
    print("\n".join(out).rstrip())

def cmd_handoff(a):
    """Everything a new session or another agent needs to take over, derived from the log (--review: the material
    for an outside review)."""
    st = derive(); p = project(); c = p.get("contest", {})
    if a.review: return review_brief(st, p)
    out = ["# Handoff", "",
           "You are taking over work on this machine-learning contest. Everything below is derived from the log "
           "(research/log.jsonl, written only by research.py); `show ID` gives detail and `status` the short view. "
           "The assignments say what each agent was asked to do; the work in flight is still running or open.", ""]
    out += sec_task() + sec_best(st) + sec_judge(p)
    latest = {}
    for x in st.assignments.values(): latest[x.get("by")] = x
    out.append("## Assignments (each agent's latest)")
    for by, x in latest.items():
        left = minutes_left(x)
        out.append(f"- {x['id']} {by or '?'}: " + ("no time limit" if left is None else f"{left:.0f} min left" if left > 0 else "time is up")
                   + f", {x.get('kind')}, {x.get('submissions', 0)} submission(s): {x.get('instruction', '')[:300]}")
    out += ["none"] if not latest else []
    out += ["", "## In flight"]
    live = sorted((r for r in st.runs.values() if r["status"] in LIVE), key=lambda r: (r["status"] != "running", r.get("_qi", 0)))
    out += [f"- {r['status']} {live_line(r)}" for r in live]
    for e in [e for e in st.experiments.values() if not e["closed"]][-15:]:
        q = st.questions.get(e["q"]) or {}
        runs = ", ".join(f"{rid} {st.runs[rid]['score']:.5f}" if st.runs[rid].get("score") is not None else f"{rid} {st.runs[rid]['status']}"
                         for rid in e["runs"]) or "no runs yet"
        out.append(f"- open {e['id']} [{q.get('axis', '?')}] {q.get('text', '')[:90]}"
                   + (f" vs {e['compare']}" if e.get("compare") else " (exploratory)") + f"; {runs}" + (f" ({e['by']})" if e.get("by") else ""))
    out += ["nothing running or open"] if len(out) and out[-1] == "## In flight" else []
    out += ["", "## Contest"]
    ql = quota_line(st, c)
    if ql: out.append(f"quota {ql}; uploads via {(c.get('upload') or {}).get('via', 'manual')}")
    if c.get("deadline"): out.append(f"deadline {c['deadline']}")
    if st.submissions: out.append(f"agreement: {agreement_line(st)}")
    for s in st.submissions[-6:]:
        out.append(f"- {s['t'][:16]} {s['v']} " + (f"public {s['public']}" if s.get("public") is not None
                                                  else "withdrawn" if s.get("withdrawn") else "failed" if s.get("failed") else "no score yet"))
    ms = [n for n in st.notes if n["kind"] == "message"][-10:]
    out += ["", "## Messages between agents (newest last)"] + ([f"- {when(n['t'])} [{n.get('by') or '?'}] {n['text'][:300]}{'…' if len(n['text']) > 300 else ''} ({n['id']})" for n in ms] or ["none"])
    ds = [n for n in st.notes if n["kind"] == "directive"]
    out += ["", "## Directives (standing instructions; retire one with amend ID --retract <<'EOF' and why)"] + (
        [("- " + (f"[{n['by']}] " if n.get("by") else "") + n["text"][:300] + f" ({n['id']})") for n in ds] or ["none"])
    env = rlog.env_stamp(); en = [n for n in st.notes if n["kind"] == "environment"][-6:]
    out += ["", "## Environment"] + ([f"- {'' if n.get('env') == env else '[recheck] '}{n['text'][:200]} ({n['id']})" for n in en] or ["none"]) + [""]
    out += sec_search(st, p) + sec_verdicts(st) + sec_findings(st) + sec_open(st)
    nxt = next_candidate(st)
    print("\n".join(out + ["## Next", f"next open: {nxt}" if nxt else "no open question: log ideas"]))

def cmd_report(a):
    st = derive(); b = st.best()
    print("# Report\n")
    print(f"**Best:** {b} (local {st.solutions[b]['score']:.5f})\n" if b else "**Best:** none\n")
    if b: print("## Best recipe\n\n```\n" + "\n".join(recipe_lines(st, b)) + "\n```\n")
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
    """Runs left without a supervisor (a reboot, a killed process): a queued one gets a new supervisor; one whose
    process is gone is marked failed (`run --resume` continues it)."""
    st = derive(); host = socket.gethostname(); n = 0
    for r in st.runs.values():
        if r["status"] not in LIVE: continue
        if r.get("host") != host: print(f"{r['id']} runs on {r.get('host')}: can't verify from here"); continue
        rid, launch = r["id"], (RUNS / r["id"] / "launch.json").exists()
        if supervisor_alive(r) or (not launch and alive(r.get("pid"))): continue     # (runs from before supervisors)
        if r["status"] == "queued" and launch:
            spawn_supervisor(rid); n += 1; print(f"{rid} was queued with no supervisor: started a new one")
        elif r["status"] == "running" and owns(r.get("pid"), rid):
            print(f"{rid} still runs (pid {r['pid']}), but nothing supervises it, so nothing will score it: "
                  f"`stop {rid}`, then `run --resume {rid}`")
        else:
            append("run_end", rid, status="failed", error="process gone (reconciled)"); n += 1
            print(f"{rid} was not running: marked failed" + (f"; `run --resume {rid}` continues it" if launch else ""))
    print(f"reconciled {n} run(s)")

def cmd__stop_hook(a):
    """Claude Code's Stop hook (.claude/settings.json): when the agent stops with more than 10 minutes left on a
    `target` assignment, say so. Attended, it tells the user (a systemMessage) and never blocks. Unattended
    (RESEARCH_UNATTENDED, set by `launch.sh unattended`) nobody would read that, so it sends the agent back to work,
    at most once every 5 minutes so an agent with nothing left to do can still stop. It never fails loudly."""
    try:
        st = derive(); me = agent(); asg = st.active_assignment(me); left = remaining(st)
        if not asg or asg.get("kind") != "target" or left is None or left <= 10: return
        p = project(); _, began = st.stall(p.get("stagnation_k", 6), agent()); nxt = next_candidate(st)
        n_open = sum(len(f["open"]) for f in st.frontier().values())
        live = [r for r in st.runs.values() if r["status"] in LIVE and r.get("by") == me]
        msg = (f"Stopped with {left:.0f} min left on {asg['id']} (target budget): {n_open} open question(s)"
               + (f"; next open {nxt}" if nxt else "") + (f"; {len(live)} run(s) still queued or running" if live else "")
               + ("; stalled: only `run --new` until one closes (`handoff --review` for ideas)" if began else "") + ".")
        mark = RUNS.parent / ".stop_hook" / re.sub(r"\W", "_", me)
        last = mark.stat().st_mtime if mark.exists() else 0
        if os.environ.get("RESEARCH_UNATTENDED") and time.time() - last > 300:
            mark.parent.mkdir(parents=True, exist_ok=True); mark.touch()
            print(json.dumps({"decision": "block", "reason": msg + " A target budget means use the time. If everything left "
                              "ties within noise, change direction: a new view of the data, a new model family, an objective, or "
                              "an outside review by a fresh agent. If nothing useful is left even so, say why and stop again."}),
                  file=sys.__stdout__)
        else:
            print(json.dumps({"systemMessage": msg}), file=sys.__stdout__)
    except Exception:
        pass

def cmd_worktree(a):
    """A checkout for a parallel agent: its own code branch, sharing the main checkout's log, project settings, runs,
    data and .venv."""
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
    link_shared(path, main)
    print(f"worktree {path} (branch {a.name}): its own code; log, project.md, runs, data and .venv shared with {main}"); ident(path)
    print(f"  start an agent there: ./launch.sh attended claude --worktree {a.name}   (or codex)")

SHARED_FILES = ("research/log.jsonl", "research/project.md")

def link_shared(path: Path, main: Path):
    """Link a worktree's shared paths to the main checkout's: the log, project.md, runs, data and .venv."""
    log = main / "research" / "log.jsonl"
    # the shared paths are links inside the worktree; keep them out of git whatever the project's .gitignore says
    # (excludes never touch tracked files, so the main checkout's tracked log is unaffected)
    excl = Path(git("rev-parse", "--path-format=absolute", "--git-common-dir").strip()) / "info" / "exclude"
    have = excl.read_text().splitlines() if excl.exists() else []
    missing = [x for x in ("/artifacts", "/data/raw", "/.venv", "/research/log.jsonl", "/research/project.md") if x not in have]
    if missing: excl.parent.mkdir(parents=True, exist_ok=True); excl.write_text("\n".join(have + missing) + "\n")
    for rel, target in {"research/log.jsonl": log, "research/project.md": main / "research" / "project.md",
                        "artifacts": main / "artifacts", "data/raw": main / "data" / "raw",
                        ".venv": main / ".venv"}.items():
        if rel == ".venv" and not target.exists(): continue
        if rel in ("artifacts", "data/raw"): target.mkdir(parents=True, exist_ok=True)
        dst = path / rel
        if dst.is_symlink():
            if dst.resolve() == target.resolve(): continue
            dst.unlink()
        elif dst.exists():
            if rel not in ("research/log.jsonl", "research/project.md"): fail(f"{dst} exists and is not a link to the main checkout; move it away first")
            # the branch's checked-out copies of the log and project.md give way to the shared ones; git stops tracking
            # changes to them here (the main checkout commits them)
            subprocess.run(["git", "update-index", "--skip-worktree", rel], cwd=path, capture_output=True); dst.unlink()
        dst.parent.mkdir(parents=True, exist_ok=True); dst.symlink_to(target)

def cmd_merge(a):
    """Merge another agent's branch into this checkout's. In a worktree the shared log and project.md are links that git
    is told to leave alone, and a plain `git merge` stops at them; they give way to the branch's copies for the merge
    and come back after, conflicts or not. (A worktree never commits them, so they merge cleanly.)"""
    main = rlog.main_root()
    if main == ROOT: sys.exit(subprocess.run(["git", "merge", "--no-edit", a.branch], cwd=ROOT).returncode)
    for rel in SHARED_FILES:
        subprocess.run(["git", "update-index", "--no-skip-worktree", rel], cwd=ROOT, capture_output=True)
        if (ROOT / rel).is_symlink(): (ROOT / rel).unlink()
        subprocess.run(["git", "checkout", "--", rel], cwd=ROOT, capture_output=True)
    try: rc = subprocess.run(["git", "merge", "--no-edit", a.branch], cwd=ROOT).returncode
    finally: link_shared(ROOT, main)
    if rc: print("the merge stopped (see git's message above); the shared log and project.md are linked again")
    sys.exit(rc)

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
    x = sp.add_parser("run"); x.add_argument("experiment", nargs="?"); x.add_argument("--script", action="store_true")
    x.add_argument("--base", metavar="R-ID[,R-ID...]", help="post-process (or combine) these runs' predictions (with --script; the CLI scores the result)")
    x.add_argument("--like", metavar="R-ID", help="a variant of this run: its command, script and inputs, with your overrides on top")
    x.add_argument("--sweep", action="append", metavar="KEY=V1,V2,...", help="one run per value (every combination over several --sweep)")
    x.add_argument("--new", action="store_true", help="a new direction, not derived from the best (data view, model family, objective, member)")
    x.add_argument("--resume", metavar="R-ID", help="start a failed, stopped or timed-out run again in its folder (RESEARCH_RESUME=1)")
    x.add_argument("--timeout", type=float, metavar="MIN", help="stop the run if it runs longer than MIN minutes")
    x.add_argument("--wait", action="store_true", help=f"then wait for it, as `wait` does (up to {WAIT_MIN} min)")
    x.add_argument("-q", "--quiet", action="store_true", help="print only the run ID")
    x.add_argument("rest", nargs="*", help="config overrides, best given after --")
    x = sp.add_parser("wait", help="wait for runs to end (default: your queued and running runs)"); x.add_argument("runs", nargs="*")
    x.add_argument("--timeout", type=float, metavar="MIN", help=f"stop waiting after MIN minutes (default {WAIT_MIN}; 0: until they end)")
    x = sp.add_parser("stop", help="stop queued or running runs (a reason on stdin is optional)"); x.add_argument("runs", nargs="+")
    x = sp.add_parser("_supervise", help=argparse.SUPPRESS); x.add_argument("run")
    sp.add_parser("_stop_hook", help=argparse.SUPPRESS)
    x = sp.add_parser("close"); x.add_argument("experiment"); x.add_argument("--verdict", choices=VERDICTS)
    x.add_argument("-q", "--quiet", action="store_true", help="print only the minted solution ID")
    x.add_argument("--mint", "--changed", dest="changed", action="store_true",
                   help="make the best run a solution (V-...) to compare against, promote and submit")
    x.add_argument("--external", action="store_true"); x.add_argument("--pretrained", action="store_true")
    x = sp.add_parser("verdict"); x.add_argument("question"); x.add_argument("--value", required=True, choices=VERDICTS)
    x.add_argument("--evidence", nargs="*")
    x = sp.add_parser("promote"); x.add_argument("solution")
    x = sp.add_parser("submit"); x.add_argument("solution"); x.add_argument("--file"); x.add_argument("--check", action="store_true")
    x.add_argument("--again", action="store_true", help="allow predictions identical to an earlier submission")
    x = sp.add_parser("best", help="the best finished run by local score, as a submission file to upload by hand; records nothing")
    x.add_argument("--file", help="where to write it (default artifacts/submissions/best_R-…_TIME.csv)")
    x = sp.add_parser("collect"); x.add_argument("--wait", type=float, metavar="MIN", help="wait up to MIN minutes for a result")
    x = sp.add_parser("withdraw"); x.add_argument("solution")
    sp.add_parser("uploader-prompt")
    x = sp.add_parser("score"); x.add_argument("solution"); x.add_argument("--public", type=float, required=True)
    x.add_argument("--fix", action="store_true", help="replace the solution's latest public score (a typo)")
    x = sp.add_parser("final"); x.add_argument("solutions", nargs="+")
    x = sp.add_parser("note", help="directive (the user's standing instruction), message (to the other agents), environment, framework_issue")
    x.add_argument("--kind", required=True, choices=["directive", "message", "environment", "framework_issue"])
    x = sp.add_parser("amend", help="correct (--set) or undo (--retract) a record, by the ID shown")
    x.add_argument("event", metavar="ID"); x.add_argument("--set", nargs="*", metavar="KEY=VALUE"); x.add_argument("--retract", action="store_true")
    x = sp.add_parser("invalidate"); x.add_argument("ref")
    sp.add_parser("manifest")
    x = sp.add_parser("status"); x.add_argument("--full", action="store_true")
    x = sp.add_parser("show"); x.add_argument("id"); x.add_argument("--raw", action="store_true", help="the stored fields")
    x = sp.add_parser("submissions", help="submissions with local and public scores and their status")
    x.add_argument("solutions", nargs="*"); x.add_argument("--since", metavar="WHEN", help="90m / 3h / 2d, HH:MM (UTC) or ISO")
    x.add_argument("--last", type=int, default=30)
    x = sp.add_parser("timeline", help="recent events, one line each")
    x.add_argument("--since", metavar="WHEN", help="90m / 3h / 2d, HH:MM (UTC) or ISO"); x.add_argument("--last", type=int, default=30)
    x.add_argument("--by", metavar="AGENT", help="only this agent's events (a prefix, e.g. main/)")
    x = sp.add_parser("search"); x.add_argument("terms", nargs="+"); x.add_argument("--axis", choices=AXES)
    sp.add_parser("report"); sp.add_parser("reconcile"); sp.add_parser("selftest")
    x = sp.add_parser("recipe", help="how a solution (default: the best) or run is built, and what each change added")
    x.add_argument("id", nargs="?")
    x = sp.add_parser("handoff", help="everything a new session or another agent needs to take over")
    x.add_argument("--review", action="store_true", help="the material for an outside review instead (stall gate)")
    x = sp.add_parser("validity", help="run or compare the validity check per protocol")
    x.add_argument("protocols", nargs="*"); x.set_defaults(rest=[])
    x = sp.add_parser("merge", help="merge another agent's branch into this checkout (worktrees: keeps the shared files linked)")
    x.add_argument("branch")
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
    globals()[f"cmd_{a.cmd.replace('-', '_')}"](a)

if __name__ == "__main__":
    main()
