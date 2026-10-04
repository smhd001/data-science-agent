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
from rlog import ROOT, AXES, VERDICTS, append, derive, iso, now, parse_t, hash_file, hash_tree, new_id, tools_hash

CAP_LINE, CAP_SHORT = 200, 300


# --------------------------------------------------------------------- helpers
def fail(msg):
    print(f"REFUSED: {msg}"); sys.exit(1)

def pkg() -> str:
    found = [p.parent.name for p in (ROOT / "src").glob("*/train.py")]
    if len(found) != 1: fail(f"expected one package with train.py under src/, found {found}")
    return found[0]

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

def protocol_path(pid) -> Path:
    return ROOT / "src" / pkg() / "evaluation" / "protocols" / f"{pid}.yaml"

def protocol(pid) -> dict:
    import yaml
    p = yaml.safe_load(protocol_path(pid).read_text()); p["id"], p["hash"] = pid, hash_file(protocol_path(pid))
    return p

def better(direction, a, b):
    return a < b if direction == "minimize" else a > b

def remaining(st):
    a = st.active_assignment()
    if not a or not a.get("until"): return None
    return (parse_t(a["until"]) - now()).total_seconds() / 60

def next_candidate(st):
    fr = st.frontier()
    order = sorted(AXES, key=lambda a: (fr[a]["last"] or "", fr[a]["tested"]))
    for a in order:
        if fr[a]["open"]:
            q = st.questions[fr[a]["open"][0]]; return f"{q['id']} ({a}) {q['text'][:70]}"
    return None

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
        print(f"{aid}  until {until or '-'} ({a.budget})  submissions allowed {a.submissions}")
        return
    q = st.questions.get(a.question) or fail(f"unknown question {a.question}")
    if a.compare and a.compare not in st.solutions: fail(f"unknown solution {a.compare}")
    # the stagnation gate lives exactly where the next experiment is chosen
    k = project().get("stagnation_k", 6); streak = st.stalled_streak()
    reason = None
    if len(streak) >= k:
        axes = {st.questions[e["q"]]["axis"] for e in streak}
        since = st.last_promotion_t() or ""
        if not any(x.get("source") and x["t"] > since for x in st.questions.values()):
            fail(f"{len(streak)} comparisons without a promotion. Add at least one idea with an external "
                 f"source first (search how others solved similar problems), via `ideas`")
        if q["axis"] in axes:
            reason = stdin_text(CAP_SHORT, "a reason", required=False) or fail(
                f"stalled on {sorted(axes)} for {len(streak)} comparisons. Pick a question on another axis, "
                f"or give a reason on stdin")
    eid = new_id("E")
    append("experiment", eid, q=q["id"], compare=a.compare, stagnation_reason=reason)
    print(f"{eid} tests {q['id']} [{q['axis']}]" + (f", compared against {a.compare}" if a.compare else " (exploratory)"))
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
        print(f"{qid}  {text[:80]}")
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
def validity(st, cfg, overrides, proto, data_hash):
    if any(v["protocol_hash"] == proto["hash"] and v["data_hash"] == data_hash for v in st.validity): return
    print(f"validity check for {proto['id']} on this data (first use)...")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    out = subprocess.run([sys.executable, "-m", f"{pkg()}.evaluation.validity", *overrides], cwd=ROOT, env=env,
                         capture_output=True, text=True)
    if out.returncode: fail("validity check crashed:\n" + out.stderr[-1500:])
    res = json.loads(out.stdout.strip().splitlines()[-1])
    append("validity", None, protocol=proto["id"], protocol_hash=proto["hash"], data_hash=data_hash, **res)
    known = {q["text"] for q in st.questions.values()}
    for f in res["findings"]:
        if f["text"] not in known:
            append("question", new_id("Q"), text=f["text"], axis=f["axis"], source=None, origin="protocol-check")
    top = sorted(res["features"].items(), key=lambda kv: -kv[1]["protocol"])[:4]
    print("  most different, validation vs test (protocol | random holdout):")
    for c, f in top: print(f"    {c:20s} {f['protocol']:.2f} | {f['random']:.2f}" + (f"  target rho {f['target_rho']}" if "target_rho" in f else ""))
    print(f"  {len(res['findings'])} finding(s) became questions")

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
    cfg = compose(overrides)
    proto = protocol(cfg.protocol)
    manifest_path = ROOT / "data" / "manifests" / "dataset.yaml"
    import yaml
    manifest = yaml.safe_load(manifest_path.read_text()) if manifest_path.exists() else {}
    sys.path.insert(0, str(ROOT / "src"))
    checks = __import__(f"{pkg()}.evaluation.checks", fromlist=["x"])
    ok, msg = checks.data_usage(manifest, list(cfg.data.get("files", [])))
    if not ok: fail(f"data usage: {msg}")
    data_hash = hash_file(manifest_path) if manifest_path.exists() else None
    validity(st, cfg, overrides, proto, data_hash)

    rid = new_id("R"); rdir = ROOT / "artifacts" / "runs" / rid; snap = rdir / "snapshot"
    shutil.copytree(ROOT / "src", snap / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "configs", snap / "configs")
    if a.script:
        (rdir / "script.py").write_text(stdin_text(what="the script"))
        cmd = [sys.executable, str(rdir / "script.py")]; shown = f"python script.py  (saved in {rid})"
    else:
        cmd = [sys.executable, "-m", f"{pkg()}.train", *overrides]; shown = f"python -m {pkg()}.train " + " ".join(overrides)
    env = {**os.environ, "RESEARCH_RUN_ID": rid, "RESEARCH_RUN_DIR": str(rdir), "PYTHONPATH": str(snap / "src")}
    t0 = time.time()
    with open(rdir / "log.txt", "w") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        append("run_start", rid, e=e["id"], command=shown, overrides=overrides,
               code={"commit": git("rev-parse", "HEAD").strip()[:12], "tree": hash_tree(ROOT / "src", ROOT / "configs")},
               protocol=proto["id"], protocol_hash=proto["hash"], data_hash=data_hash,
               host=socket.gethostname(), pid=proc.pid)
        rc = proc.wait()
    m = json.loads((rdir / "metrics.json").read_text()) if (rdir / "metrics.json").exists() else {}
    status = "succeeded" if rc == 0 and m.get("alignment", "ok") == "ok" else "failed"
    tail = (rdir / "log.txt").read_text().strip().splitlines()[-4:]
    arts = {f.name: hash_file(f) for f in rdir.iterdir() if f.is_file() and f.name != "log.txt"}
    append("run_end", rid, status=status, score=m.get("score"), metrics=m,
           resources={"seconds": round(time.time() - t0, 1),
                      "max_rss_mb": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024)},
           artifacts=arts, error=None if status == "succeeded" else (m.get("alignment") if rc == 0 else f"exit {rc}"))
    print(f"{rid} {status} in {time.time() - t0:.0f}s" + (f"  score {m['score']:.5f}" if m.get("score") is not None else ""))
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
    if a.changed:
        if not runs: fail("no succeeded run to build a solution from")
        proto = protocol(runs[-1]["protocol"])
        best_run = runs[0]
        for r in runs[1:]:
            if r.get("score") is not None and better(proto["direction"], r["score"], best_run["score"]): best_run = r
        vid = new_id("V")
        append("solution", vid, e=e["id"], parents=[e["compare"] or st.best()] if (e["compare"] or st.best()) else [],
               run=best_run["id"], code=best_run["code"], protocol=best_run["protocol"],
               protocol_hash=best_run["protocol_hash"], data_hash=best_run["data_hash"], score=best_run.get("score"),
               external=a.external, pretrained=a.pretrained)
        print(f"  minted {vid} (score {best_run.get('score')})")
    st = derive(); left = remaining(st)
    if left is not None: print(f"  assignment: {left:.0f} min {'left' if left >= 0 else 'over'} ({st.active_assignment()['kind']})")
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
    if live:                                             # the first promotion is the root baseline
        if not e.get("compare"): fail(f"{e['id']} declared no comparison before its runs; exploratory results cannot promote")
        if len(live) == 1 and len(st.model_drafts()) < 3:
            fail(f"draft at least 3 model families before refining: {len(st.model_drafts())} model questions tested")
        c = st.solutions[e["compare"]]
        if c["protocol_hash"] != v["protocol_hash"]: fail("the comparison used a different protocol; re-evaluate the baseline first")
        direction = protocol(v["protocol"])["direction"]
        if not better(direction, v["score"], c["score"]): fail(f"{v['id']} ({v['score']:.5f}) does not beat {c['id']} ({c['score']:.5f})")
    append("promote", None, v=v["id"], replaced=st.best(), compare=e.get("compare"), axis=None if not live else axis, reason=reason)
    print(f"{v['id']} promoted" + (f", replacing {st.best()}" if st.best() else " (root)"))


# --------------------------------------------------------------------- contest
def cmd_submit(a):
    st = derive(); p = project(); c = p.get("contest", {})
    v = st.solutions.get(a.solution) or fail(f"unknown solution {a.solution}")
    asg = st.active_assignment() or fail("no assignment: submissions need the user's authorisation")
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
    cfg = compose([])
    out = Path(a.file) if a.file else ROOT / "artifacts" / "submissions" / f"{v['id']}_{now():%Y%m%dT%H%M%S}.csv"
    if not a.file:
        sub, sample = sub_mod.build(ROOT / "artifacts" / "runs" / v["run"] / "preds_test.csv", ROOT / cfg.data.sample_submission, out)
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
    asg = st.active_assignment(); left = remaining(st)
    print(f"assignment  {asg['id'] + '  ' + (f'{left:.0f} min left' if left is not None else 'no time limit') + '  (' + asg['kind'] + ')' if asg else 'none'}")
    b = st.best()
    print(f"best        {b + '  local ' + format(st.solutions[b]['score'], '.5f') if b else 'none'}")
    sus = [v for v in st.solutions if st.suspect(v)]
    if sus: print(f"suspect     {', '.join(sus)}")
    fr = st.frontier()
    print("frontier    " + "  ".join(f"{ax} {len(f['open'])}/{f['tested']}" for ax, f in fr.items()) + "   (open/tested)")
    nxt = next_candidate(st)
    if nxt: print(f"next open   {nxt}")
    rt = st.retest_candidates()
    if rt: print(f"retest      {', '.join(rt)}")
    k = p.get("stagnation_k", 6); s = st.stalled_streak()
    print(f"stagnation  {len(s)}/{k} comparisons since the last promotion" + ("  -> gate active on `new E`" if len(s) >= k else ""))
    if st.submissions:
        ag, tot, n = st.agreement("minimize")
        print(f"agreement   " + (f"local and public agreed on {ag} of {tot} changes" if tot else f"{n} calibration point(s); need 2"))
    if c.get("submission_quota"):
        used = len(st.quota_used(c.get("quota_window_hours", 24), c.get("failed_submissions_count", False)))
        print(f"quota       {c['submission_quota'] - used}/{c['submission_quota']} left in {c.get('quota_window_hours', 24)}h window")
    if c.get("deadline") and c.get("started_at"):
        s0, d0 = parse_t(c["started_at"]), parse_t(c["deadline"])
        if now() >= s0 + 0.9 * (d0 - s0) and not st.finals: print("final       90% of contest time elapsed: nominate with `final V-...`")
    live = [r for r in st.runs.values() if r["status"] == "running"]
    if live: print("running     " + ", ".join(f"{r['id']}@{r['host']}" for r in live))
    if selftest_stale(st): print("selftest    tools/ has no passing selftest: `run` refuses until `selftest` passes")
    print(f"resources   {resources_line()}")
    for n in [n for n in st.notes if n["kind"] == "directive"][-3:]: print(f"directive   {n['text'][:110]}")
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

def cmd_report(a):
    st = derive(); b = st.best()
    print("# Report\n")
    print(f"**Best:** {b} (local {st.solutions[b]['score']:.5f})\n" if b else "**Best:** none\n")
    subs = [s for s in st.submissions if s.get("public") is not None]
    if subs:
        print("| submitted | local | public |\n| --- | --- | --- |")
        for s in subs: print(f"| {s['v']} | {st.solutions[s['v']]['score']:.5f} | {s['public']} |")
        ag, tot, _ = st.agreement("minimize"); print(f"\nLocal and public agreed on the direction of {ag} of {tot} changes.\n")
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
    x = sp.add_parser("ideas"); x.add_argument("--origin", default="agent", choices=["agent", "user"])
    x = sp.add_parser("new"); x.add_argument("kind", choices=["A", "E"]); x.add_argument("question", nargs="?")
    x.add_argument("--compare"); x.add_argument("--until"); x.add_argument("--budget", default="target", choices=["target", "cap"])
    x.add_argument("--submissions", type=int, default=0)
    x = sp.add_parser("run"); x.add_argument("experiment"); x.add_argument("--script", action="store_true")
    x.add_argument("rest", nargs=argparse.REMAINDER)
    x = sp.add_parser("close"); x.add_argument("experiment"); x.add_argument("--verdict", required=True, choices=VERDICTS)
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
    sp.add_parser("report"); sp.add_parser("reconcile"); sp.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "new" and a.kind == "E" and not a.question: fail("new E needs a question: new E Q-XXXXXX")
    globals()[f"cmd_{a.cmd}"](a)

if __name__ == "__main__":
    main()
