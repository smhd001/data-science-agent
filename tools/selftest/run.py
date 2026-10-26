"""Self-test: the whole lifecycle on a synthetic contest, in a throwaway copy of this repository."""
import json, os, re, shutil, signal, subprocess, sys, tempfile, textwrap, time
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
RESULTS = []

def check(name, ok, detail=""):
    RESULTS.append(ok); print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"   [{detail[:160]}]" if not ok and detail else ""))

def main():
    for k in ("RESEARCH_AGENT", "RESEARCH_UNATTENDED"): os.environ.pop(k, None)   # the selftest plays its own agents and modes
    tmp = Path(tempfile.mkdtemp(prefix="selftest-")); repo = tmp / "repo"
    shutil.copytree(SRC, repo, ignore=shutil.ignore_patterns("artifacts", "log.jsonl", "__pycache__", ".git", "raw", "notes",
                                                             ".venv", "venv", ".mypy_cache", ".ruff_cache"))  # not the environment
    for d in ("artifacts/runs", "artifacts/submissions", "research/notes", "data/raw"): (repo / d).mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(__file__).parent)); import make_data; make_data.make(repo / "data" / "raw")
    pkgdir = next((repo / "src").glob("*/train.py")).parent
    import pandas as pd                       # a multiclass variant of the synthetic contest: bands of y
    raw = repo / "data" / "raw"; tr, te = pd.read_csv(raw / "train.csv"), pd.read_csv(raw / "test.csv")
    tr["band"] = pd.cut(tr["y"], [-1, 300, 600, 1200, 1e12], labels=["low", "mid", "high", "top"]).astype(str)
    tr.drop(columns="y").to_csv(raw / "train_cls.csv", index=False); te.to_csv(raw / "test_cls.csv", index=False)
    pd.DataFrame({"id": te["id"], "band": "low"}).to_csv(raw / "sample_cls.csv", index=False)
    for name, text in {
        "proto-cls": "task: multiclass\nclasses: [low, mid, high, top]\nmetric: {blocks: [balanced_accuracy]}\n"
                     "direction: maximize\nsplit: {kind: stratified, n_folds: 3, seed: 0}\n",
        "proto-fn": "task: regression\nmetric: {fn: %s.evaluation.custom.top_error}\ndirection: minimize\n"
                    "split: {fn: %s.evaluation.custom.halves}\n" % (pkgdir.name, pkgdir.name),
        "proto-roll": "task: regression\nmetric: {blocks: [mape], clip: [120, 2000]}\ndirection: minimize\n"
                      "split: {kind: rolling, key: created, n_folds: 3, holdout_fraction: 0.3, gap: 10}\ntime_key: created\n",
    }.items():
        (pkgdir / "evaluation" / "protocols" / f"{name}.yaml").write_text("rationale: selftest\n" + text)
    (pkgdir / "evaluation" / "custom.py").write_text(textwrap.dedent("""\
        import numpy as np
        def top_error(y, p):                     # a contest metric: the share of rows off by more than 500
            return float(np.mean(np.abs(np.asarray(p) - np.asarray(y)) > 500))
        def halves(train, target, **_):          # a contest split: train on the first half of the rows
            first = np.arange(len(train)) < len(train) // 2
            return [(first, ~first)]
        import time
        from ..data.features import TabularFeatures
        class SlowFeatures(TabularFeatures):     # features that take a while to fit, for the long-run checks
            def fit(self, df):
                time.sleep(1.5); return super().fit(df)
        """))
    (pkgdir / "evaluation" / "protocols" / "proto-001.yaml").write_text(textwrap.dedent("""\
        rationale: selftest
        task: regression
        metric: {blocks: [mape, wmape], combine: mean, clip: [120, 2000]}
        direction: minimize
        split: {kind: time, key: created, holdout_fraction: 0.2}
        time_key: created
        """))
    (pkgdir / "evaluation" / "protocols" / "proto-002.yaml").write_text(textwrap.dedent("""\
        rationale: selftest diagnostic protocol (narrow clip, so its scores are always lower)
        task: regression
        metric: {blocks: [mape], combine: mean, clip: [1000, 1001]}
        direction: minimize
        split: {kind: time, key: created, holdout_fraction: 0.3}
        time_key: created
        """))
    (repo / "research" / "project.md").write_text(textwrap.dedent("""\
        ---
        contest:
          started_at: "2020-01-01T00:00:00Z"
          deadline: "2099-01-01T00:00:00Z"
          uploads_per_window: 6
          quota_window_hours: 1
          failed_submissions_count: false
          final_selection_count: 1
          public_noise: null
          upload:
            via: manual
            command: null
            competition: null
            url: null
          external_data_allowed: false
          pretrained_allowed: true
        max_concurrent_runs: 2
        min_free_ram_mb: 0
        min_free_gpu_mb: null
        stagnation_k: 2
        promotion_judge: local
        primary_protocol: proto-001
        local_noise: 0
        ---
        Synthetic self-test contest.
        """))
    # the project's own configs point at its contest code; the synthetic contest needs the generic ones
    pkg = pkgdir.name
    FILES = "files: [train.csv, test.csv, sample_submission.csv, train_cls.csv, test_cls.csv, sample_cls.csv]\nprepare: null\n"
    for rel, text in {
        "config.yaml": "defaults:\n  - data: default\n  - model: constant\n  - features: tabular\n  - _self_\n"
                       "protocol: proto-001\nexclude: []\nseed: 0\n",
        "data/default.yaml": "train: data/raw/train.csv\ntest: data/raw/test.csv\nsample_submission: data/raw/sample_submission.csv\n"
                             "id: id\ntarget: y\n" + FILES,
        "data/cls.yaml": "train: data/raw/train_cls.csv\ntest: data/raw/test_cls.csv\nsample_submission: data/raw/sample_cls.csv\n"
                         "id: id\ntarget: band\nsubmission: label\n" + FILES,
        "features/tabular.yaml": f"_target_: {pkg}.data.features.TabularFeatures\n_partial_: true\n",
        "features/slow.yaml": f"_target_: {pkg}.evaluation.custom.SlowFeatures\n_partial_: true\n",
        "model/constant.yaml": f"_target_: {pkg}.models.sk.build\nkind: constant\n",
        "model/linear.yaml": f"_target_: {pkg}.models.sk.build\nkind: linear\n",
        "model/hgb.yaml": f"_target_: {pkg}.models.sk.build\nkind: hgb\nmax_iter: 200\n",
        "model/knn.yaml": f"_target_: {pkg}.models.sk.build\nkind: knn\nn_neighbors: 25\n",
        "model/lgbm.yaml": f"_target_: {pkg}.models.sk.build\nkind: lgbm\nn_estimators: 100\n",
        "model/xgb.yaml": f"_target_: {pkg}.models.sk.build\nkind: xgb\nn_estimators: 100\n",
        "model/catboost.yaml": f"_target_: {pkg}.models.sk.build\nkind: catboost\niterations: 100\n",
    }.items():
        p = repo / "configs" / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text)

    def rs(*args, stdin="", cwd=None, agent=None, extra_env=None, wait=True):
        if wait and args[:1] == ("run",): args = ("run", "--wait", *args[1:])   # runs are detached; most checks want the end
        env = {**os.environ, **({"RESEARCH_AGENT": agent} if agent else {}), **(extra_env or {})}
        p = subprocess.run([sys.executable, "tools/research.py", *args], cwd=cwd or repo, input=stdin, capture_output=True,
                           text=True, env=env)
        return p.returncode, p.stdout + p.stderr
    def git(*args): subprocess.run(["git", *args], cwd=repo, capture_output=True)
    def review():                            # the brief, then the record file it points to for step 2
        rc, out = rs("handoff", "--review"); m = re.search(r"(artifacts/review/record_\S+\.md)", out)
        return rc, out + ("\n" + (repo / m.group(1)).read_text() if m else "")
    def ids(out, prefix): return re.findall(rf"\b{prefix}-[2-9A-Z]{{6}}\b", out)
    def minted(out): return (re.findall(r"minted (V-[2-9A-Z]{6})", out) or [None])[0]   # close also names the compared one
    def field(i, key):                       # one stored field of an entity, from `show --raw`
        for l in rs("show", i, "--raw")[1].splitlines():
            if l.startswith(key + ": "): return json.loads(l[len(key) + 2:])
    pm = repo / "research" / "project.md"
    def setting(key, value):                 # change one research/project.md setting in this copy
        pm.write_text(re.sub(rf"(?m)^(\s*{key}:).*$", rf"\g<1> {value}", pm.read_text()))

    rc, out = rs("manifest"); import yaml
    man = repo / "data" / "manifests" / "dataset.yaml"; m = yaml.safe_load(man.read_text())
    for k in m["files"]: m["files"][k]["role"] = "used"
    man.write_text(yaml.safe_dump(m))
    git("init", "-q"); git("-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "init")
    print(f"selftest in {repo}")

    rc, out = rs("new", "A", "--until", "+60m", "--submissions", "2", stdin="Self-test: find the best model in an hour.")
    check("assignment created", rc == 0, out)
    a1 = ids(out, "A")[0]
    log = repo / "research" / "log.jsonl"
    by = json.loads(log.read_text().strip().splitlines()[-1]).get("by", "")
    check("events record who wrote them (worktree/program)", re.fullmatch(r"main/(claude|codex|user)", by) is not None, by)
    rs("new", "A", "--until", "+30m", "--submissions", "1", stdin="Another agent's task.", agent="other")
    rs("note", "--kind", "directive", stdin="A standing note from another agent.", agent="other")
    rc, st = rs("status")
    check("status shows your own assignment, not the latest anyone created", f"assignment  {a1}" in st, st)
    check("status shows other agents in one line", re.search(r"others +other: A-", st) is not None, st)
    check("directives show their author", "[other] A standing note" in st, st)

    # --- Claude Code's hooks run the CLI: status after a compaction; the Stop hook only warns about time left
    cfg = json.loads((repo / ".claude" / "settings.json").read_text())
    def hook(cmd, agent=None, extra=None):   # exactly as Claude Code runs a hook command
        env = {**os.environ, "CLAUDE_PROJECT_DIR": str(repo), "PATH": f"{Path(sys.executable).parent}:{os.environ.get('PATH', '')}",
               **({"RESEARCH_AGENT": agent} if agent else {}), **(extra or {})}
        p = subprocess.run(["sh", "-c", cmd], input="{}", capture_output=True, text=True, env=env, cwd=tmp)
        return p.returncode, p.stdout
    starts = {m["matcher"]: m["hooks"][0]["command"] for m in cfg["hooks"]["SessionStart"]}
    rc, out = hook(starts.get("compact", "false"))
    check("a SessionStart hook puts status in the agent's context after a compaction, start and resume",
          rc == 0 and f"assignment  {a1}" in out and {"startup", "resume", "compact"} <= set(starts), out)
    stop = cfg["hooks"]["Stop"][0]["hooks"][0]["command"]
    rc, out = hook(stop)
    msg = json.loads(out).get("systemMessage", "") if out.strip().startswith("{") else ""
    check("the Stop hook warns when stopping with time left on a target budget, and never blocks",
          rc == 0 and f"left on {a1} (target budget)" in msg and "decision" not in out, out)
    rc, out = hook(stop, agent="nobody")
    check("the Stop hook stays silent without such an assignment", rc == 0 and out.strip() == "", out)
    rc, out = hook(stop, extra={"RESEARCH_UNATTENDED": "1"})
    check("unattended, the Stop hook sends the agent back to work", rc == 0 and '"decision": "block"' in out and "use the time" in out, out)
    rc, out = hook(stop, extra={"RESEARCH_UNATTENDED": "1"})
    check("... at most once every 5 minutes (then it only warns)", rc == 0 and "systemMessage" in out and "block" not in out, out)
    rc, out = rs("ideas", stdin=textwrap.dedent("""\
        model | Constant median baseline
        model | Linear model draft
        model | Gradient-boosted trees draft
        model | k-nearest-neighbours draft
        tuning | Smaller boosting budget
        tuning | Even smaller boosting budget
        """))
    q = ids(out, "Q"); check("six ideas logged in one call", rc == 0 and len(q) == 6, out)
    qc, ql, qh, qk, qt1, qt2 = q
    n0 = log.read_text().count('"type":"question"')
    rc, out = rs("ideas", stdin="data | A good first line\nmodel: a line in the wrong format\n")
    check("an ideas batch with a bad line saves nothing and names the line", rc != 0 and "nothing saved" in out
          and "model: a line" in out and n0 >= 6 and log.read_text().count('"type":"question"') == n0, out)

    # --- runs need a passing selftest of the current tools/ (this copy records one, as `selftest` does on a pass)
    rc, out = rs("new", "E", qc, "--quiet"); e0 = out.strip()
    check("--quiet prints only the new ID", re.fullmatch(r"E-[2-9A-Z]{6}", e0) is not None, out)
    rc, out = rs("new", "E", "Q-NONEXX", "--quiet"); check("--quiet still shows refusals", rc != 0 and "REFUSED" in out, out)
    rc, out = rs("new", "E", "Q-NONEXX")
    check("an unknown ID's refusal says where IDs come from and lists the agent's open ones",
          rc != 0 and "IDs come from the command that makes them" in out and qk in out, out)
    rc, out = rs("run", e0, "--", "model=constant")
    check("`run` refuses before a passing selftest is recorded", rc != 0 and "selftest" in out, out)
    subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, 'tools'); import rlog; "
                    "rlog.append('selftest', None, tools=rlog.tools_hash())"], cwd=repo, check=True)

    # --- baseline: first run triggers the validity check
    rc, out = rs("run", e0, "--", "model=constant")
    check("baseline run succeeds", rc == 0, out)
    check("validity check ran on first use", "validity check" in out, out)
    check("... and showed its progress while it ran", re.search(r"validity: \d+/\d+ columns", out) is not None
          and "adversarial check" in out, out)
    rc, st = rs("status", "--full")
    check("finds the vocabulary reset (sev -> data question)", "`sev`" in st and "[data]" in st, st)
    check("finds the trend (created -> target/loss question)", "`created`" in st and "[target/loss]" in st, st)
    check("does not flag the split key as a broken feature", "Drop or re-encode `created`" not in st, st)
    check("finds the coverage ramp (qty -> data question)", "`qty`" in st and "coverage" in st, st)
    check("finds the test set thinning at its end (-> target/loss question)", "cutoff?" in st, st)
    check("status shows open validity findings", re.search(r"(?m)^validity +\d+ open finding", st) is not None, st)
    qtrend = next((l.split()[0] for l in st.splitlines() if "`created`" in l and "target/loss" in l), None)
    if qtrend is None:      # keep going so later checks still report; the trend check above already failed
        qtrend = ids(rs("ideas", stdin="target/loss | Model the trend in created\n")[1], "Q")[0]

    # --- a dirty working tree blocks runs
    f = pkgdir / "models" / "sk.py"; f.write_text(f.read_text() + "\n# dirty\n")
    rc, out = rs("run", e0, "--", "model=constant")
    check("dirty src/ blocks `run`", rc != 0 and "uncommitted" in out, out)
    git("checkout", "--", str(f))

    # --- the check runs once per protocol and data: a manifest note doesn't re-run it; `validity` compares protocols
    mf = repo / "data" / "manifests" / "dataset.yaml"; m = yaml.safe_load(mf.read_text())
    m["files"]["train.csv"]["reason"] = "the synthetic training rows"; mf.write_text(yaml.safe_dump(m))
    rc, out = rs("run", e0, "--", "model=constant")
    check("editing the manifest's notes does not re-run the validity check", rc == 0 and "validity check for" not in out, out)
    rc, out = rs("validity", "proto-001", "proto-002")
    check("`validity` runs and compares protocols on demand", rc == 0 and "holdout-vs-test AUC" in out
          and re.search(r"(?m)^proto-002 ", out) is not None, out)

    # --- changed framework code blocks runs until the selftest passes again
    tf = repo / "tools" / "rlog.py"; original = tf.read_text(); tf.write_text(original + "\n# changed\n")
    rc, out = rs("run", e0, "--", "model=constant")
    check("changed tools/ blocks `run` until the selftest passes", rc != 0 and "selftest" in out, out)
    rc, st = rs("status"); check("status says the selftest is needed", "selftest" in st, st)
    tf.write_text(original)
    rc, st = rs("status"); check("restored tools/ matches the passing selftest again", "selftest" not in st, st)

    rc, out = rs("close", e0, "--verdict", "supported", "--mint", stdin="Baseline established.")
    v0 = minted(out); check("closing mints a solution", bool(v0), out)
    rc, out = rs("promote", v0, stdin="Root baseline.")
    check("root baseline promotes", rc == 0, out)

    # --- drafts: the draft rule must hold before the first real promotion
    def experiment(qid, overrides, verdict, compare=v0, changed=True):
        rc, out = rs("new", "E", qid, *(["--compare", compare] if compare else []), stdin="")
        eid = ids(out, "E")[0]; rc2, out2 = rs("run", eid, "--", *overrides)
        rc3, out3 = rs("close", eid, "--verdict", verdict, *(["--mint"] if changed else []), stdin=f"{verdict} in selftest")
        return eid, minted(out3), out + out2 + out3
    _, vl, out = experiment(ql, ["model=linear"], "supported")
    rc, out = rs("promote", vl, stdin="Linear beats constant.")
    check("promotion refused before 3 model drafts", rc != 0 and "draft" in out, out)
    experiment(ql, ["model=linear", "+model.alpha=10"], "mixed")
    rc, out = rs("promote", vl, stdin="Linear beats constant.")
    check("draft rule counts model configs run: a variant and the root baseline don't count",
          rc != 0 and "['linear']" in out and "constant" not in out, out)
    _, vh, out = experiment(qh, ["model=hgb"], "supported")
    _, vk, out = experiment(qk, ["model=knn"], "unsupported")
    rc, out = rs("promote", vh, stdin="Boosted trees beat the baseline.")
    check("promotion allowed after 3 model drafts", rc == 0, out)

    # --- exploratory results cannot promote
    eid, vx, out = experiment(qh, ["model=hgb", "model.max_iter=300"], "mixed", compare=None)
    rc, out = rs("promote", vx, stdin="Try it.")
    check("exploratory (no declared comparison) cannot promote", rc != 0 and "comparison" in out, out)

    # --- the stall gate: while stalled, refinements of the best wait; a new move lifts it, review ideas don't
    experiment(qt1, ["model=hgb", "model.max_iter=20"], "unsupported", compare=vh, changed=False)
    experiment(qt2, ["model=hgb", "model.max_iter=10"], "unsupported", compare=vh, changed=False)
    rc, out = rs("new", "E", qtrend, "--compare", vh); etr = (ids(out, "E") or ["E-NONEXX"])[0]
    check("stalled: `new E` opens, with a note on the rule", rc == 0 and "only runs marked `--new`" in out, out)
    rc, out = rs("run", etr, "--", "model=hgb", "+model.loss=absolute_error")
    check("stalled: `run` refuses a run not marked --new",
          rc != 0 and "only runs marked `--new`" in out, out)
    qo = ids(rs("ideas", stdin="validation | Another agent's idea\n", agent="other/codex")[1], "Q")[0]   # an axis the checks below don't read
    rc, out = rs("new", "E", qo, "--compare", vh, agent="other/codex"); eo = (ids(out, "E") or ["E-NONEXX"])[0]
    rc, out = rs("run", eo, "--", "model=hgb", "model.max_iter=15", agent="other/codex")
    check("... but each agent counts its own comparisons: another agent isn't stalled", rc == 0, out)
    rs("close", eo, "--verdict", "skip", stdin="Self-test: another agent's experiment.", agent="other/codex")
    rc, out = review()
    check("handoff --review renders the review material: a blind brief, the record in a file for step 2",
          rc == 0 and "STEP 1, blind" in out.split("# The search record")[0] and vh in out and "## Recent verdicts" in out, out)
    rs("ideas", "--origin", "review", stdin="model | Try a random forest | https://example.org/rf\n"
       "ensemble | Average boosted trees and kNN | own analysis\ntarget/loss | An absolute-error loss | own analysis\n"
       "data | Add a recency weight | own analysis\n")
    rc, out = rs("run", etr, "--", "model=hgb", "+model.loss=absolute_error")
    check("stalled: review ideas alone don't lift it", rc != 0 and "only runs marked `--new`" in out, out)
    qnew = ids(rs("ideas", stdin="model | A linear model as a new direction\n")[1], "Q")[0]
    enew = (ids(rs("new", "E", qnew, "--compare", vh)[1], "E") or ["E-NONEXX"])[0]
    rc, out = rs("run", enew, "--", "model=linear", "+model.alpha=3")
    check("stalled: an unmarked run is refused even when it is in fact new (the label is the agent's)",
          rc != 0 and "only runs marked `--new`" in out, out)
    rc, out = rs("run", enew, "--new", "--", "model=linear", "+model.alpha=3")
    rn = (ids(out, "R") or ["R-NONEXX"])[0]
    check("stalled: a run marked --new runs, recorded as a new move", rc == 0 and field(rn, "move") == "new", out)
    rs("close", enew, "--verdict", "unsupported", stdin="Self-test: the new direction loses.")
    rc, st = rs("status"); check("closing an experiment with a new move lifts the stall, whatever its verdict",
                                 "stagnation  0/2" in st and "stalled" not in st, st)
    rs("ideas", stdin="data | Older data idea\n"); rs("ideas", stdin="data | Newer data idea\n")
    rc, st = rs("status"); nxt = next((l for l in st.splitlines() if l.startswith("next open")), "")
    check("next open prefers the newest question", "Newer data idea" in nxt, st)

    # --- a win on another axis revives the approach-level loser (kNN), not tuning
    rs("run", etr, "--", "model=hgb", "+model.loss=absolute_error")
    rc, out = rs("close", etr, "--verdict", "supported", "--mint", stdin="Absolute error handles the shifted scale better.")
    vt = minted(out)
    setting("local_noise", 10)
    rc, out = rs("promote", vt, stdin="Target/loss change beats the best.")
    check("a local gain within local_noise does not promote", rc != 0 and "local tie" in out, out)
    setting("local_noise", 0); setting("primary_protocol", "proto-002")
    rc, out = rs("promote", vt, stdin="Target/loss change beats the best.")
    check("local evidence counts only under the primary protocol", rc != 0 and "primary protocol" in out, out)
    setting("primary_protocol", "proto-001")
    rc, out = rs("promote", vt, stdin="Target/loss change beats the best.")
    promoted = rc == 0; check("target/loss win promotes", promoted, out)
    rc, out = review()
    retest = out.split("## Rejected ideas whose conditions changed since")[-1].split("\n## ")[0]
    check("the review lists the kNN loser for a retest", promoted and qk in retest, out)
    check("the review's retest list excludes tuning", qt1 not in retest and qt2 not in retest, out)
    rc, st = rs("status"); check("status no longer carries a retest line", not any(l.startswith("retest") for l in st.splitlines()), st)

    # --- submission and quota
    best = vt if promoted else vh
    shutil.rmtree(repo / "artifacts" / "submissions")
    rc, out = rs("submit", best, "--check"); check("submit --check passes, creating its folder", rc == 0, out)
    rc, out = rs("submit", best); rs("score", best, "--public", "62.5")
    check("submit, with no final pick named, says to name one now", rc == 0 and "no final pick named yet" in out, out)
    rs("submit", vh); rc, out = rs("score", vh, "--public", "64.0")
    rc, st = rs("status"); check("agreement is derived from declared comparisons", "local better: public agreed 1 of 1" in st, st)
    rc, out = rs("submit", best); check("quota / submission budget enforced", rc != 0, out)
    before = log.read_text(); rc, out = rs("best"); bf = re.search(r"wrote (\S+):", out)
    check("best writes the best local run as a checked submission file, recording nothing",
          rc == 0 and re.search(r"best run under proto-\d+: R-", out) is not None and bf is not None
          and (repo / bf.group(1)).exists() and log.read_text() == before, out)

    # --- post-processing runs (--base): the CLI scores them; an untouched OOF makes them public-only
    def new_ids(out): return [l.split()[0] for l in out.splitlines() if re.match(r"[QE]-[2-9A-Z]{6}\b", l)]
    def score_in(out): m = re.search(r"score[ =](\d+\.\d+)", out); return float(m.group(1)) if m else None
    rs("new", "A", "--until", "+60m", "--submissions", "2", stdin="Self-test: try post-processing ideas.")
    base_run = field(best, "run")
    qp1, qp2 = new_ids(rs("ideas", stdin="target/loss | Scale test predictions down by 10%\n"
                                         "target/loss | Replace validation predictions with a constant\n")[1])
    ep1, ep2 = new_ids(rs("new", "E", qp1, "--compare", best)[1])[0], new_ids(rs("new", "E", qp2, "--compare", best)[1])[0]
    rc, out = rs("run", ep1, "--base", "R-NONEXX", "--script", stdin="pass\n")
    check("--base refuses an unknown run", rc != 0 and "unknown run" in out, out)
    scale_test = textwrap.dedent("""\
        import os, pandas as pd
        b, o = os.environ["RESEARCH_BASE_DIR"], os.environ["RESEARCH_RUN_DIR"]
        p = pd.read_csv(f"{b}/preds_test.csv"); p[p.columns[1]] *= 0.9; p.to_csv(f"{o}/preds_test.csv", index=False)
        """)
    rc, out = rs("run", ep1, "--base", base_run, "--script", stdin=scale_test)
    check("--base run with untouched OOF is public-only, at the base's score",
          rc == 0 and "public-only" in out and score_in(out) == round(field(best, "score"), 5), out)
    rc, out = rs("run", ep2, "--base", base_run, "--script", stdin=scale_test.replace("*= 0.9", "*= 0.8") + textwrap.dedent("""\
        f = pd.read_csv(f"{b}/oof.csv"); f["pred"] = 1.0; f.to_csv(f"{o}/oof.csv", index=False)
        """))
    check("--base run that changes OOF gets a new score from the CLI",
          rc == 0 and "public-only" not in out and score_in(out) not in (None, round(field(best, "score"), 5)), out)

    # --- promotion_judge decides which evidence promotes: local | public_when_scored | both
    out = rs("close", ep1, "--verdict", "supported", "--mint", stdin="Public-only scale.")[1]; vp = minted(out)
    check("close suggests `postprocess` for an experiment that only post-processed", "axis=postprocess" in out, out)
    vq = minted(rs("close", ep2, "--verdict", "unsupported", "--mint", stdin="Local got worse.")[1])
    rs("submit", vp); rs("score", vp, "--public", "61.0")            # best scored 62.5; lower is better
    rs("submit", vq); rs("score", vq, "--public", "61.5")
    rc, st = rs("status")
    check("agreement counts disagreements and public-only changes apart",
          "local worse: public agreed 0 of 1" in st and "public-only 1" in st, st)
    rc, out = rs("promote", vp, stdin="Better on public.")
    check("judge=local: a public-only win does not promote", rc != 0 and "local tie" in out, out)
    setting("promotion_judge", "public_when_scored")
    rc, out = rs("promote", vp, stdin="Better on public.")
    check("judge=public_when_scored: refused until public_noise is recorded", rc != 0 and "public_noise" in out, out)
    setting("public_noise", 2.0)
    rc, out = rs("promote", vp, stdin="Better on public.")
    check("a public gain within public_noise does not promote", rc != 0 and "public tie" in out, out)
    setting("public_noise", 0.5); setting("promotion_judge", "both")
    rc, out = rs("promote", vq, stdin="Better on public, worse locally.")
    check("judge=both: a public win with a local loss does not promote", rc != 0 and "local lose" in out, out)
    rc, out = rs("promote", vp, stdin="Better on public, unchanged locally.")
    check("judge=both: a public win with a local tie promotes", rc == 0 and "public evidence" in out, out)
    rc, st = rs("status"); check("status shows the best with its public score and evidence",
                                 vp in st and "public 61.0" in st and "public evidence" in st, st)

    # --- a solution's local score comes from one protocol: the primary one when an experiment ran several
    qm = new_ids(rs("ideas", stdin="model | Boosted trees under two protocols\n")[1])[0]
    em = new_ids(rs("new", "E", qm)[1])[0]
    r002 = (ids(rs("run", em, "--", "model=hgb", "protocol=proto-002")[1], "R") or ["R-NONEXX"])[0]; rs("run", em, "--", "model=hgb")
    vm = minted(rs("close", em, "--verdict", "mixed", "--mint", stdin="Ran under both protocols.")[1])
    check("close mints from the primary protocol's run, not the lowest score across protocols", field(vm, "protocol") == "proto-001")

    # --- the recipe: how the best is built and what each accepted change added, derived from the log
    rc, out = rs("recipe")
    check("recipe shows how the best is built: its post-process script over the base run, with the base's settings",
          rc == 0 and out.startswith(vp) and base_run in out and "script (" in out and "model (sk.build): kind=hgb" in out, out)
    chg = out.split("changes, each against the one above")[-1].strip().splitlines()
    check("recipe lists the accepted changes from the baseline, with local and public differences",
          [l.split()[0] for l in chg] == [v0, vh, vt, vp] and "public 61.0 (-1.5)" in chg[-1], out)
    hrun = field(vh, "run")
    qv, qb = new_ids(rs("ideas", stdin="model | Seed noise of the boosted trees\nensemble | Average the boosted trees and the best\n")[1])
    ev = new_ids(rs("new", "E", qv)[1])[0]
    rc, st = rs("status")
    check("status says the local seed gap isn't measured yet", "local seed gap not measured yet" in st, st)
    rc, out = rs("run", ev, "--like", hrun, "--", "seed=1"); rv = (ids(out, "R") or ["R-NONEXX"])[0]
    sv = field(rv, "overrides") or []
    check("run --like repeats a run's overrides with yours on top and records the variant",
          rc == 0 and "model=hgb" in sv and "seed=1" in sv and field(rv, "like") == hrun, out + str(sv))
    rc, out = rs("run", ev, "--like", hrun, "--sweep", "+model.max_iter=50", "--", "model.l2_regularization=0.1")
    ov = field((ids(out, "R") or ["R-NONEXX"])[0], "overrides") or []
    check("overrides get the Hydra prefix they need (++), and a sweep may give one value",
          rc == 0 and "++model.max_iter=50" in ov and "++model.l2_regularization=0.1" in ov, out + str(ov))
    rc, out = rs("run", ev, "--like", hrun, "--", "model=knn"); sk = field((ids(out, "R") or ["R-NONEXX"])[0], "overrides") or []
    check("an override in --like replaces the original's value for the same key", "model=knn" in sk and "model=hgb" not in sk, str(sk))
    rc, out = rs("recipe", hrun)
    check("recipe of a run lists its variants with their scores", f"variants of {hrun}" in out and re.search(rf"{rv}  seed=1 +score", out) is not None, out)
    eb = new_ids(rs("new", "E", qb)[1])[0]
    blend = textwrap.dedent("""\
        # average the input runs' predictions
        import os, pandas as pd
        ds, o = os.environ["RESEARCH_BASE_DIRS"].split(os.pathsep), os.environ["RESEARCH_RUN_DIR"]
        for f in ("oof.csv", "preds_test.csv"):
            fs = [pd.read_csv(f"{d}/{f}") for d in ds]; avg = fs[0].copy(); avg["pred"] = sum(x["pred"] for x in fs) / len(fs)
            avg.to_csv(f"{o}/{f}", index=False)
        """)
    rc, out = rs("run", eb, "--base", f"{hrun},{base_run}", "--script", stdin=blend); rb = (ids(out, "R") or ["R-NONEXX"])[0]
    rcp = rs("recipe", rb)[1]
    check("a post-process run can take several inputs; the lineage records them all", rc == 0 and score_in(out) is not None
          and field(rb, "bases") == [hrun, base_run] and hrun in rcp and base_run in rcp
          and "average the input runs' predictions" in rcp, out + rcp)
    rc, out = rs("run", eb, "--base", f"{hrun},{r002}", "--script", stdin=blend)
    check("inputs from different protocols (different folds) are refused", rc != 0 and "different protocols" in out, out)
    wblend = textwrap.dedent("""\
        # weighted blend of two input runs: w on the first
        import os, sys, pandas as pd
        w = float(dict(x.split("=", 1) for x in sys.argv[1:])["w"])
        ds, o = os.environ["RESEARCH_BASE_DIRS"].split(os.pathsep), os.environ["RESEARCH_RUN_DIR"]
        for f in ("oof.csv", "preds_test.csv"):
            a, b = (pd.read_csv(f"{d}/{f}") for d in ds); a["pred"] = w * a["pred"] + (1 - w) * b["pred"]
            a.to_csv(f"{o}/{f}", index=False)
        """)
    rc, out = rs("run", eb, "--base", f"{hrun},{base_run}", "--script", "--sweep", "w=0.1,0.9", stdin=wblend)
    rw = list(dict.fromkeys(ids(out, "R"))); sw = [field(r, "score") for r in rw]
    check("a --base script takes key=value settings and --sweep: one run per value, each with its own score",
          rc == 0 and len(rw) == 2 and None not in sw and sw[0] != sw[1] and field(rw[0], "overrides") == ["w=0.1"], out)
    rc, out = rs("run", eb, "--base", f"{hrun},{base_run}", "--script", "--", "w=0.5", "-q", stdin=wblend)
    check("an option after -- is refused, not passed to the script as a setting",
          rc != 0 and "only key=value settings" in out and "-q" in out, out)
    rc, out = rs("run", eb, "--base", base_run, "--script", "--", "protocol=proto-002", stdin=blend)
    check("... but not protocol or data: the refusal says they come from the inputs",
          rc != 0 and "takes its inputs' protocol and data" in out, out)
    rc, out = rs("handoff")
    check("handoff gives a new agent the best recipe, the assignments and the work in flight",
          rc == 0 and "## Assignments" in out and f"open {ev}" in out and "built by" in out and "## Directives" in out, out)
    check("report includes the best recipe", "## Best recipe" in rs("report")[1])

    # --- deterministic work: close computes the comparison, sweeps are one experiment, reads answer the log's questions
    setting("stagnation_k", 50)              # the stall checks are done; the comparisons below must not stall later ones
    qsw, qcx = new_ids(rs("ideas", stdin="tuning | Boosting budget sweep\ntuning | A tiny boosting budget\n")[1])
    esw = new_ids(rs("new", "E", qsw, "--compare", vh)[1])[0]
    rc, out = rs("run", esw, "--like", hrun, "--sweep", "model.max_iter=5,50,400"); swr = sorted(set(ids(out, "R")))
    check("--sweep queues one run per value in one experiment", rc == 0 and len(swr) == 3, out)
    rc, out = rs("close", esw, "--verdict", "mixed", "--mint", stdin="The budget matters little past 50.")
    check("close compares every run of a sweep with the comparison and mints from the best",
          f"vs {vh} under proto-001" in out and all(r in out for r in swr) and "model.max_iter=5" in out and "minted" in out, out)
    ecx = new_ids(rs("new", "E", qcx, "--compare", vh)[1])[0]
    rs("run", ecx, "--like", hrun, "--", "model.max_iter=3")
    rc, out = rs("close", ecx, "--verdict", "supported", stdin="Claimed better anyway.")
    check("close warns when the verdict contradicts the numbers, and keeps the verdict",
          rc == 0 and "warning: the numbers suggest unsupported" in out and "folds 0 better, 1 worse" in out, out)
    check("a supported close without --mint says how to make a solution of it", f"close {ecx} --mint" in out, out)
    rc, out = rs("show", qcx)
    rs("wait", rv); rc, st = rs("status")
    check("status shows the seed gap measured by repeating a recipe with another seed",
          re.search(rf"measured local seed gap \d\.\d{{5}} \({rv} vs {hrun}", st) is not None, st)
    p = subprocess.run([sys.executable, "-c", "import research as r; print(r.seed_gap_line([(0.0065, 'R-A', 'R-B'), "
                        "(0.0006, 'R-C', 'R-D'), (0.0005, 'R-E', 'R-F')], 0.001)); print(r.seed_gap_line([(0.002, 'R-A', 'R-B'), "
                        "(0.0015, 'R-C', 'R-D'), (0.0005, 'R-E', 'R-F')], 0.001))"], cwd=repo / "tools", capture_output=True, text=True)
    one, most = (p.stdout.splitlines() + ["", ""])[:2]
    p2 = subprocess.run([sys.executable, "-c", "import research as r, types; d = lambda **k: k; runs = {"
                         "'R-A': d(id='R-A', status='succeeded', peak_mb=900, model='lgbm', host='h', ended='1'), "
                         "'R-B': d(id='R-B', status='succeeded', peak_mb=50, base='R-A', script_hash='s1', host='h', ended='2'), "
                         "'R-N': d(id='R-N', status='queued', script_hash='s2', host='h'), "
                         "'R-P': d(id='R-P', status='queued', base='R-A', script_hash='s3', host='h'), "
                         "'R-Q': d(id='R-Q', status='queued', script_hash='s4', host='other')}; st = types.SimpleNamespace(runs=runs); "
                         "print(*(r.mem_estimate(st, runs[i])[0] for i in ('R-N', 'R-P', 'R-Q')))"],
                        cwd=repo / "tools", capture_output=True, text=True)
    check("a new script's memory is estimated from its lane's recent runs (training or post-processing); none without any",
          p2.stdout.split() == ["900", "50", "None"], p2.stdout + p2.stderr[-300:])
    check("the seed-gap advice follows the median: one noisier recipe doesn't say to raise local_noise",
          "noisier than the rest" in one and "raise it" not in one and "median is above local_noise, raise it" in most, p.stdout + p.stderr[-300:])
    check("show Q lists its experiments, their runs' change and the verdict's comparison",
          ecx in out and f"vs {vh}" in out and re.search(r"R-[2-9A-Z]{6}  0\.\d+ \(\+0\.\d+\)", out) is not None and "[+0." in out, out)
    rc, out = rs("show", "proto-001")
    check("show proto-… prints the protocol, its runs and its validity check",
          rc == 0 and "evaluation/protocols/proto-001.yaml" in out and "scored runs; best R-" in out and "validity:" in out, out)
    rc, out = rs("show", vp)
    check("show V lists its submissions with status and public score", "submitted" in out and "scored 61.0" in out, out)
    rc, out = rs("show", hrun)
    check("show R lists its folds, variants and the solutions built on it", "folds:" in out and "variants:" in out and f"solutions: {vh}" in out, out)
    rc, out = rs("show", hrun, "--raw"); check("show --raw prints the stored fields", rc == 0 and "protocol_hash:" in out, out)
    rc, out = rs("submissions")
    check("submissions lists each upload with its local and public scores", re.search(rf"{vp} +0\.\d+ +61\.0 +scored", out) is not None, out)
    setting("uploads_per_window", 2)
    rc, st = rs("status"); check("status gives the next free upload slot when the quota is used up", "next free slot" in st, st)
    setting("uploads_per_window", 6)
    rc, out = rs("timeline", "--last", "4")
    check("timeline shows recent events, one per line", rc == 0 and len(out.strip().splitlines()) == 4 and f"closed {ecx}" in out, out)
    rc, out = rs("search", "absolute_error")
    check("search finds runs by their overrides, not only questions",
          re.search(r"R-[2-9A-Z]{6} run 0\.\d+: python -m \S+ model=hgb \+model\.loss=absolute_error", out) is not None, out)
    check("search finds notes", "note [directive]" in rs("search", "standing", "note")[1])

    # --- the run contract: any run writes oof.csv and preds_test.csv; the CLI scores them with the protocol's metric
    qsc, qcl, qfn, qro, qgb = new_ids(rs("ideas", stdin="model | A scripted model under the run contract\n"
        "model | Bands as a multiclass task\nvalidation | A contest metric and split given by name\n"
        "validation | Rolling time folds\nmodel | Gradient-boosting libraries\n")[1])
    esc = rs("new", "E", qsc, "--quiet")[1].strip()
    p = subprocess.run([sys.executable, "tools/research.py", "new", "E", "Q-NONEXX", "-q"], cwd=repo, capture_output=True, text=True)
    check("with -q a refusal goes to stderr, so E=$(... -q) captures no refusal as an ID",
          p.returncode != 0 and p.stdout == "" and "REFUSED" in p.stderr, p.stdout + p.stderr)
    rc, out = rs("run", esc, "--script", stdin=textwrap.dedent("""\
        import os, json, pandas as pd
        o = os.environ["RESEARCH_RUN_DIR"]; tr, te = pd.read_csv("data/raw/train.csv"), pd.read_csv("data/raw/test.csv")
        tr = tr.sort_values("created"); va = tr.tail(len(tr) // 5); med = tr.head(len(tr) - len(va))["y"].median()
        pd.DataFrame({"id": va["id"], "fold": 0, "y": va["y"], "pred": med}).to_csv(f"{o}/oof.csv", index=False)
        pd.DataFrame({"id": te["id"], "pred": med}).to_csv(f"{o}/preds_test.csv", index=False)
        json.dump({"score": 0.0}, open(f"{o}/metrics.json", "w"))      # a self-reported score is ignored
        """))
    check("a script run is scored by the CLI, not by itself", rc == 0 and score_in(out) not in (None, 0.0), out)
    rc, out = rs("run", esc, "--script", "--sweep", "q=0.2,0.8", stdin=textwrap.dedent("""\
        # predict a quantile q of the training target
        import os, sys, pandas as pd
        q = float(dict(x.split("=", 1) for x in sys.argv[1:])["q"])
        o = os.environ["RESEARCH_RUN_DIR"]; tr, te = pd.read_csv("data/raw/train.csv"), pd.read_csv("data/raw/test.csv")
        tr = tr.sort_values("created"); va = tr.tail(len(tr) // 5); v = tr.head(len(tr) - len(va))["y"].quantile(q)
        pd.DataFrame({"id": va["id"], "fold": 0, "y": va["y"], "pred": v}).to_csv(f"{o}/oof.csv", index=False)
        pd.DataFrame({"id": te["id"], "pred": v}).to_csv(f"{o}/preds_test.csv", index=False)
        """))
    rq = list(dict.fromkeys(ids(out, "R"))); sq = [field(r, "score") for r in rq]
    check("a training script takes key=value settings and --sweep too (not only a --base one)",
          rc == 0 and len(rq) == 2 and None not in sq and sq[0] != sq[1] and field(rq[0], "overrides") == ["q=0.2"], out)
    rc, out = rs("run", esc, "--script", stdin="import os; print('threads', os.environ.get('OMP_NUM_THREADS'), "
                 "os.environ.get('RESEARCH_THREADS'))\n")
    tl = repo / "artifacts" / "runs" / (ids(out, "R") or ["R-NONEXX"])[0] / "log.txt"; out = tl.read_text() if tl.exists() else out
    cap = int(re.search(r"(?m)^max_concurrent_runs:\s*(\d+)", (repo / "research" / "project.md").read_text()).group(1))
    share = max(1, (os.cpu_count() or 1) // cap)
    check("each run gets cores / max_concurrent_runs threads (OMP_NUM_THREADS and RESEARCH_THREADS)",
          f"threads {share} {share}" in out, out)
    rc, out = rs("run", esc, "--script", stdin="print('trained, wrote nothing')\n")
    check("a run that writes no oof.csv fails", rc != 0 and "no oof.csv" in out, out)

    # --- multiclass: class labels in, probabilities per class, balanced accuracy, a label submission out
    ecl = rs("new", "E", qcl, "--quiet")[1].strip()
    rc, out = rs("run", ecl, "--", "data=cls", "protocol=proto-cls", "model=hgb")
    check("a multiclass run is scored with balanced accuracy", rc == 0 and 0.25 < (score_in(out) or 0) <= 1, out)
    rc, out = rs("run", ecl, "--", "data=cls", "protocol=proto-cls", "model=lgbm")
    check("lgbm handles a multiclass task", rc == 0, out)
    vcl = minted(rs("close", ecl, "--verdict", "supported", "--mint", stdin="Bands work.")[1])
    rs("new", "A", "--until", "+30m", "--submissions", "1", stdin="Self-test: check a label submission.")
    rc, out = rs("submit", vcl, "--check"); f = re.search(r"(artifacts/submissions/\S+\.csv)", out)
    labels = set(pd.read_csv(repo / f.group(1))["band"]) if f else set()
    check("a multiclass solution submits as class labels", rc == 0 and bool(labels) and labels <= {"low", "mid", "high", "top"}, out)

    # --- a protocol can name contest code for its metric and split; rolling folds train on the past only
    rc, out = rs("run", rs("new", "E", qfn, "--quiet")[1].strip(), "--", "protocol=proto-fn", "model=hgb")
    check("a protocol can name a contest metric and split", rc == 0 and score_in(out) is not None and 0 <= score_in(out) <= 1, out)
    rc, out = rs("run", rs("new", "E", qro, "--quiet")[1].strip(), "--", "protocol=proto-roll", "model=hgb")
    rid = re.search(r"(R-[2-9A-Z]{6}) succeeded", out)
    folds = json.loads((repo / "artifacts" / "runs" / rid.group(1) / "metrics.json").read_text())["per_fold"] if rid else {}
    check("rolling time folds: three folds, each trained on earlier rows", rc == 0 and len(folds) == 3, out)
    drift = json.loads((repo / "artifacts" / "runs" / rid.group(1) / "metrics.json").read_text()).get("drift", {}) if rid else {}
    check("runs record how test predictions sit against validation predictions", "ks" in drift and "median_ratio" in drift, str(drift))
    egb = rs("new", "E", qgb, "--quiet")[1].strip()
    for m in ("lgbm", "xgb", "catboost"):
        rc, out = rs("run", egb, "--", f"model={m}"); check(f"model={m} runs", rc == 0, out)

    # --- uploads: a command adapter, the kaggle preset, a queue for an uploader agent; duplicates, withdraw, late results
    setting("uploads_per_window", 20); Q = repo / "artifacts" / "submit_queue"
    rs("new", "A", "--until", "+60m", "--submissions", "8", stdin="Self-test: upload through the adapters.")
    (repo / "fake_upload.py").write_text("import datetime, json, sys\nprint('uploading', sys.argv[1])\n"
        "print(json.dumps({'status': 'scored', 'public': 63.3, 'uploaded_at': "
        "datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}))\n")
    setting("via", "command"); setting("command", f'"{sys.executable} fake_upload.py {{file}}"')
    rc, out = rs("submit", v0)
    check("command adapter: submit uploads and records the score", rc == 0 and f"{v0} public 63.3" in out, out)
    rc, out = rs("submit", vh)
    check("predictions identical to an earlier submission are refused", rc != 0 and "same predictions" in out, out)
    rc, out = rs("submit", vh, "--check")
    check("... but --check passes them, with a note", rc == 0 and "passes all submission checks" in out
          and "same predictions" in out and "needs --again" in out, out)
    rc, out = rs("submit", vh, "--again")
    check("--again allows a deliberate duplicate", rc == 0 and f"{vh} public 63.3" in out, out)
    fb = repo / "fakebin"; fb.mkdir(); (fb / "kaggle").write_text(textwrap.dedent("""\
        #!/usr/bin/env python3
        import os, sys
        state = os.path.join(os.path.dirname(os.path.abspath(__file__)), "message.txt")
        if sys.argv[1:3] == ["competitions", "submit"]:
            open(state, "w").write(sys.argv[sys.argv.index("-m") + 1]); print("Successfully submitted")
        elif sys.argv[1:3] == ["competitions", "submissions"]:
            print("fileName,date,description,status,publicScore,privateScore")
            print("sub.csv,2026-10-05 12:00:00," + open(state).read() + ",SubmissionStatus.COMPLETE,61.2,")
        """)); (fb / "kaggle").chmod(0o755)
    setting("via", "kaggle"); setting("competition", "demo-contest")
    rc, out = rs("submit", vl, extra_env={"PATH": f"{fb}:{os.environ.get('PATH', '')}"})
    check("kaggle adapter: uploads and reads the public score", rc == 0 and f"{vl} public 61.2" in out, out)
    setting("via", "queue")
    rc, out = rs("submit", vk); m1 = re.search(r"queued (\S+)", out); n1 = m1.group(1) if m1 else "?"
    check("queue: submit leaves the file for the uploader", rc == 0 and (Q / "pending" / f"{n1}.csv").exists(), out)
    rc, out = rs("withdraw", vk, stdin="Not worth a slot.")
    check("withdraw removes a file the uploader hasn't taken", rc == 0 and not (Q / "pending" / f"{n1}.csv").exists(), out)
    rc, out = rs("submit", vx); m2 = re.search(r"queued (\S+)", out); n2 = m2.group(1) if m2 else "?"
    for ext in ("csv", "json"):                                  # the uploader starts on it
        if (Q / "pending" / f"{n2}.{ext}").exists(): (Q / "pending" / f"{n2}.{ext}").rename(Q / "taken" / f"{n2}.{ext}")
    rc, out = rs("withdraw", vx, stdin="Too late.")
    check("withdraw refuses once the uploader has the file", rc != 0 and "with the uploader" in out, out)
    (Q / "results" / f"{n2}.json").write_text(json.dumps({"name": n2, "status": "scored", "public": 60.0, "uploaded_at": "2026-01-01T00:00:00Z"}))
    rc, out = rs("collect")
    check("collect records the uploader's result", rc == 0 and f"{vx} public 60.0" in out, out)
    rc, out = rs("submit", vcl); m3 = re.search(r"queued (\S+)", out); n3 = m3.group(1) if m3 else "?"
    rs("withdraw", vcl, stdin="Changed my mind.")
    (Q / "results" / f"{n3}.json").write_text(json.dumps({"name": n3, "status": "scored", "public": 59.5}))   # uploaded anyway
    rc, out = rs("collect")
    check("a late result clears the withdrawal: the platform is the source of truth", rc == 0 and "withdrawal cleared" in out, out)
    rc, out = rs("uploader-prompt")
    check("uploader-prompt gives a ready prompt with the queue and its protocol", rc == 0 and "PROTOCOL.md" in out and "submit_queue" in out, out)
    rc, out = rs("amend", qc, "--set", "axis=nonsense", stdin="a typo")
    check("amend refuses a value outside a field's choices", rc != 0 and "must be one of" in out, out)
    setting("via", "manual")

    # --- long runs: detached and queued, followed with progress and ETA, stopped, timed out, resumed from checkpoints
    RUNS = repo / "artifacts" / "runs"
    def running(pid):                         # exists and isn't a zombie
        try: os.kill(int(pid), 0)
        except (ProcessLookupError, TypeError, ValueError): return False
        try: return open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0] != "Z"
        except OSError: return True
    def until(cond, secs=60):
        t = time.time()
        while time.time() - t < secs:
            if cond(): return True
            time.sleep(0.2)
        return False
    def events(kind, rid):
        out = []
        for l in log.read_text().splitlines():
            if f'"type":"{kind}"' in l and f'"ref":"{rid}"' in l:
                try: out.append(json.loads(l))
                except ValueError: pass
        return out
    def done(rid):
        try: return json.loads((RUNS / rid / "progress.json").read_text()).get("done", 0)
        except (OSError, ValueError): return 0
    def launch(*args, **kw):
        rc, out = rs("run", *args, wait=False, **kw); return (ids(out, "R") or ["R-NONEXX"])[0], rc, out
    slow = textwrap.dedent("""\
        import json, os, subprocess, time
        o = os.environ["RESEARCH_RUN_DIR"]
        open(f"{o}/worker.pid", "w").write(str(subprocess.Popen(["sleep", "300"]).pid))   # a worker in the run's group
        json.dump({"done": 1, "total": 4, "unit": "step"}, open(f"{o}/progress.json", "w"))
        time.sleep(300)
        """)
    median = textwrap.dedent("""\
        import os, pandas as pd
        o = os.environ["RESEARCH_RUN_DIR"]; tr, te = pd.read_csv("data/raw/train.csv"), pd.read_csv("data/raw/test.csv")
        tr = tr.sort_values("created"); va = tr.tail(len(tr) // 5); med = tr.head(len(tr) - len(va))["y"].median()
        pd.DataFrame({"id": va["id"], "fold": 0, "y": va["y"], "pred": med}).to_csv(f"{o}/oof.csv", index=False)
        pd.DataFrame({"id": te["id"], "pred": med}).to_csv(f"{o}/preds_test.csv", index=False)
        print("OMP_WAIT_POLICY", os.environ.get("OMP_WAIT_POLICY"))
        """)
    setting("max_concurrent_runs", 1)
    qsl, qck = new_ids(rs("ideas", stdin="model | A slow scripted model\nmodel | Linear on slow features, interrupted and resumed\n")[1])
    esl = rs("new", "E", qsl, "--quiet")[1].strip()
    t0 = time.time(); r1, rc, out = launch(esl, "--script", stdin=slow)
    check("`run` returns at once with the run ID; the run goes on in the background",
          rc == 0 and time.time() - t0 < 30 and until(lambda: done(r1) == 1, 30), out)
    r2, rc, out = launch(esl, "--script", stdin=median); r3, rc3, out3 = launch(esl, "--script", stdin=median)
    check("runs beyond max_concurrent_runs wait in a queue", rc == 0 and "queued: 1 running, 0 ahead" in out
          and "1 ahead" in out3, out + out3)
    rc, st = rs("status")
    check("status shows a running run's progress and ETA, and the queue",
          re.search(rf"(?m)^running +{r1} .*step 1/4, ETA", st) is not None and re.search(rf"(?m)^queued +{r2} ", st) is not None, st)
    check("status estimates how long the queued runs will take", re.search(r"(?m)^queue +2 queued: about \d", st) is not None, st)
    t1 = time.time(); rc, out = rs("run", esl, "--base", base_run, "--script", stdin=scale_test)
    check("a post-processing run (--base) has its own lane: it runs at once, though trainings fill the slots and wait",
          rc == 0 and " succeeded" in out and time.time() - t1 < 60 and not events("run_end", r1), out)
    rc, out = rs("wait", r1, "--timeout", "0.05")
    check("`wait --timeout` gives up, saying the run goes on and how far it is", rc == 3 and "still going" in out and "step 1/4" in out, out)
    rc, out = rs("close", esl, "--verdict", "skip", stdin="Not yet.")
    check("close refuses while the experiment has queued or running runs", rc != 0 and "still queued or running" in out, out)
    rc, out = rs("stop", r3, stdin="Not needed.")
    check("stop takes a queued run out of the queue before it starts", rc == 0 and f"{r3} stopped" in out and not events("run_start", r3), out)
    pid1 = (events("run_start", r1) or [{}])[0].get("pid"); wpid = int((RUNS / r1 / "worker.pid").read_text())
    rc, out = rs("stop", r1, stdin="Too slow for the selftest.")
    check("stop ends a running run and the workers it started", rc == 0 and f"{r1} stopped" in out
          and until(lambda: not running(pid1) and not running(wpid), 15), out)
    rc, out = rs("wait", r2)
    check("a queued run starts when a slot frees up; `wait` reports its result", rc == 0 and f"{r2} succeeded" in out
          and score_in(out) is not None, out)
    check("runs get passive OpenMP waiting, so overlapping runs share the cores instead of fighting over them",
          "OMP_WAIT_POLICY passive" in (RUNS / r2 / "log.txt").read_text())
    def tree(pid):                            # pid and all its descendants, as a tool's tree-kill finds them
        kids = {}
        for d in Path("/proc").iterdir():
            try: kids.setdefault(int(open(d / "stat").read().rsplit(")", 1)[1].split()[1]), []).append(int(d.name))
            except (OSError, ValueError, IndexError): pass
        out, todo = [], [pid]
        while todo: p = todo.pop(); out.append(p); todo += kids.get(p, [])
        return out
    before = set(os.listdir(RUNS)); new_run = lambda: next((r for r in os.listdir(RUNS) if r not in before and done(r) == 1), None)
    cli = subprocess.Popen([sys.executable, "tools/research.py", "run", "--wait", esl, "--script"], cwd=repo, stdin=subprocess.PIPE,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, start_new_session=True)
    cli.stdin.write(slow); cli.stdin.close()
    until(lambda: new_run() is not None, 30); rk = new_run() or "R-NONEXX"
    for p in tree(cli.pid):
        try: os.kill(p, signal.SIGKILL)
        except ProcessLookupError: pass
    cli.wait(); time.sleep(1)
    rc, st = rs("status")
    check("killing the command that started a run, with its whole process tree, leaves the run going",
          re.search(rf"(?m)^running +{rk} ", st) is not None and "reconcile" not in st, st)
    rs("stop", rk, stdin="Done checking.")
    rc, out = rs("run", esl, "--script", "--timeout", "0.05", stdin=slow)
    check("--timeout ends a run that runs too long", rc == 1 and "timed_out" in out and "timed out after 0.05 min" in out, out)

    setting("max_concurrent_runs", 2)
    eck = rs("new", "E", qck, "--quiet")[1].strip(); ov = ("--", "model=linear", "features=slow", "protocol=proto-roll")
    rref, _, _ = launch(eck, *ov); rint, _, out = launch(eck, *ov)
    started = until(lambda: done(rint) >= 1, 90)
    rc, out = rs("stop", rint, stdin="Interrupt it to check resuming.")
    check("train.py reports progress per fit; a run can be stopped between fits", started and f"{rint} stopped" in out, out)
    rc, out = rs("run", "--resume", rint); rc2, out2 = rs("wait", rref)
    text = (RUNS / rint / "log.txt").read_text()
    check("--resume continues in the run's folder from its saved folds, to the uninterrupted run's score",
          rc == 0 and rc2 == 0 and "restored from checkpoint" in text and "attempt 2" in text
          and score_in(out) is not None and score_in(out) == score_in(out2), out + out2 + text[-300:])
    check("the run records its attempts", field(rint, "attempts") == 2)

    setting("max_concurrent_runs", 1)
    rs1, _, _ = launch(esl, "--script", stdin=slow); until(lambda: done(rs1) == 1, 30)
    rq, _, _ = launch(esl, "--script", stdin=median)
    def supervisor_of(rid):                  # found by its command line: the record keeps no supervisor pids
        out = subprocess.run(["pgrep", "-f", f"_supervise {rid}"], capture_output=True, text=True).stdout.split()
        return int(out[0]) if out else -1
    flagged = lambda rid: until(lambda: re.search(rf"(?m)^\w+ +{rid} .*nothing supervises", rs("status")[1]) is not None, 45)
    qsup = supervisor_of(rq); os.kill(qsup, signal.SIGKILL); until(lambda: not running(qsup), 10)
    check("once a supervisor's heartbeat stops, status flags its queued run", flagged(rq))
    rc, out = rs("reconcile")
    check("reconcile gives a queued run a new supervisor", f"{rq} was queued with no supervisor" in out, out)
    sup, pid = supervisor_of(rs1), events("run_start", rs1)[0]["pid"]
    os.kill(sup, signal.SIGKILL); os.killpg(pid, signal.SIGKILL)       # a crash: both go without a word
    until(lambda: not running(sup) and not running(pid), 10); flagged(rs1)
    rc, out = rs("reconcile")
    check("reconcile marks a run whose processes are gone failed, and offers to resume it",
          f"{rs1} was not running: marked failed" in out and f"run --resume {rs1}" in out, out)
    rc, out = rs("wait", rq)
    check("the new supervisor runs the queued run", rc == 0 and f"{rq} succeeded" in out, out)

    (fb / "nvidia-smi").write_text('#!/bin/sh\ncat "$(dirname "$0")/gpu_free.txt"\n'); (fb / "nvidia-smi").chmod(0o755)
    (fb / "gpu_free.txt").write_text("1000\n"); path = {"PATH": f"{fb}:{os.environ.get('PATH', '')}"}
    setting("min_free_gpu_mb", 4000)
    rg, rc, out = launch(esl, "--script", stdin=median, extra_env=path)
    until(lambda: "GPU memory" in (RUNS / rg / "supervisor.txt").read_text(), 15)
    rc, st = rs("status", extra_env=path)
    check("the GPU guard holds a queued run while too little GPU memory is free",
          re.search(rf"(?m)^queued +{rg} +waiting for GPU memory: 1000 MB free", st) is not None, st)
    (fb / "gpu_free.txt").write_text("8000\n")
    rc, out = rs("wait", rg, extra_env=path)
    check("the guarded run starts once the memory is free", rc == 0 and f"{rg} succeeded" in out, out)
    setting("min_free_gpu_mb", "null")
    setting("min_free_ram_mb", 10 ** 9)
    rm, rc, out = launch(esl, "--script", stdin=median)
    until(lambda: (RUNS / rm / "supervisor.txt").exists() and "waiting for memory" in (RUNS / rm / "supervisor.txt").read_text(), 15)
    rc, st = rs("status")
    check("the RAM guard holds a queued run while too little memory is available", re.search(rf"(?m)^queued +{rm} +waiting for memory", st) is not None, st)
    setting("min_free_ram_mb", 0)
    rc, out = rs("wait", rm); check("the run starts once the guard allows it", rc == 0 and f"{rm} succeeded" in out, out)
    setting("max_concurrent_runs", 3)                # memory nearly gone with runs sharing the machine: of those that
    pause = "import time; time.sleep(25)\n" + median  # started after the oldest, the one holding the most makes room
    big = "import time, numpy as np; x = np.ones(40_000_000); time.sleep(25)\n" + median            # about 300 MB more
    mem = lambda rid: int((RUNS / rid / "memory").read_text()) if (RUNS / rid / "memory").exists() else 0
    ra, _, _ = launch(esl, "--script", stdin=pause); until(lambda: events("run_start", ra), 20)
    rb, _, _ = launch(esl, "--script", stdin=big); until(lambda: events("run_start", rb), 20)
    rc_, _, _ = launch(esl, "--script", stdin=pause); until(lambda: events("run_start", rc_), 20)
    until(lambda: mem(rb) > mem(rc_) + 250, 15)
    rc, st = rs("status")
    check("status shows each running run's memory", re.search(rf"(?m)^running +{rb} .*\d MB", st) is not None, st)
    setting("min_free_ram_mb", 10 ** 9)
    evicted = until(lambda: events("run_evicted", rb), 25)
    setting("min_free_ram_mb", 0)
    check("when memory runs low the run holding the most, of those newer than the oldest, is evicted; the others go on",
          evicted and not events("run_evicted", ra) and not events("run_evicted", rc_), f"{mem(ra)} {mem(rb)} {mem(rc_)} MB")
    rc, out = rs("wait", ra, rb, rc_)
    check("the evicted run starts again from the front of the queue, resumes and finishes",
          rc == 0 and f"{rb} succeeded" in out and field(rb, "attempts") == 2, out)
    setting("max_concurrent_runs", 2)                # a queued run's expected peak counts: here that of the run it repeats
    ra, _, _ = launch(esl, "--script", stdin=pause); until(lambda: events("run_start", ra), 20)
    free = next(int(l.split()[1]) // 1024 for l in open("/proc/meminfo") if l.startswith("MemAvailable:"))
    setting("min_free_ram_mb", max(1, free - 150))
    rd, _, _ = launch(esl, "--like", rb)
    held = until(lambda: (RUNS / rd / "supervisor.txt").exists() and f"({rb}, which it repeats)" in (RUNS / rd / "supervisor.txt").read_text(), 20)
    setting("min_free_ram_mb", 0)
    check("the RAM guard counts the peak a queued run is expected to reach (from the run it repeats)", held,
          (RUNS / rd / "supervisor.txt").read_text() if (RUNS / rd / "supervisor.txt").exists() else "")
    rs("stop", ra, rd, stdin="selftest: done with the guard")
    p = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, 'tools'); import research; "
                        "print(research.ram_reserve({'min_free_ram_mb': 'auto'}), research.ram_reserve({'min_free_ram_mb': 1500}))"],
                       cwd=repo, capture_output=True, text=True)
    total = next(int(l.split()[1]) // 1024 for l in open("/proc/meminfo") if l.startswith("MemTotal:"))
    check("min_free_ram_mb: auto keeps 10% of the machine's memory free, at least 2000 MB; a number stays as given",
          p.stdout.split() == [str(max(2000, total // 10)), "1500"], p.stdout + p.stderr[-300:])
    setting("max_concurrent_runs", 1)                # agents take turns in the queue: one agent's sweep doesn't hold up another
    short = "import time; time.sleep(3)\n" + median
    x1, _, _ = launch(esl, "--script", stdin="import time; time.sleep(10)\n" + median); until(lambda: events("run_start", x1), 20)
    x2, _, _ = launch(esl, "--script", stdin=short); x3, _, _ = launch(esl, "--script", stdin=short)
    y1, _, _ = launch(esl, "--script", stdin=short, agent="other")
    rc, out = rs("wait", x1, x2, x3, y1)
    starts = {r: events("run_start", r)[-1]["t"] if events("run_start", r) else "~" for r in (x2, x3, y1)}
    check("a run another agent queues later starts before this agent's further queued runs",
          rc == 0 and starts[y1] <= starts[x2] <= starts[x3], f"{starts} {out[-300:]}")
    setting("max_concurrent_runs", 2)

    # --- a worktree for a parallel agent: its own code, the one log, shared runs and data
    rc, out = rs("worktree", "side")
    check("worktree refuses, creating nothing, until git tracks the log", rc != 0 and "commit research/log.jsonl" in out
          and not (repo.parent / "repo-side").exists(), out)
    git("-c", "user.email=t@t", "-c", "user.name=t", "add", "-A"); git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "log")
    rc, out = rs("worktree", "side", "--quiet"); wt = Path(out.strip())
    check("worktree creates a checkout linked to the shared log and runs",
          rc == 0 and wt.is_dir() and (wt / "research" / "log.jsonl").resolve() == log.resolve()
          and (wt / "artifacts").resolve() == (repo / "artifacts").resolve(), out)
    gst = subprocess.run(["git", "status", "--porcelain"], cwd=wt, capture_output=True, text=True).stdout
    check("the worktree's git status stays clean", gst.strip() == "", gst)
    rc, out = rs("ideas", stdin="data | An idea from the side worktree\n", cwd=wt)
    check("events from the worktree land in the one log, tagged with its identity",
          "An idea from the side worktree" in log.read_text() and '"by":"side/' in log.read_text(), out)
    rc, st = rs("status", cwd=wt); check("status in the worktree shows the shared best", vp in st, st)
    check("the worktree shares research/project.md: one set of judge and contest settings",
          (wt / "research" / "project.md").resolve() == pm.resolve())
    trunk = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
    (repo / "src" / pkg / "merged_from_main.py").write_text("# code the main checkout committed after the worktree was made\n")
    git("-c", "user.email=t@t", "-c", "user.name=t", "add", "-A"); git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "main: code and log")
    ident_env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    rc, out = rs("merge", trunk, cwd=wt, extra_env=ident_env)
    gst = subprocess.run(["git", "status", "--porcelain"], cwd=wt, capture_output=True, text=True).stdout
    check("merge brings the main checkout's code into a worktree, though the main checkout committed the shared log",
          rc == 0 and (wt / "src" / pkg / "merged_from_main.py").exists() and (wt / "research" / "log.jsonl").resolve() == log.resolve()
          and (wt / "research" / "project.md").resolve() == pm.resolve() and gst.strip() == "", out + gst)
    rc, out = rs("show", re.findall(r"ev-[0-9A-Z]{8}", rs("note", "--kind", "message", stdin="Full text. " * 30, agent="other")[1])[0])
    check("show ev-… prints a note in full", rc == 0 and out.count("Full text.") == 30, out)
    p = subprocess.run([sys.executable, "-c", f"import numpy as np, pandas as pd; from {pkg}.evaluation.validity import _separability; "
                        "a = pd.DataFrame({'x': [np.nan] * 60, 'y': np.arange(60.0)}); "
                        "print(_separability(a, a.copy(), ['x']), 0 <= _separability(a, a.copy(), ['x', 'y']) <= 1); "
                        "f = lambda k, v: pd.DataFrame({'z': [np.nan] * (300 - k) + [v] * k}); "     # values in one block: a CV
                        "print(*(0 <= _separability(f(k, 1.0), f(k, 2.0), ['z']) <= 1 for k in (1, 10)))"],  # fold misses them
                       cwd=repo, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(repo / "src")})
    check("the validity check takes an empty column (chance) and one with only a few values",
          p.stdout.split() == ["0.5", "True", "True", "True"], p.stdout + p.stderr[-300:])

    # --- the correction cycle: amend and retract by the IDs the CLI shows; open work stays visible
    rc, out = rs("amend", qh, "--set", "axis=ensemble", stdin="Relabel.")
    check("amend corrects a record by the ID shown", rc == 0 and "[ensemble]" in rs("show", qh)[1], out)
    rs("amend", qh, "--set", "axis=model", stdin="Back.")
    nid = (re.findall(r"ev-[2-9A-Z]{8}", rs("note", "--kind", "directive", stdin="A directive the user will revoke.")[1]) or ["ev-NONEXXXX"])[0]
    rc, out = rs("amend", nid, "--retract", stdin="The user revoked it.")
    check("a retracted directive leaves status and handoff",
          rc == 0 and "will revoke" not in rs("status")[1] and "will revoke" not in rs("handoff")[1], out)
    pev = re.findall(r"promoted .*\((ev-[2-9A-Z]{8})\)", rs("show", vp)[1])
    rc, out = rs("amend", (pev or ["ev-NONEXXXX"])[-1], "--retract", stdin="Promoted by mistake.")
    check("retracting a promotion makes the previous best the best again", rc == 0 and f"best        {vt}" in rs("status")[1], out)
    rc, out = rs("score", vp, "--public", "60.7", "--fix")
    check("score --fix replaces a mistyped public score", rc == 0 and "scored 60.7" in rs("show", vp)[1], out)
    rc, out = rs("invalidate", "Q-NONEXX", stdin="Nonsense.")
    check("invalidate refuses what isn't a protocol, run, solution or hash", rc != 0, out)
    rc, out = rs("invalidate", vq, stdin="Built on a buggy script.")
    check("invalidating a solution makes it suspect", rc == 0 and vq in out.split("suspect now:")[-1], out)
    rc, out = rs("amend", (re.findall(r"\((ev-[2-9A-Z]{8})\)", out) or ["ev-NONEXXXX"])[0], "--retract", stdin="False alarm.")
    check("an invalidation can be undone", rc == 0 and not any(vq in l for l in rs("status")[1].splitlines() if l.startswith("suspect")), out)
    vev = (re.findall(r"\((ev-[2-9A-Z]{8})\)", rs("verdict", qk, "--value", "supported", stdin="A verdict given by mistake.")[1]) or ["ev-NONEXXXX"])[0]
    rs("amend", vev, "--retract", stdin="Wrong question.")
    check("a retracted verdict leaves the review brief", "given by mistake" not in review()[1])
    rc, out = rs("final", vp, vt)
    check("final refuses more nominations than the contest takes", rc != 0 and "takes 1" in out, out)
    rc, out = rs("final", vh)
    check("final refuses a pick locally worse than the best whose public score doesn't beat it beyond public_noise",
          rc != 0 and "a choice on noise" in out and f"vs the best {vt}" in out, out)
    rc, out = rs("final", vt)
    check("final takes the best", rc == 0 and f"final nominations: {vt}" in out, out)
    rc, st = rs("status")
    check("status lists your open experiments", re.search(r"(?m)^open +\d+ experiment", st) is not None, st)
    rc, out = rs("new", "E", qv)
    check("new E notes an open experiment on the same question", rc == 0 and f"{qv} already has open {ev}" in out, out)

    # --- several agents: promotions against the current best, messages, last activity; the launcher; small fixes
    rc, out = rs("promote", vh, stdin="An older solution again.")
    check("promote refuses a candidate that loses to the current best (another agent may have moved it)",
          rc != 0 and "the best moved" in out, out)
    rc, out = rs("note", "--kind", "message", stdin="Take the next upload slot. " + "Details. " * 50, agent="other")
    check("messages between agents may run to 600 characters", rc == 0, out)
    rc, st = rs("status")
    check("status shows messages from the other agents", re.search(r"(?m)^message +\[other .*Take the next upload slot", st) is not None, st)
    check("the others line says when each agent was last active", re.search(r"others +other: A-\w+ .*last active", st) is not None, st)
    rc, out = rs("close", ecx, "--mint")
    check("close --mint mints later from an experiment closed without it", rc == 0 and "minted V-" in out, out)
    rc, out = rs("close", ecx, "--mint")
    check("... once", rc != 0 and "already minted" in out, out)
    (repo / "preds_alt.csv").write_text("row,pred\n" + "".join(f"{i},1.0\n" for i in pd.read_csv(repo / "data/raw/sample_submission.csv")["id"]))
    p = subprocess.run([sys.executable, "-c", f"from {pkg}.submission import build; build('preds_alt.csv', 'data/raw/sample_submission.csv', 'sub_alt.csv')"],
                       cwd=repo, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(repo / "src")})
    check("submissions match predictions to the sample by the id column's position, not its name", p.returncode == 0, p.stderr[-300:])
    for tool in ("claude", "codex"): (fb / tool).write_text('#!/bin/sh\necho "$RESEARCH_AGENT $@"\necho "unattended=$RESEARCH_UNATTENDED"\necho "pythonpath=$PYTHONPATH"\n'); (fb / tool).chmod(0o755)
    fake = {**os.environ, "PATH": f"{fb}:{os.environ.get('PATH', '')}"}
    out = subprocess.run(["./launch.sh", "unattended", "codex"], cwd=repo, capture_output=True, text=True, env=fake).stdout
    check("launch.sh starts Codex as main/codex, unsandboxed and never asking",
          out.startswith("main/codex ") and "--sandbox danger-full-access --ask-for-approval never" in out, out)
    check("launch.sh puts the checkout's own src first on PYTHONPATH, so each worktree imports its own code",
          f"pythonpath={repo}/src" in out or f"pythonpath={repo.resolve()}/src" in out, out)
    out = subprocess.run(["./launch.sh"], cwd=repo, capture_output=True, text=True, env=fake).stdout
    check("launch.sh starts Claude as main/claude with the project's settings passed explicitly",
          out.startswith("main/claude ") and f"--settings {repo}/.claude/settings.json" in out and "--model opus" in out
          and "unattended=\n" in out, out)
    (repo / "prompt.txt").write_text("Work on the contest.")
    out = subprocess.run(["./launch.sh", "unattended", "codex", "--prompt", "prompt.txt"], cwd=repo, capture_output=True, text=True, env=fake).stdout
    check("launch.sh --prompt runs Codex headless (exec --json) with the prompt", out.startswith("main/codex exec --json --sandbox danger-full-access Work on"), out)
    out = subprocess.run(["./launch.sh", "unattended", "claude", "sonnet", "--prompt", "prompt.txt"], cwd=repo, capture_output=True, text=True, env=fake).stdout
    check("launch.sh --prompt runs Claude headless in auto mode, streaming JSON, marked unattended",
          out.startswith("main/claude -p Work on the contest.") and "--model sonnet --permission-mode auto --output-format stream-json" in out
          and "unattended=1" in out, out)

    silent = subprocess.Popen([sys.executable, "tools/research.py", "note", "--kind", "message"], cwd=repo, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)   # stdin open, nothing written
    try: rc = silent.wait(timeout=20); out = silent.stdout.read()
    except subprocess.TimeoutExpired: silent.kill(); rc, out = None, "still waiting after 20 s"
    silent.stdin.close()
    check("a command whose stdin stays open and silent refuses in seconds instead of hanging", rc not in (0, None) and "required on stdin" in out, out)
    check("... and shows the command again with the heredoc it lacked",
          "python tools/research.py note --kind message <<'EOF'" in out and "  EOF" in out, out)

    # --- corrections and integrity
    run_end = next(json.loads(l) for l in log.read_text().splitlines() if l.strip() and '"run_end"' in l)
    rc, out = rs("amend", run_end["id"], "--set", "score=0", stdin="try to rewrite a score")
    check("a run's score cannot be amended", rc != 0 and "cannot be amended" in out, out)
    before = len([l for l in log.read_text().splitlines() if l.strip()])
    with open(log, "ab") as fh: fh.write(b'\n{"id":"ev-TORN","t":"2')          # a write torn by a crash
    rc, out = rs("verdict", qt1, "--value", "skip", stdin="Not worth it now.")
    lines = [l for l in log.read_text().splitlines() if l.strip()]
    check("a torn line loses only itself", rc == 0 and len(lines) == before + 2 and '"skip"' in lines[-1], out)
    rc, st = rs("status"); check("status reports the unreadable line", "1 unreadable" in st, st)
    rc, out = rs("invalidate", "proto-001", stdin="metric bug found")
    rc, st = rs("status"); check("invalidating the protocol makes dependants suspect", "suspect" in st, st)
    rc, out = rs("report"); check("report renders", rc == 0 and "# Report" in out, out)

    ok = all(RESULTS)
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} checks passed" + ("" if ok else "  -- SELFTEST FAILED"))
    if ok: shutil.rmtree(tmp)
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
