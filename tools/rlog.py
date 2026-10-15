"""Event log and derived state.

The log is the only structured state. Only the CLI writes it. Everything the
agent or user sees -- best solution, frontier, quota, time left -- is derived here.
"""
from __future__ import annotations

import hashlib, json, os, platform, random, re, subprocess, sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "research" / "log.jsonl"
ALPHABET = "23456789ABCDEFGHJKMNPQRSTVWXYZ"          # no 0 O 1 I L U
AXES = ["data", "model", "target/loss", "tuning", "ensemble", "postprocess", "validation"]
REVIEW_IDEAS = 4                                      # ideas an outside review must log to lift a stall
CITATION = re.compile(r"https?://\S+|arxiv(?:\.org/abs/|:\s?)\d{4}\.\d{4,5}|\b10\.\d{4,9}/\S+", re.I)
VERDICTS = ["supported", "unsupported", "mixed", "skip"]
PROTECTED = {"metrics", "score", "comparison"}        # amend can never change these (the CLI computed them)
RETRACTABLE = {"note", "promote", "withdraw", "verdict", "score", "final", "invalidate"}   # `amend ID --retract` undoes these


def now() -> datetime:
    return datetime.now(timezone.utc)

def iso(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")

def parse_t(s: str | None) -> datetime | None:
    if not s: return None
    return datetime.fromisoformat(str(s).replace("Z", "+00:00"))

def short_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:12]

def hash_file(p: Path) -> str:
    return short_hash(Path(p).read_bytes())

def hash_tree(*dirs: Path) -> str:
    h = hashlib.sha256()
    for d in dirs:
        for f in sorted(Path(d).rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                h.update(str(f.relative_to(ROOT)).encode()); h.update(f.read_bytes())
    return h.hexdigest()[:12]

def tools_hash() -> str:
    """Identity of the framework code; a passing selftest records it and `run` requires it."""
    return hash_tree(ROOT / "tools")

def new_id(prefix: str) -> str:
    return prefix + "-" + "".join(random.choices(ALPHABET, k=6 if prefix != "ev" else 8))

def main_root() -> Path:
    """The main checkout. A worktree made by `research.py worktree` shares its log, runs, data and .venv."""
    common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()
    return Path(common).parent if common else ROOT

def worktree_name() -> str:
    m = main_root()
    if m == ROOT: return "main"
    return ROOT.name[len(m.name) + 1:] if ROOT.name.startswith(m.name + "-") else ROOT.name

def _ancestors():
    """argv of each ancestor process, nearest first (/proc on Linux, else `ps`)."""
    pid = os.getppid()
    for _ in range(30):
        if pid <= 1: return
        try:
            argv = [a.decode(errors="ignore") for a in open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0") if a]
            ppid = int(open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            out = subprocess.run(["ps", "-o", "ppid=", "-o", "args=", "-p", str(pid)], capture_output=True, text=True).stdout.split(None, 1)
            if not out: return
            ppid, argv = int(out[0]), (out[1].split() if len(out) > 1 else [])
        yield argv
        pid = ppid

_AGENT: str | None = None
def agent() -> str:
    """Who is writing: $RESEARCH_AGENT if set, else '<worktree>/<program>', the program being the first claude or
    codex process above this one ('user' for a person at a shell). Recorded on every event as `by`."""
    global _AGENT
    if _AGENT is None:
        prog = "user"
        for argv in _ancestors():
            exe, nxt = (os.path.basename(argv[0]).lower() if argv else ""), (argv[1].lower() if len(argv) > 1 else "")
            hit = next((p for p in ("claude", "codex") if exe.startswith(p) or (exe.startswith(("node", "bun")) and p in nxt)), None)
            if hit: prog = hit; break
        _AGENT = os.environ.get("RESEARCH_AGENT") or f"{worktree_name()}/{prog}"
    return _AGENT

def env_stamp() -> dict:
    lock = next((ROOT / n for n in ("uv.lock", "requirements.lock", "requirements.txt", "pyproject.toml")
                 if (ROOT / n).exists()), None)
    return {"python": platform.python_version(), "lock": hash_file(lock) if lock else None}


# --------------------------------------------------------------------- write / read
def append(type_: str, ref: str | None = None, **fields) -> dict:
    """One event, one write() call, leading newline so a torn line never swallows the next."""
    ev = {"id": new_id("ev"), "t": iso(now()), "type": type_, "ref": ref, "by": agent(),
          **({"env": env_stamp()} if type_ == "note" else {}), **fields}      # environment notes are rechecked against env
    LOG.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(LOG, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, ("\n" + json.dumps(ev, separators=(",", ":"), default=str)).encode())
    finally:
        os.close(fd)
    return ev

def read() -> tuple[list[dict], int]:
    """Events deduplicated by id (union merges can duplicate) and ordered by time."""
    if not LOG.exists(): return [], 0
    good, bad = {}, 0
    for raw in LOG.read_bytes().split(b"\n"):
        if not raw.strip(): continue
        try:
            ev = json.loads(raw); good[ev["id"]] = ev
        except Exception:
            bad += 1
    return sorted(good.values(), key=lambda e: e["t"]), bad


# --------------------------------------------------------------------- derived state
@dataclass
class State:
    events: list = field(default_factory=list)
    corrupt: int = 0
    assignments: dict = field(default_factory=dict)
    questions: dict = field(default_factory=dict)
    experiments: dict = field(default_factory=dict)
    runs: dict = field(default_factory=dict)
    solutions: dict = field(default_factory=dict)
    promotions: list = field(default_factory=list)
    submissions: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    validity: list = field(default_factory=list)
    invalid: dict = field(default_factory=dict)
    finals: list = field(default_factory=list)
    finals_ev: str | None = None
    selftests: list = field(default_factory=list)

    # ---------------- entities ----------------
    def active_assignment(self, me: str | None = None):
        """The latest assignment of agent `me` (anyone's when None); assignments recorded before identities count for all."""
        mine = [a for a in self.assignments.values() if me is None or a.get("by") in (me, None)]
        return mine[-1] if mine else None

    def verdicts(self, q):
        return self.questions[q]["verdicts"]

    def latest_verdict(self, q):
        v = self.verdicts(q)
        return v[-1] if v else None

    # ---------------- solutions ----------------
    def suspect(self, vid) -> bool:
        s = self.solutions[vid]
        deps = {vid, s.get("protocol_hash"), s.get("data_hash"), s.get("run"), s.get("protocol")}
        return bool(deps & set(self.invalid))

    def best(self):
        for p in reversed(self.promotions):
            if p["v"] in self.solutions and not self.suspect(p["v"]):
                return p["v"]
        return None

    # ---------------- search ----------------
    def frontier(self):
        out = {a: {"open": [], "tested": 0, "last": None} for a in AXES}
        for q in self.questions.values():
            a = out[q["axis"]]
            if q["verdicts"]:
                a["tested"] += 1
                t = q["verdicts"][-1]["t"]
                a["last"] = max(a["last"] or t, t)
            elif q["id"] not in {e["q"] for e in self.experiments.values() if not e.get("closed")}:
                a["open"].append(q["id"])
        return out

    def stall(self, k: int, by=None):
        """(streak, began) for agent `by` (everyone's when None). streak = compared experiments the agent closed since
        the later of the last promotion (anyone's) and the last outside review of its own that lifted a stall; began =
        when its current stall started (None if not stalled). Each agent counts its own: with several agents a
        team-wide count fills several times as fast. A stall is lifted by >= REVIEW_IDEAS ideas the agent logs with
        origin `review` after it began, at least one citing a URL, arXiv id or DOI."""
        live = self.promotions
        if len(live) <= 1: return [], None          # draft phase: the draft rule governs, not stagnation
        mine = lambda x, key: by is None or x.get(key) == by
        closed = sorted((e for e in self.experiments.values() if e.get("closed") and e.get("compare") and mine(e, "closed_by")),
                        key=lambda e: e["closed_i"])
        reviews = sorted((q for q in self.questions.values() if q.get("origin") == "review" and mine(q, "by")), key=lambda q: q["_i"])
        since = live[-1]["_i"]
        while True:
            streak = [e for e in closed if e["closed_i"] > since]
            if len(streak) < k: return streak, None
            began = streak[k - 1]; n = 0; cited = False; lifted = None
            for q in (q for q in reviews if q["_i"] > began["closed_i"]):
                n += 1; cited = cited or bool(CITATION.search(q.get("source") or ""))
                if n >= REVIEW_IDEAS and cited: lifted = q["_i"]; break
            if lifted is None: return streak, began["closed"]
            since = lifted

    def retest_candidates(self):
        """Rejected ideas whose verdict predates a promotion on another axis (parameter axes excluded)."""
        out = []
        for q in self.questions.values():
            v = q["verdicts"][-1] if q["verdicts"] else None
            if not v or v["value"] != "unsupported" or q["axis"] in ("tuning", "postprocess"): continue
            if any(p["_i"] > v["_i"] and p.get("axis") not in (None, q["axis"]) for p in self.promotions):
                out.append(q["id"])
        return out

    def model_drafts(self):
        """Model configs actually run (succeeded runs that name one), excluding the root baseline's."""
        ps = self.promotions
        root = self.runs.get(self.solutions[ps[0]["v"]]["run"], {}).get("model") if ps and ps[0]["v"] in self.solutions else None
        return {r["model"] for r in self.runs.values() if r.get("status") == "succeeded" and r.get("model")} - {root}

    # ---------------- contest ----------------
    def quota_used(self, window_h: float, count_failed: bool):
        """Submissions holding a quota slot in the rolling window, by the platform's upload time when known (else
        the record time or a scheduled slot, so a queued upload can sit in the future). Withdrawn ones hold none."""
        cut = iso(now() - timedelta(hours=window_h))
        return [s for s in self.submissions if upload_t(s) > cut and not s.get("withdrawn") and (count_failed or not s.get("failed"))]


def upload_t(s: dict) -> str:
    return s.get("uploaded_at") or max(s["t"], s.get("not_before") or "")

def _submission_for(subs: list, e: dict):
    """The submission a score / upload / withdraw event refers to: by its id, else the latest open one of the
    solution (a score may also land on a withdrawn one: the platform uploaded it anyway)."""
    if e.get("submission"): return next((s for s in subs if s["id"] == e["submission"]), None)
    open_ = [s for s in subs if s["v"] == e["v"] and s.get("public") is None]
    live = [s for s in open_ if not s.get("withdrawn")]
    return (live or (open_ if e["type"] in ("score", "upload") else []) or [None])[-1]


def derive() -> State:
    events, bad = read()
    st = State(events=events, corrupt=bad)
    # corrections first: amendments patch targets (never protected fields)
    patches, retracted = {}, set()
    for e in events:
        if e["type"] == "amend":
            if e.get("retract"): retracted.add(e["target"])
            patches.setdefault(e["target"], {}).update(
                {k: v for k, v in (e.get("set") or {}).items() if k not in PROTECTED})
    for e in events:
        if e["type"] == "invalidate" and e["id"] not in retracted: st.invalid[e["ref"]] = e
    for i, e in enumerate(events):
        if e["id"] in retracted: continue                     # undone with `amend ... --retract`
        e = {**e, **patches.get(e["id"], {}), "_i": i}      # _i: position in the log; timestamps are whole seconds
        t, ref = e["type"], e.get("ref")
        if t == "assign":
            st.assignments[ref] = {**e, "id": ref}
        elif t == "question":
            st.questions[ref] = {**e, "id": ref, "verdicts": []}
        elif t == "verdict" and e["q"] in st.questions:
            st.questions[e["q"]]["verdicts"].append(e)
        elif t == "experiment":
            st.experiments[ref] = {**e, "id": ref, "runs": [], "closed": None}
        elif t == "run_queued":                 # a run waits for its supervisor to start it (queue order: _qi)
            st.runs[ref] = {**e, "id": ref, "status": "queued", "_qi": i, "queued_at": e["t"], "attempts": 0}
            if e["e"] in st.experiments: st.experiments[e["e"]]["runs"].append(ref)
        elif t == "run_start":
            if ref in st.runs:
                st.runs[ref].update({k: v for k, v in e.items() if k not in ("id", "t", "type", "ref", "env", "by", "_i")})
            else:                               # logs from before queued runs
                st.runs[ref] = {**e, "id": ref}
                if e["e"] in st.experiments: st.experiments[e["e"]]["runs"].append(ref)
            r = st.runs[ref]; r.update(status="running", started=e["t"], started_i=i, attempts=r.get("attempts", 0) + 1)
        elif t == "run_evicted" and ref in st.runs:     # stopped to make room in memory; back at the front of the queue
            r = st.runs[ref]; n = r.get("evictions", 0) + 1  # (it keeps _qi); evicted twice, it runs alone
            r.update(status="queued", queued_at=e["t"], evicted_at=e["t"], evictions=n, alone=n >= 2,
                     peak_mb=max(r.get("peak_mb") or 0, e.get("peak_mb") or 0))
        elif t == "run_resumed" and ref in st.runs:     # back in the queue, in the same folder (attempts counts starts)
            r = st.runs[ref]; r.update(status="queued", _qi=i, queued_at=e["t"], **({"timeout_min": e["timeout_min"]} if "timeout_min" in e else {}))
            for k in ("score", "metrics", "error", "ended", "public_only", "resources", "artifacts"): r.pop(k, None)
        elif t == "run_end" and ref in st.runs:
            r = st.runs[ref]; r.update({k: v for k, v in e.items() if k not in ("id", "t", "type", "ref", "env", "by")})
            r["ended"] = e["t"]; mb = (e.get("resources") or {}).get("max_rss_mb")   # peak_mb: the most it took, any attempt
            if mb: r["peak_mb"] = max(r.get("peak_mb") or 0, mb)
        elif t == "close" and ref in st.experiments:
            st.experiments[ref]["closed"] = e["t"]; st.experiments[ref]["closed_i"] = i; st.experiments[ref]["closed_by"] = e.get("by")
        elif t == "solution":
            st.solutions[ref] = {**e, "id": ref, "submissions": [], "public": []}
        elif t == "promote":
            st.promotions.append(e)
        elif t == "submit":
            s = {**e}; st.submissions.append(s)
            if e["v"] in st.solutions: st.solutions[e["v"]]["submissions"].append(s)
        elif t in ("score", "upload", "withdraw"):
            s = _submission_for(st.submissions, e)
            if s is None: continue
            if t == "withdraw": s["withdrawn"], s["withdraw_ev"] = e["t"], e["id"]
            elif t == "upload" and e.get("status") == "failed": s["failed"] = e.get("message") or True
            elif t == "upload": s["uploaded_at"] = e.get("uploaded_at") or e["t"]
            else:
                s["public"], s["score_ev"] = e["public"], e["id"]
                if e.get("uploaded_at"): s["uploaded_at"] = e["uploaded_at"]
                s.pop("withdrawn", None); s.pop("withdraw_ev", None)   # the platform scored it: it was uploaded after all
        elif t == "note":
            st.notes.append(e)
        elif t == "validity":
            st.validity.append(e)
        elif t == "final":
            st.finals, st.finals_ev = e["vs"], e["id"]
        elif t == "selftest":
            st.selftests.append(e)
    return st
