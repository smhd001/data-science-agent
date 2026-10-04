"""Event log and derived state.

The log is the only structured state. Only the CLI writes it. Everything the
agent or user sees -- best solution, frontier, quota, time left -- is derived here.
"""
from __future__ import annotations

import hashlib, json, os, platform, random, sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "research" / "log.jsonl"
ALPHABET = "23456789ABCDEFGHJKMNPQRSTVWXYZ"          # no 0 O 1 I L U
AXES = ["data", "model", "target/loss", "tuning", "ensemble", "validation"]
VERDICTS = ["supported", "unsupported", "mixed", "skip"]
PROTECTED = {"metrics", "score"}                      # amend can never change these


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

def env_stamp() -> dict:
    lock = next((ROOT / n for n in ("uv.lock", "requirements.lock", "requirements.txt", "pyproject.toml")
                 if (ROOT / n).exists()), None)
    return {"python": platform.python_version(), "lock": hash_file(lock) if lock else None}


# --------------------------------------------------------------------- write / read
def append(type_: str, ref: str | None = None, **fields) -> dict:
    """One event, one write() call, leading newline so a torn line never swallows the next."""
    ev = {"id": new_id("ev"), "t": iso(now()), "type": type_, "ref": ref, "env": env_stamp(), **fields}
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
    selftests: list = field(default_factory=list)

    # ---------------- entities ----------------
    def active_assignment(self):
        return list(self.assignments.values())[-1] if self.assignments else None

    def verdicts(self, q):
        return self.questions[q]["verdicts"]

    def latest_verdict(self, q):
        v = self.verdicts(q)
        return v[-1] if v else None

    # ---------------- solutions ----------------
    def suspect(self, vid) -> bool:
        s = self.solutions[vid]
        deps = {s.get("protocol_hash"), s.get("data_hash"), s.get("run"), s.get("protocol")}
        return bool(deps & set(self.invalid))

    def best(self):
        for p in reversed(self.promotions):
            if not p.get("retracted") and p["v"] in self.solutions and not self.suspect(p["v"]):
                return p["v"]
        return None

    def last_promotion_t(self):
        live = [p for p in self.promotions if not p.get("retracted")]
        return live[-1]["t"] if live else None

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

    def stalled_streak(self):
        """Closed experiments with a declared comparison since the last promotion."""
        live = [p for p in self.promotions if not p.get("retracted")]
        if len(live) <= 1: return []          # draft phase: the draft rule governs, not stagnation
        since = self.last_promotion_t() or ""
        return [e for e in self.experiments.values()
                if e.get("closed") and e.get("compare") and e["closed"] > since]

    def retest_candidates(self):
        live = [p for p in self.promotions if not p.get("retracted")]
        out = []
        for q in self.questions.values():
            v = q["verdicts"][-1] if q["verdicts"] else None
            if not v or v["value"] != "unsupported" or q["axis"] == "tuning": continue
            if any(p["t"] > v["t"] and p.get("axis") not in (None, q["axis"]) for p in live):
                out.append(q["id"])
        return out

    def model_drafts(self):
        return {e["q"] for e in self.experiments.values()
                if e.get("closed") and self.questions[e["q"]]["axis"] == "model"}

    # ---------------- contest ----------------
    def agreement(self, direction: str):
        """Did local and public agree on the direction of each consecutive change?"""
        pts = [(s["t"], self.solutions[s["v"]].get("score"), s.get("public_norm"))
               for s in self.submissions if s.get("public_norm") is not None and s["v"] in self.solutions]
        pts = [p for p in pts if p[1] is not None]
        agree = total = 0
        for (_, l0, p0), (_, l1, p1) in zip(pts, pts[1:]):
            if l1 == l0 or p1 == p0: continue
            total += 1; agree += (l1 < l0) == (p1 < p0)
        return agree, total, len(pts)

    def quota_used(self, window_h: float, count_failed: bool):
        cut = iso(now() - timedelta(hours=window_h))
        return [s for s in self.submissions if s["t"] > cut and (count_failed or not s.get("failed"))]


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
        elif e["type"] == "invalidate":
            st.invalid[e["ref"]] = e
    for e in events:
        e = {**e, **patches.get(e["id"], {})}
        t, ref = e["type"], e.get("ref")
        if t == "assign":
            st.assignments[ref] = {**e, "id": ref}
        elif t == "question":
            st.questions[ref] = {**e, "id": ref, "verdicts": []}
        elif t == "verdict" and e["q"] in st.questions:
            st.questions[e["q"]]["verdicts"].append(e)
        elif t == "experiment":
            st.experiments[ref] = {**e, "id": ref, "runs": [], "closed": None}
        elif t == "run_start":
            st.runs[ref] = {**e, "id": ref, "status": "running"}
            if e["e"] in st.experiments: st.experiments[e["e"]]["runs"].append(ref)
        elif t == "run_end" and ref in st.runs:
            st.runs[ref].update({k: v for k, v in e.items() if k not in ("id", "t", "type", "ref", "env")})
            st.runs[ref]["ended"] = e["t"]
        elif t == "close" and ref in st.experiments:
            st.experiments[ref]["closed"] = e["t"]
        elif t == "solution":
            st.solutions[ref] = {**e, "id": ref, "submissions": [], "public": []}
        elif t == "promote":
            st.promotions.append({**e, "retracted": e["id"] in retracted})
        elif t == "submit":
            s = {**e}; st.submissions.append(s)
            if e["v"] in st.solutions: st.solutions[e["v"]]["submissions"].append(s)
        elif t == "score":
            for s in reversed(st.submissions):
                if s["v"] == e["v"] and s.get("public") is None:
                    s["public"], s["public_norm"] = e["public"], e["public_norm"]; break
        elif t == "note":
            st.notes.append(e)
        elif t == "validity":
            st.validity.append(e)
        elif t == "final":
            st.finals = e["vs"]
        elif t == "selftest":
            st.selftests.append(e)
    return st
