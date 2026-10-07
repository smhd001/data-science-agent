"""Kaggle upload adapter: upload one file, wait for its public score, print a result JSON as the last line.

    python tools/uploaders/kaggle.py FILE --competition SLUG --message TEXT [--wait-minutes 30]

It follows the contract of any `contest.upload.command` adapter: exit 0 with
{"status": "scored" | "uploaded", "public": ..., "uploaded_at": ...}, or exit 1 with {"status": "failed", "message": ...}.
Needs the `kaggle` CLI, authenticated (~/.kaggle/kaggle.json, or KAGGLE_USERNAME and KAGGLE_KEY). Code competitions,
where a notebook is submitted instead of a file, are not covered.
"""
import argparse, csv, io, json, subprocess, sys, time
from datetime import datetime, timezone

def utc(s: str | None) -> str:
    try: t = datetime.fromisoformat(str(s).replace(" ", "T").replace("Z", "+00:00"))
    except (TypeError, ValueError): t = datetime.now(timezone.utc)
    return (t if t.tzinfo else t.replace(tzinfo=timezone.utc)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def report(result: dict, code: int):
    print(json.dumps(result)); sys.exit(code)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("file"); ap.add_argument("--competition", required=True)
    ap.add_argument("--message", required=True); ap.add_argument("--wait-minutes", type=float, default=30)
    a = ap.parse_args(); started = utc(None)
    r = subprocess.run(["kaggle", "competitions", "submit", "-c", a.competition, "-f", a.file, "-m", a.message],
                       capture_output=True, text=True)
    if r.returncode: report({"status": "failed", "message": (r.stderr or r.stdout).strip()[-300:]}, 1)
    deadline = time.time() + 60 * a.wait_minutes
    while True:                      # the submission is found by its message, which the CLI makes unique
        s = subprocess.run(["kaggle", "competitions", "submissions", "-c", a.competition, "--csv"], capture_output=True, text=True)
        rows = list(csv.DictReader(io.StringIO(s.stdout))) if s.returncode == 0 else []
        row = next((x for x in rows if x.get("description") == a.message), None)
        if row:
            status, public = (row.get("status") or "").lower(), row.get("publicScore")
            if "error" in status: report({"status": "failed", "uploaded_at": utc(row.get("date")),
                                          "message": row.get("errorDescription") or status}, 1)
            if public not in (None, "", "None"): report({"status": "scored", "public": float(public), "uploaded_at": utc(row.get("date"))}, 0)
        if time.time() > deadline: report({"status": "uploaded", "uploaded_at": started, "message": "no public score yet"}, 0)
        time.sleep(15)

if __name__ == "__main__":
    main()
