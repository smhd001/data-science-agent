#!/usr/bin/env bash
# Start Claude Code for this project.   usage: ./launch.sh [attended|unattended] [model] [--worktree NAME]
#   attended   (default) your normal permission mode — you're there when it asks
#   unattended dontAsk: anything not on the allowlist is refused at once instead of waiting all night
#   --worktree NAME   a parallel agent: its own code branch in ../<repo>-NAME, sharing this checkout's log, runs and data
set -euo pipefail
cd "$(dirname "$0")"
pos=(); wt=""
while [ $# -gt 0 ]; do case "$1" in --worktree) wt="$2"; shift 2;; *) pos+=("$1"); shift;; esac; done
mode=${pos[0]:-attended}; model=${pos[1]:-opus}         # subagents use Sonnet (.claude/settings.json)
if [ -n "$wt" ]; then
  py=.venv/bin/python; [ -x "$py" ] || py=python3
  dir=$("$py" tools/research.py worktree "$wt" --quiet) || { echo "$dir"; exit 1; }
  cd "$dir"
fi
export ENABLE_CLAUDEAI_MCP_SERVERS=false        # account connectors otherwise load into every turn
args=(--model "$model")
[ "$mode" = unattended ] && args+=(--permission-mode dontAsk)
exec claude "${args[@]}"
