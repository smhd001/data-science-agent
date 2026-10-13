#!/usr/bin/env bash
# Start an agent on this project.   usage: ./launch.sh [attended|unattended] [claude|codex] [model] [--worktree NAME]
#   attended   (default) the agent asks before anything its permissions don't cover; you're there to answer
#   unattended nothing waits for you: Claude refuses what isn't on the allowlist (dontAsk); Codex never asks
#   claude     (default) Claude Code with .claude/settings.json passed explicitly, so its permissions, hooks and
#              compaction apply even before you've trusted the folder; default model opus (subagents Sonnet)
#   codex      Codex without its OS sandbox for now: the sandbox keeps .git read-only (no commits, so `run` refuses
#              changed code) and its own process table (runs end with the command); default model from its config
#   --worktree NAME   a parallel agent: its own code branch in ../<repo>-NAME, sharing this checkout's log,
#                     project.md, runs and data
# Each agent is told who it is (RESEARCH_AGENT=<checkout>/<agent>): the record tags its events with it.
set -euo pipefail
cd "$(dirname "$0")"
pos=(); wt=""; mode=attended; tool=claude; model=""
while [ $# -gt 0 ]; do case "$1" in --worktree) wt="$2"; shift 2;; *) pos+=("$1"); shift;; esac; done
for x in "${pos[@]+"${pos[@]}"}"; do case "$x" in attended|unattended) mode=$x;; claude|codex) tool=$x;; *) model=$x;; esac; done
if [ -n "$wt" ]; then
  py=.venv/bin/python; [ -x "$py" ] || py=python3
  dir=$("$py" tools/research.py worktree "$wt" --quiet) || { echo "$dir"; exit 1; }
  cd "$dir"
fi
export RESEARCH_AGENT="${wt:-main}/$tool"
[ -d .venv/bin ] && export PATH="$PWD/.venv/bin:$PATH"     # `python` is the project's environment
if [ "$tool" = codex ]; then
  args=(--sandbox danger-full-access --ask-for-approval "$([ "$mode" = unattended ] && echo never || echo on-request)")
  [ -n "$model" ] && args+=(--model "$model")
  exec codex "${args[@]}"
fi
export ENABLE_CLAUDEAI_MCP_SERVERS=false        # account connectors otherwise load into every turn
args=(--settings "$PWD/.claude/settings.json" --model "${model:-opus}")
[ "$mode" = unattended ] && args+=(--permission-mode dontAsk)
exec claude "${args[@]}"
