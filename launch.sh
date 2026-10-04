#!/usr/bin/env bash
# Start Claude Code for this project.   usage: ./launch.sh [attended|unattended] [model]
#   attended   (default) your normal permission mode — you're there when it asks
#   unattended dontAsk: anything not on the allowlist is refused at once instead of waiting all night
set -euo pipefail
mode=${1:-attended}; model=${2:-sonnet}
export ENABLE_CLAUDEAI_MCP_SERVERS=false        # account connectors otherwise load into every turn
args=(--model "$model")
[ "$mode" = unattended ] && args+=(--permission-mode dontAsk)
exec claude "${args[@]}"
