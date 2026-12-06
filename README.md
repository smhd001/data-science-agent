# ML Contest Template

`ml-contest-template/` is the main project in this repository. It is an agent harness for data scientists solving data science competitions by working with an AI agent. The harness gives the agent a structured workflow for exploring ideas, running experiments, comparing results, and preparing submissions, while keeping an auditable record of the work.

The template is designed for one contest task per project. Customize the data, features, model, and evaluation configuration for a contest, then work with an agent through the research CLI and launcher.

## Getting started

From this directory, create an environment and install the project:

```bash
uv venv
uv pip install -e .
```

Or, with `venv` and `pip`:

```bash
python -m venv .venv
pip install -e .
```

Run the framework self-test before starting work:

```bash
python tools/research.py selftest
```

Start an interactive agent session:

```bash
./launch.sh
```

The launcher defaults to an attended Claude Code session. It also supports Codex and unattended runs; for example:

```bash
./launch.sh attended codex
./launch.sh unattended claude --prompt task.txt
```

See `./launch.sh` for the available options, including running a second agent in a separate worktree.

## Working on a contest

1. Set the contest brief, rules, data notes, and evaluation settings in `research/project.md` and `configs/`.
2. Add contest-specific data preparation and features where needed.
3. Start the agent and use `python tools/research.py status` to see the current research state.
4. Record ideas, run experiments, compare candidates, and promote or submit a solution with the research CLI.

The template includes configurable data loading, feature building, model training, validation protocols, metrics, and submission handling. The starter model and feature configurations are in `configs/`; the implementation is under `src/ml_project/`. `ml_project` is a placeholder package name—if you rename it, update the corresponding config targets and `pyproject.toml`, then rerun the self-test.

Research events are recorded in `research/log.jsonl`. Treat the CLI as the interface to that record: use commands such as `status`, `report`, and `handoff` rather than editing the log by hand. See `AGENTS.md` for the detailed working conventions.

## Working with the agent

Treat each contest task as a distinct assignment. At the start, capture the user's task and any stated time or submission limits with the research CLI; do not invent a budget or submission allowance. If the assignment changes, record the new instructions as a new assignment.

At the start of each session, and after a handoff or context compaction, check `status` before acting. Use `handoff` when another agent needs to take over. Explore testable ideas, run and compare experiments, and close each experiment with its outcome. Promote or submit only according to the contest rules and the evidence recorded for the assignment. Keep the research log as the source of truth; do not edit it by hand.

## Benchmarking

Benchmarking is important for measuring how well the harness supports contest work and for making improvements based on evidence. I plan to add a reproducible benchmark suite and results here as soon as I have time to do it properly.
