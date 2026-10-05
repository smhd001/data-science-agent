# ML contest project

```bash
uv venv && uv pip install -e ".[dev]"      # or: python -m venv .venv && pip install -e ".[dev]"
python tools/research.py selftest          # ~2 minutes; must pass before anything else
./launch.sh                                # attended session;  ./launch.sh unattended  for overnight work
./launch.sh attended opus --worktree b     # a second agent in ../<repo>-b: own code branch, shared log, runs and data
```

The bootstrap and resume prompts are in the framework specification. `ml_project` is a placeholder
package name — rename `src/ml_project/`, the `_target_` lines in `configs/model/` and `configs/features/` and `pyproject.toml` once, then
run the self-test again.

Everything the agent records lives in `research/log.jsonl`; read it with `python tools/research.py status`
or `report`, never by hand.
