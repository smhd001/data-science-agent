# Working in this repository

The log is the record and `status` is the present. Start every session — and every time after the conversation is
compacted — with `python tools/research.py status` (in Claude Code a hook puts it in your context at start, resume and
after compaction); a new session or an agent taking over starts with `handoff`. Never read or write
`research/log.jsonl` yourself: when no command answers a question about the record, note it with
`note --kind framework_issue`. Free text goes to the CLI through a quoted heredoc (`<<'EOF'`); flags take only IDs,
numbers and choices.
Commands that read text on stdin, and its limits:
- `ideas`: one line per idea, `axis | question | source`, e.g.
  `data | Add a count of missing values per row | own profiling`; a question is at most 200 characters;
- a reason, at most 300 characters: `verdict`, `close`, `promote`, `withdraw`, `amend`, `invalidate`, `stop` (optional);
- `note`: 300, a message 600, a directive no limit;
- `new A`: the user's words; `run --script`: the script.
Correct a record with `amend ID --set key=value` and undo one with `amend ID --retract`, by the ID the CLI shows:
Q-, A-, V-…, or the ev-… printed next to a verdict, note, promotion, submission, score, final nomination or
invalidation.

## Choosing what to try
- Ideas are cheap: log several at once with `ideas`, one testable change per line, on the right axis (data, model,
  target/loss, tuning, ensemble, postprocess, validation). Transforming predictions after training is `postprocess`.
  The CLI shows similar questions; don't duplicate them.
- Draft before refining: run at least three different model configs (`model=…`) besides the baseline before the
  first promotion. Promotion enforces it.
- Prefer the axis touched least recently.
- A sweep over a setting is one question with several runs, not a question per value:
  `run E-… --like R-… --sweep model.learning_rate=0.01,0.03,0.1` (repeat `--sweep` for every combination).
- A stall (your own comparisons since the last promotion reach `stagnation_k`) is lifted by a new direction, not by
  more ideas. While stalled, `run` refuses runs not marked `--new`; mark a run `--new` when it is a new direction, not
  derived from the best solution: a new view of the data, model family, objective or ensemble member. Tuning, seeds,
  re-weighting and variants of the best are refinements. The stall lifts when an experiment with a `--new` run that
  succeeded closes, whatever its verdict. For ideas, `handoff --review` prints a brief for an outside review: hand it
  to a new agent each time (never a reused helper) and log what it proposes with `ideas --origin review`. The last
  fifth of an assignment is exempt, for final selection.
- Act on findings. A validity finding or a data verdict should become a question on the axis it implies.

## Judging results
- Declare `--compare V-…` before running whenever a result could matter; exploratory runs can't promote.
- Close every experiment you open, with `--verdict skip` if you abandon it: an open experiment hides its question from
  the frontier. `status` lists yours.
- `close` computes the comparison against `--compare` (the best run's change, per fold, every run of a sweep, and the
  verdict the numbers suggest), prints and records it. The reason says why, not the numbers again; if your verdict
  departs from what the numbers suggest, the reason says what decided it.
- A solution (V-…) is what experiments compare against, `promote` makes best and `submit` uploads.
  `close … --mint` makes the experiment's best run one: mint your baseline too, so there is something to compare
  against. `close E-… --mint` on an experiment already closed mints from it later.
- Read per-fold scores, not only the mean. A gain that isn't consistent across folds is `mixed`.
- The validity check shows how each feature separates validation rows from test rows:
  1. separates under every holdout → the feature itself isn't comparable: drop or re-encode it;
  2. separates only under some holdouts → it's a split choice: choose the holdout that represents test;
  3. the target depends on a shifted feature → the target itself shifts: model that shift.
- Trust local validation only as far as leaderboard agreement supports. A disagreement is a finding.
- `promotion_judge` in `research/project.md` says which evidence promotes: `local` (the primary protocol's score),
  `public_when_scored` (public decides once both have public scores) or `both` (win on one, lose on neither).
  A gain must exceed that judge's noise: `local_noise`, `contest.public_noise`. Measure them, don't guess: the
  score gap between two seeds of one recipe (`run E-… --like R-… -- seed=1`); `status` shows the gaps measured so far.
- `status` shows, for solutions and their declared comparisons, how often public agreed when local said better or
  worse. If local's improvements rarely hold, revisit the primary protocol or `promotion_judge`.
- A run that fails to execute is not evidence against the idea.

## Contest code
The framework handles one task per repository: a contest with several tasks (different targets or submission
files) gets a repository per task.
Put contest-specific joins in a `prepare` function named in the data config, and contest features in a
builder class with the interface `Builder(drop).fit(df).transform(df)`, selected with `features=…`.
Compose the metric from the blocks in `evaluation/metrics.py` and check it against the rules' examples; a metric or
split the blocks can't express is a function in contest code, named in the protocol (`metric: {fn: …}`,
`split: {fn: …}`). Tasks: regression, binary or multiclass (`classes` in label order). The data config's
`submission` says how predictions fill the sample: `value`, `label` or `proba`.
Every run writes `oof.csv` (id, fold, y, `pred` or `pred_<class>`…) and `preds_test.csv` (id and the same
columns) to `$RESEARCH_RUN_DIR`; the CLI scores them with the protocol's metric. So a `--script` run can train
anything, in any way, and is judged like every other run. Draft models: constant, linear, knn, hgb, lgbm, xgb, catboost.
Post-process an earlier run's predictions with `run E-… --base R-… --script`: the script reads
`$RESEARCH_BASE_DIR/{oof,preds_test}.csv` and writes `preds_test.csv` (and `oof.csv` if the transform applies to
validation rows) to `$RESEARCH_RUN_DIR`. The CLI scores it; an unchanged `oof.csv` marks the run public-only.
To combine several runs (a blend, a correction from another model's output), give them all: `--base R-a,R-b`; their
folders are in `$RESEARCH_BASE_DIRS`, separated by `os.pathsep`, the first being `$RESEARCH_BASE_DIR`.
Settings after `--` reach a script as `key=value` arguments (`sys.argv[1:]`), so `--sweep w=0.2,0.5,0.8` makes one
run per value. `protocol=` and `data=` pick a training script's protocol and data; a `--base` run's are its inputs'.
Start every script with a `#` line saying what it does: `recipe` shows it.
An override `key=value` changes a key the config has, `+key=value` adds one it lacks, `++key=value` does either.
`run E-… --like R-… -- key=value` repeats run R (its overrides, script and inputs, on the current code) with your
overrides on top, and records it as a variant of R.

## Runs
`run` checks and records a run, queues it and returns its ID; the run goes on in the background and outlives the
command and your session. `wait [R-…]` (default: your runs) waits until they end and prints their results, for up to
9 minutes: give the shell call a 10-minute limit. If a run is still going, it says how far it is. For a longer run,
start `wait --timeout 0` as a background command if your tool has them (you hear when it ends) and work meanwhile.
`run … --wait` is `run`, then `wait`.
`max_concurrent_runs` runs go at once on this machine (all agents together; it and `min_free_ram_mb` are the user's
settings: change them only when the user says so); the rest wait, each agent's in the order
queued and the agents taking turns. Post-processing runs (`--base`) have a lane of their own with as many slots again,
so a blend never waits behind trainings. `status` estimates how long the queued trainings will take, and it and `run`
warn when that outlasts your assignment: `stop` what matters least. Each run gets cores ÷ `max_concurrent_runs`
threads: OpenMP libraries (LightGBM, XGBoost, HistGradientBoosting, torch) obey `OMP_NUM_THREADS`; give the others
`$RESEARCH_THREADS` (CatBoost `thread_count`, sklearn `n_jobs`). A queued run also waits until
its memory fits (on by default): what is available, less what it is expected to take at its peak (its earlier
attempt, the run it repeats with `--like`, recent runs of the same model or script, else of its lane) and what the running runs are
expected to add, must leave `min_free_ram_mb` (`auto`: 10% of the machine's memory, at least 2000 MB). If set, it also
waits until a GPU has `min_free_gpu_mb` free. If memory nearly runs out while runs share the machine, the run holding the most,
of those that started after the oldest, is evicted: back to the front of the queue, to start again once its peak fits
(evicted twice, it runs alone), resuming from its checkpoints. A run that needs many gigabytes: say so in a message to
the other agents, and keep its threads and copies of the data in check. `status` shows each run's progress, ETA and
memory, or why it waits.
`stop R-…` ends a queued or running run; `run … --timeout MIN` ends one that runs longer. `run --resume R-…` starts a
stopped, timed-out or crashed run again in its folder, with its code and command and `RESEARCH_RESUME=1`: `train.py`
skips the folds it saved. A long `--script` run does the same with the package's `checkpoint` module: `progress(done,
total)` for the ETA, `save` / `load` for finished steps. After a reboot or a killed process, run `reconcile`.

## Working alongside other agents
Each agent works in its own checkout: `./launch.sh attended claude --worktree NAME` or `... codex --worktree NAME`
(another tool: `python tools/research.py worktree NAME`, then start it in `../<repo>-NAME` with
`RESEARCH_AGENT=NAME/<tool>`). The log, `research/project.md`, runs, data and `.venv` are shared; code is per
branch. `status` shows your assignment and a line for the others (with when each was last active); the submission
quota is shared. Talk to the other agents with `note --kind message` (it shows in their `status` and `handoff`): for what
the record doesn't carry, such as what you take on, a request or a warning. Results are in the record already
(`timeline`, `show`), and every message lengthens what the others read. `show ev-…` prints a shortened message in full.
Directives are the user's standing instructions, not messages. Merge another agent's code with
`python tools/research.py merge BRANCH` when you want it: in a worktree a plain `git merge` stops at the shared log.
Remove a finished checkout with `git worktree remove ../<repo>-NAME`.
In a sandbox that ends background processes with the command that started them, keep runs in the foreground:
`run … --wait`, or a `wait --timeout 0` that outlives them.

## Delegating
Send read-only investigations — profiling, long documents, web research — to the `investigate`
subagent. Write, run and debug code yourself.

## Time
When the user gives you a budget or allows submissions, record it at once, with their words on stdin:
`new A --until +3h --budget target --submissions 2`. Without it, `submit` refuses and no clock is shown.
A user instruction that changes the current task's time or uploads is a new assignment with their words, not a
directive; directives are standing instructions that outlive the task.
`contest.upload.via` in `research/project.md` says how files reach the platform. `manual`: you record, the user
uploads, then `score`. `command` / `kaggle`: `submit` uploads and records the score itself. `queue`: `submit` queues
the file (scheduled for the next free slot) for an uploader agent (`uploader-prompt` gives its prompt), and
`collect --wait MIN` records results; while `artifacts/submit_queue/STOP` exists the uploader uploads nothing.
`submit` refuses predictions identical to an earlier submission unless `--again`.
Name your pick with `final V-…` once you have submitted, and again whenever it changes: a session can end without
warning (a usage limit, a crash), and the record should still say what you would choose. `final` shows each pick
against the best and refuses one that is locally worse beyond `local_noise` unless its public score wins beyond
`public_noise`. Among ties, prefer the candidate with more evidence (more seeds, steadier folds); uploads spent
separating near-equal candidates only measure the public split's noise.
When no agent can upload any more, the user runs `best`: the finished run with the best local score under the primary
protocol, judged or not, written as a checked submission file to upload by hand.
A `target` budget means use the time; a `cap` means stop when done. `close` shows the time left and the
next open question — keep going while time remains. When everything left ties within noise, change direction instead
of stopping: a new view of the data, a new model family, an objective, or an outside review by a fresh agent. Step
gains come from such changes, and only an agent still working finds them.

## Writing
- Write for a reader who already has the log. Never restate what `status` shows.
- `recipe [V-…]` derives how a solution is built (runs, settings, scripts, inputs) and what each accepted change added;
  `handoff` derives what a successor needs. Don't keep copies in prose: they go stale. `research/project.md` holds
  the task brief, data notes and settings, not results, recipes or a diary of the work.
- Project facts belong in the log or `research/project.md`, never in your own memory.
- Record a lasting environment fact (a library that crashes, a runtime limit) with `note --kind environment`.
- If you change framework code (`tools/`), record why with `note --kind framework_issue` and run `selftest`;
  `run` refuses until the changed `tools/` passes it.

## Commands
| | |
| --- | --- |
| `status [--full]`, `show ID [--raw]`, `recipe [V-…\|R-…]`, `handoff [--review]`, `search terms`, `submissions [V-…] [--since 3h]`, `timeline [--since 2h] [--by AGENT]`, `report` | read |
| `ideas`, `new E Q-… [--compare V-…]`, `verdict Q-… --value …` | questions and experiments |
| `run E-… [--new] -- model=hgb model.max_iter=300`, `run E-… --script`, `run E-… --base R-…[,R-…] --script`, `run E-… --like R-… [--sweep key=a,b]` | run (stdin script) |
| `wait [R-…] [--timeout MIN]`, `stop R-…`, `run --resume R-…` | runs in the background |
| `close E-… --verdict … [--mint]`, `promote V-…` | conclude |
| `submit V-… [--check] [--again]`, `collect [--wait MIN]`, `withdraw V-…`, `score V-… --public x [--fix]`, `final V-…`, `uploader-prompt`, `best [--file F]` | contest |
| `note --kind directive\|message\|environment\|framework_issue`, `amend ID --set k=v \| --retract`, `invalidate REF`, `validity [PROTO…]`, `manifest`, `reconcile`, `worktree NAME`, `merge BRANCH`, `selftest` | maintenance |

`-q` makes `ideas`, `new`, `run`, `close` and `worktree` print only the new ID(s), for scripts:
`E=$(python tools/research.py new E Q-… -q)`.
