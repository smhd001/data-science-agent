---
contest:
  started_at: null          # "2026-09-22T00:00:00Z"
  deadline: null
  uploads_per_window: null  # the platform's upload limit for the whole team, from its rules: e.g. 5 per quota_window_hours.
                            # Not what you were given: your own allowance is your assignment's --submissions
  quota_window_hours: 24
  failed_submissions_count: false
  final_selection_count: 1  # how many solutions `final` may nominate
  public_noise: null        # public gap between two seeds of one recipe; needed before public scores can decide a promotion
  upload:                   # how `submit` reaches the platform
    via: manual             # manual (you upload, then `score`) | command | kaggle | queue (a browser or remote agent)
    command: null           # command: e.g. "python my_upload.py {file}", printing a result JSON as its last line
    competition: null       # kaggle: the competition slug (needs the kaggle CLI, authenticated)
    url: null               # queue: the platform's submission page, for `uploader-prompt`
  external_data_allowed: false
  pretrained_allowed: true
max_concurrent_runs: 2     # runs at once on this machine, all agents together; `run` queues the rest. Each run gets
                           # every core, shared when runs overlap; memory is guarded by min_free_ram_mb
min_free_ram_mb: auto      # RAM guard: a queued run starts only if this much memory remains after its expected peak;
                           # under half of it, a newer run is evicted. auto: 10% of this machine's memory, at least
                           # 2000; 0: off
min_free_gpu_mb: null      # GPU guard (opt-in): a queued run starts only when a GPU has this much free memory
stagnation_k: 6
promotion_judge: null      # local | public_when_scored | both. Decide at bootstrap: is the public leaderboard large and
                           # representative of the private one, and are submissions plentiful? promote refuses until set
primary_protocol: proto-001   # the protocol whose score judges local promotions; other protocols are diagnostics
local_noise: 0             # a local gain must exceed this (seed or fold noise of the primary protocol)
---
# Task brief

# Data notes
