# Learning curve on round 1: does more training history raise within-slate AUC? (shared brief, 2 agents)

Coordinator: Mithil's session. Question from Mithil: "if we increase the training data, which gives the best AUC?"
Measured as a LEARNING CURVE: the test set is FIXED, only the amount of training history before it changes, so every
AUC in a column is on the same slates and differences are paired. (Shrinking the test set instead would compare
different, later slates with different noise: not done.)

## Data and machine
- `/home/user/Huawei-TechArena-2026/data/round-1/phase-2-round-1-input/` (read-only): 99,998 slates (nearly all 3
  items) on 6-8 Jan 2025 UTC, 5,000 users x 20 events, click rate 0.39 / 0.21 / 0.15 by day.
- Load with `phase2/offer/catboost_run.py`'s `load(data_dir)` -> `offer.Rows` (dense ids); `slates(rows)`,
  `slate_auc(...)`, `rows_from_long(...)` live there too. Lane A = `phase2/offer/offer.py` `OfferModel`.
- 4 cores / 15 GB shared by 2 agents: at most 2 threads per job (`export OMP_NUM_THREADS=2 N_THREADS=2`), each job
  under 4 GB and 15 min, about 45 min of total work.

## Design (both agents use exactly this)
- Event order: sort events by timestamp (stable). Two FIXED test sets:
  - **T1** = the last 10 % of events by time (cut = timestamp of the event at index int(0.9 n)).
  - **T2** = all of 8 Jan (cut = 1736294400 = 2025-01-08 00:00 UTC).
- Training pool for a test set = every event strictly before its cut. Training WINDOW = the most recent fraction
  f of the pool's events, f in {0.25, 0.50, 0.75, 1.00} (a trailing window ending at the cut; window start = the
  timestamp of the event at index int((1 - f) * n_pool) of the pool). Report each window's start time, number of
  events and days spanned.
- The model / estimator sees ONLY the window's events (fit with t_end = cut). Test histories: built from the window
  only (`offer.logs_from_rows(train_window, None)`), i.e. nothing from inside the test period, as at serving.
- Metric: within-slate AUC on the test set's one-click slates (ties count 1/2) and slate_acc (argmax == clicked,
  random tie-break, fixed seed). The SAME test slates for every f and every estimator. SE of each difference:
  1,000-resample bootstrap over users of the paired per-slate difference.
- Report per test set: a table f -> AUC ± SE (per-slate SE) and slate_acc; the paired difference of every f vs
  f = 1.00 with its bootstrap SE and z; which f is best and whether it is distinguishable (|z| >= 2) from 1.00.

## Hard rules
- Write ONLY in your own folder (given in your prompt). No git writes, no GitHub, no VM, no submissions, no other
  teams' code. Never edit files outside your folder. Leak-free: nothing at or after the cut enters a fit.
- If a tool call is blocked, stop and report. Don't kill processes you didn't start.
- Numbers with SEs, not adjectives. Final report <= 15 lines.
