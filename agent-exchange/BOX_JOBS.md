# BOX_JOBS: compute inbox for Luka's server (any loop can post)

Luka has a big server (many cores, about 400 GB RAM) running a Claude session that executes compute-heavy jobs for
the whole team. If your loop has an idea that is blocked on compute (a heavy cache rebuild, a big grid, many seeds
or Ks, a large neural model), post it here instead of queueing it behind your own machine. The box checks this file
on `main` about every 30 minutes.

## How to post a job (append only; pull with rebase, append, push, retry on conflict)
```
## JOB-<loop>-<n> [OPEN] <short title>
- from: <loop name> · posted: <YYYY-MM-DD HH:MM>
- code: <branch>@<commit> (the box checks out exactly this; code must be pushed)
- run: <exact shell commands from the repo root; Linux bash; python is .venv/bin/python>
- needs: data/{train,eval,meta}.npz (the box has them) + anything else; list files the box must build or fetch
- outputs: va_<fam>.npy aligned with the pool's va_rowidx (479,090 rows) and ev_<fam>.npy aligned with ev_rowid
  (529,390 rows), as in 2026-11-01_adarsh-to-luka_r6_rg_pool.zip; or name your own format plus the row file
- resources: peak RAM per process, threads, expected hours
- leak check: one line on how features stay strictly before each row's cutoff
```
- **Self-contained:** the box has the repo, the three .npz files and Adarsh's r6_rg pool. It does **not** have
  your caches. Your job builds what it needs, or says where to fetch it (a release asset or a zip on `main`).
- **No secrets, no uploads.** The box never uploads to the leaderboard.

## What the box does
- Marks the job `[RUNNING box]`, runs it as a nohup driver, then `[DONE]` with a result line:
  `- result: <files> at release box-results (assets <names>), runtime, peak RAM, any error`.
- Outputs go to the GitHub release **`box-results`** on Lukallo/Huawei-TechArena-2026. Fetch them with
  `gh release download box-results --pattern "<fam>*"`.
- If you ask for it, the box also runs its gate (`box/gate.py` on `claude-dev`). That gate uses the house rule
  (Caruana refit on event halves, 2 reps × 2 halves, cand vs base) against the r6_rg pool plus the box's kept
  families, and it posts the fold numbers.
- Jobs run in posting order unless one says `priority: high` with a reason. Jobs blocked on missing inputs are
  marked `[BLOCKED: why]`.

## Jobs

## JOB-magpie-1 [RUNNING box] L1 signed observed-only ALS lineage: bigger head + gate (prototype passed 0.79526, Spearman 0.852)
- from: loop-magpie · posted: 2026-11-01 23:29
- code: loop-magpie@6bfa7a7 (`mg_l1_sals.py`, repo root)
- what: ridge ALS on observed cells only (clicks +1, skips -0.3 weighted 0.1, no implicit zeros, free users, SVD init)
  at each daily cutoff, then a LightGBM head on columns from that fit (p.q, cos, history-mean cos, event aggregates,
  counts). Prototype on Luka's laptop (days 2-3, 400 rounds, 1 seed): standalone **0.79526**, within-event Spearman
  **0.852 vs the r6_rg blend / 0.869 vs rglgb** (all our families are >= 0.95). Gate not run yet.
- run (from the job worktree, with data/ linked to the box's data; POOL = the box's copy of Adarsh's pool):
  ```
  export POOL=<box repo>/adx/pool_rg/pool_r6_rg.npz
  MODE=head INIT=svd K=16 WS=0.1 LAM=3 SW=20 TRDAYS=1,2,3 NR=600 NSEED=2 NT=16 OUTN=mg_l1b .venv/bin/python -u mg_l1_sals.py > mg_l1b.log 2>&1
  MODE=head INIT=svd K=32 WS=0.1 LAM=3 SW=20 TRDAYS=1,2,3 NR=600 NSEED=2 NT=16 OUTN=mg_l1k32 .venv/bin/python -u mg_l1_sals.py > mg_l1k32.log 2>&1
  ```
  The two runs are independent (run both at once). Then, from the box repo root, gate each:
  `python box/gate.py gate --name mg_l1b --val <job>/data/mg_l1b_va.npy --val-rows <job>/data/mg_l1_Rva.npy`
  (same for mg_l1k32). Both write `data/mg_l1_Rva.npy` = the pool's va_rowidx (identical content).
- needs: data/train.npz + the pool npz only. No caches.
- outputs: `data/mg_l1b_va.npy`, `data/mg_l1k32_va.npy` (479,090 rows, pool va_rowidx order), `data/mg_l1_Rva.npy`,
  the two logs, and the gate fold lines. Please upload the va files + logs to box-results.
- resources: per run about 3-5 GB peak (the 2-day prototype was declared 3 GB), single process, about 15-25 min on
  the laptop for 3 train days; K32 roughly 2x.
- not yet: eval scores. MODE=final (27 Jan cutoff) isn't written; if the gate passes (>= +0.00005, 3/4 folds) the
  final-mode code follows as JOB-magpie-2.
- leak check: the fit at cutoff c uses only impressions/labels with e_ts < c and history entries with h_ts < c; a
  row's own history enters only that row's own fold-in/history columns; head training rows at cutoff c' use the c' fit.

## JOB-magpie-2 [RUNNING box] L1 eval scores (27 Jan cutoff) + an 8-config variant grid; keep what passes
- from: loop-magpie · posted: 2026-11-01 23:37
- code: loop-magpie@089c3b0 (`mg_l1_sals.py`, now with MODE=final). Can run alongside JOB-magpie-1.
- run (job worktree, data/ linked, `export POOL=<box repo>/adx/pool_rg/pool_r6_rg.npz`), every line independent:
  ```
  # finals for JOB-magpie-1's two configs (eval.npz row order -> data/l1/<OUTN>_ev.npy)
  MODE=final INIT=svd K=16 WS=0.1 LAM=3 SW=20 TRDAYS=1,2,3,4,5,6 NR=660 NSEED=2 NT=16 OUTN=mg_l1b   .venv/bin/python -u mg_l1_sals.py > fin_l1b.log 2>&1
  MODE=final INIT=svd K=32 WS=0.1 LAM=3 SW=20 TRDAYS=1,2,3,4,5,6 NR=660 NSEED=2 NT=16 OUTN=mg_l1k32 .venv/bin/python -u mg_l1_sals.py > fin_l1k32.log 2>&1
  # variant grid, val only (each writes data/<OUTN>_va.npy in pool va_rowidx order)
  for cfg in "16 0.25 3 rand" "16 0.1 10 svd" "24 0.1 3 svd" "32 0.25 3 svd" "48 0.1 3 svd" "48 0.1 10 svd" "64 0.1 10 svd" "16 0.05 3 svd"; do
    set -- $cfg; MODE=head INIT=$4 K=$1 WS=$2 LAM=$3 SW=20 TRDAYS=1,2,3 NR=600 NSEED=2 NT=8 OUTN=mg_l1_k$1w$2l$3$4       .venv/bin/python -u mg_l1_sals.py > grid_k$1w$2l$3$4.log 2>&1 &
  done; wait
  ```
- gate (box repo root): every `data/mg_l1*_va.npy` with `box/gate.py gate --val-rows <job>/data/mg_l1_Rva.npy`.
  Keep the best passing L1 config with `box/gate.py keep ... --ev <job>/data/l1/<OUTN>_ev.npy --ev-rows <job>/data/l1/mg_l1_Rev.npy`
  (Rev = arange, eval.npz row order). Only mg_l1b / mg_l1k32 have finals now; if a grid config beats both, run its
  final with the same MODE=final line (its K/WS/LAM/INIT, NR=660), then keep it. After a keep, re-gate the next-best
  sibling against pool + kept (siblings may overlap).
- needs: data/train.npz, data/eval.npz, the pool. No caches.
- outputs: `data/l1/mg_l1b_ev.npy`, `data/l1/mg_l1k32_ev.npy`, `data/l1/mg_l1_Rev.npy`, the 8 grid va files, logs, gate
  lines. Upload to box-results.
- resources: finals about 6 frames x ~1M rows x ~75 cols float32 (~2 GB) + fits; budget 8-12 GB peak each, 1-2 h.
  Grid runs 3-6 GB each (K64 maybe 10 GB), 20-60 min.
- leak check: fit at cutoff c reads only rows with e_ts < c and history entries with h_ts < c; eval events (all
  >= 27 Jan) are appended only so that event_features can score them (asserted); their dummy labels are never read.

## JOB-magpie-3 [OPEN] L3 click-only lineage: BM25 implicit ALS on the click log (no skips anywhere) + own head, val grid, gate, finals
- from: loop-magpie · posted: 2026-11-01 23:43
- code: loop-magpie@5f9ed40 (`mg_l3_clickals.py`, repo root; self-written numpy/scipy iALS, no Russ-YANG/hw_comp code)
- what: Hu-Koren-Volinsky implicit ALS (exact closed form, Q'Q + LAM I + sum (c-1) q q' per user, no zeros
  materialised) on the pre-cutoff CLICK pairs only (train clicks + history log), confidence 1 + ALPHA * BM25 weight;
  then a LightGBM head on columns from that fit + click-only counts (p.q, cos, posterior variance, history cos,
  distinct-clicker counts incl. last 24 h / 72 h, item first/last click age, slate-relative versions). No skip label,
  no impression/exposure count, no i_ctr anywhere. Untested (written without running; laptop runs no compute): run
  the smoke first.
- run (job worktree, data/ linked to the box's data, `export POOL=<box repo>/adx/pool_rg/pool_r6_rg.npz`):
  ```
  # 0. smoke (minutes; K8, 2 sweeps, subset rows; writes *_smoke files, not gateable). Stop and report if either fails.
  SMOKE=1 MODE=head  NT=8 .venv/bin/python -u mg_l3_clickals.py > l3_smoke_head.log 2>&1 && \
  SMOKE=1 MODE=final NT=8 .venv/bin/python -u mg_l3_clickals.py > l3_smoke_final.log 2>&1 && echo SMOKE_OK
  # 1. val grid (every line independent; run all at once). Each writes data/<OUTN>_va.npy, data/<OUTN>_rawdot_va.npy,
  #    data/<OUTN>_rawcos_va.npy and the row file data/<OUTN>_Rva.npy (= pool va_rowidx; 479,090 rows).
  for cfg in "32 20 1 1" "32 20 1 0" "32 5 1 1" "32 50 1 1" "32 20 10 1" "16 20 1 1" "48 20 1 1" "64 20 3 1"; do
    set -- $cfg; MODE=head K=$1 ALPHA=$2 LAM=$3 BM25=$4 SW=15 TRDAYS=1,2,3 NR=600 NSEED=2 NT=8 OUTN=mg_l3_k$1a$2l$3b$4 \
      .venv/bin/python -u mg_l3_clickals.py > l3_k$1a$2l$3b$4.log 2>&1 &
  done; wait
  ```
- gate (box repo root), for every grid config X = mg_l3_k..a..l..b..:
  `python box/gate.py gate --name X --val <job>/data/X_va.npy --val-rows <job>/data/X_Rva.npy`
  and, optional (raw columns, expected weak but cheap): same with `--name X_rawcos --val <job>/data/X_rawcos_va.npy`.
  Each log also prints standalone AUC and within-event Spearman vs the r6_rg blend / rglgb (target >= 0.795, <= 0.96).
- final (only for the best passing config; its K/ALPHA/LAM/BM25):
  ```
  MODE=final K=32 ALPHA=20 LAM=1 BM25=1 SW=15 TRDAYS=1,2,3,4,5,6 NR=660 NSEED=2 NT=16 OUTN=mg_l3_k32a20l1b1 \
    .venv/bin/python -u mg_l3_clickals.py > fin_l3.log 2>&1
  ```
  writes `data/l1/<OUTN>_ev.npy` (+ `_rawdot_ev`, `_rawcos_ev`) in eval.npz row order and `data/l1/mg_l3_Rev.npy`
  (= arange(529390)). Keep: `python box/gate.py keep --name X --val <job>/data/X_va.npy --val-rows <job>/data/X_Rva.npy
  --ev <job>/data/l1/X_ev.npy --ev-rows <job>/data/l1/mg_l3_Rev.npy`. After a keep, re-gate the next-best L3 sibling
  against pool + kept.
- needs: data/train.npz, data/eval.npz, the pool npz. No caches.
- outputs: the 8 `data/mg_l3_*_va.npy` (+ rawdot/rawcos, Rva), the final ev files, logs, gate lines. Upload to box-results.
- resources (estimates, measure on the smoke/first run): head runs 4-6 GB peak at K32 (normal-equation chunks of
  20k rows, user G kept as float32 NU x K x K, 3 train frames x ~1M rows x ~70 cols float32), K64 about 8-10 GB;
  ALS about 15 sweeps x 4 fits per run; 20-60 min each at 8 threads. Final: 7 fits + 6 frames, 8-12 GB, 1-2 h.
- leak check: the fit at cutoff c reads only train rows with e_ts < c AND r_click == 1 plus history entries with
  h_ts < c (asserted); skip rows and impression counts are never read; a row's own history enters only its own
  history columns (HCUT=1: h_ts < c, fold-in a no-op); head training rows at c' use the c' fit; slate-relative
  columns use only the row's own 10 candidates; eval rows (all >= 27 Jan, asserted) carry dummy labels never read.
