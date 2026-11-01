
## JOB-magpie-L3 [OPEN] L3 click-only lineage: BM25 implicit ALS on the click log (no skips anywhere) + own head, val grid, gate, finals
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- code: loop-magpie@<COMMIT> (`mg_l3_clickals.py`, repo root; self-written numpy/scipy iALS, no Russ-YANG/hw_comp code)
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

## JOB-magpie-L2 [OPEN] L2: exact-likelihood MNL refinement of L1 (11-way slate softmax + per-user no-click, Laplace variance) + head, gate, finals
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- code: loop-magpie@<COMMIT> (`mg_l2_mnl_box.py`, repo root; self-contained copy of L1's fit, does not import mg_l1_sals.py)
- what: at every cutoff c, L1's signed-ALS fit (as JOB-magpie-1: SVD init, K16, WS 0.1, LAM 3, 20 sweeps), then an Adam
  refinement (torch CPU) of (P, Q) under the generator's likelihood: 11-way softmax over every pre-cutoff slate (10 shown
  items + a per-user no-click utility c_u, item bias, one global repeat-bonus coefficient), sampled softmax (9 uniform
  negatives) on pre-cutoff history clicks, L2 tied to the ALS warm start. Laplace diagonal variances -> variance / UCB /
  expected-probability columns; LightGBM head as L1. COLS=l2: refined-factor columns + history/count context from the
  refined item vectors; COLS=both: L1's full column set + the refined-factor columns. Laptop prototype (raw only, no
  head, 6-8 epochs): raw p.q+b 0.7660 vs L1 raw dot 0.7544, within Spearman 0.89 vs L1 raw / 0.78 vs blend. Untested
  as a whole (written without running; laptop runs no compute): run the smoke first.
- run (job worktree, data/ linked to the box's data, `export POOL=<box repo>/adx/pool_rg/pool_r6_rg.npz`):
  ```
  # 0. smoke (minutes each; 2,000 users, 2 ALS sweeps, 1 epoch, 20 rounds, 1 train day; writes *_smoke files with NaN
  #    outside the subset, not gateable). Stop and report if either fails.
  SMOKE=1 MODE=head  COLS=l2   NT=16 .venv/bin/python -u mg_l2_mnl_box.py > l2_smoke_head.log 2>&1 && \
  SMOKE=1 MODE=final COLS=both NT=16 .venv/bin/python -u mg_l2_mnl_box.py > l2_smoke_final.log 2>&1 && echo SMOKE_OK
  # 1. val runs (independent; run all at once). Each writes data/<OUTN>_va.npy (head), data/<OUTN>_raw_va.npy
  #    (raw l2_lp11 = log 11-way click prob) and data/mg_l2_Rva.npy (= pool va_rowidx, identical content across runs).
  MODE=head COLS=l2               TRDAYS=1,2,3 NR=600 NSEED=2 NT=16 OUTN=mg_l2a   .venv/bin/python -u mg_l2_mnl_box.py > l2a.log 2>&1 &
  MODE=head COLS=both             TRDAYS=1,2,3 NR=600 NSEED=2 NT=16 OUTN=mg_l2b   .venv/bin/python -u mg_l2_mnl_box.py > l2b.log 2>&1 &
  MODE=head COLS=l2 GAM=1 EP=10   TRDAYS=1,2,3 NR=600 NSEED=2 NT=16 OUTN=mg_l2c   .venv/bin/python -u mg_l2_mnl_box.py > l2c.log 2>&1 &
  MODE=head COLS=l2 K=32          TRDAYS=1,2,3 NR=600 NSEED=2 NT=16 OUTN=mg_l2k32 .venv/bin/python -u mg_l2_mnl_box.py > l2k32.log 2>&1 &
  wait
  ```
- gate (box repo root), head and raw for X in mg_l2a, mg_l2b, mg_l2c, mg_l2k32:
  `python box/gate.py gate --name X --val <job>/data/X_va.npy --val-rows <job>/data/mg_l2_Rva.npy`
  `python box/gate.py gate --name X_raw --val <job>/data/X_raw_va.npy --val-rows <job>/data/mg_l2_Rva.npy`
  If an L1 family is already kept, gate against pool + kept (mg_l2b carries L1's columns and will overlap it).
  Each head log also prints, per refinement epoch and per l2_ column, standalone AUC, within-AUC and within Spearman vs
  the r6_rg blend / rglgb / L1 raw (prototype pass: head >= 0.795 and Spearman vs blend <= 0.96).
- final (only for configs whose gate passes, >= +0.00005 with >= 3/4 folds; same env as its val line):
  ```
  MODE=final COLS=l2             TRDAYS=1,2,3,4,5,6 NR=660 NSEED=2 NT=16 OUTN=mg_l2a   .venv/bin/python -u mg_l2_mnl_box.py > fin_l2a.log 2>&1
  MODE=final COLS=both           TRDAYS=1,2,3,4,5,6 NR=660 NSEED=2 NT=16 OUTN=mg_l2b   .venv/bin/python -u mg_l2_mnl_box.py > fin_l2b.log 2>&1
  MODE=final COLS=l2 GAM=1 EP=10 TRDAYS=1,2,3,4,5,6 NR=660 NSEED=2 NT=16 OUTN=mg_l2c   .venv/bin/python -u mg_l2_mnl_box.py > fin_l2c.log 2>&1
  MODE=final COLS=l2 K=32        TRDAYS=1,2,3,4,5,6 NR=660 NSEED=2 NT=16 OUTN=mg_l2k32 .venv/bin/python -u mg_l2_mnl_box.py > fin_l2k32.log 2>&1
  ```
  writes `data/l1/<OUTN>_ev.npy` (head) and `data/l1/<OUTN>_raw_ev.npy` in eval.npz row order and `data/l1/mg_l2_Rev.npy`
  (= arange(529390)). Keep: `python box/gate.py keep --name X --val <job>/data/X_va.npy --val-rows <job>/data/mg_l2_Rva.npy
  --ev <job>/data/l1/X_ev.npy --ev-rows <job>/data/l1/mg_l2_Rev.npy` (for a raw keep use the _raw_ files). After a keep,
  re-gate the next-best L2 sibling against pool + kept.
- needs: data/train.npz, data/eval.npz, the pool npz. No caches.
- outputs: `data/mg_l2{a,b,c,k32}_va.npy` + `_raw_va.npy`, `data/mg_l2_Rva.npy`, the final ev files, logs, gate lines.
  Upload to box-results.
- resources (estimates, measure on the smoke/first run): head runs 5-7 GB peak at K16 (L1 fit 3-5 GB, torch refinement
  < 1.5 GB, 3 frames x ~1M rows x ~45 cols (COLS=l2) / ~110 cols (both) float32); K32 about 2x fit time and 8-10 GB;
  4 cutoffs x (20 ALS sweeps + 7-10 epochs + Laplace pass), 30-90 min each at 16 threads. Final: 7 cutoffs, 6 frames,
  8-12 GB, 1-2 h. Smoke: < 3 GB, < 10 min each.
- leak check: the ALS fit and the MNL refinement at cutoff c read only slates (impressions + labels) with e_ts < c and
  history entries with h_ts < c; a scored row adds only its own 10-item slate and its own history with h_ts < c (HCUT=1;
  rep flag from that history); head training rows at c' use the c' fit/refinement; eval events (all >= 27 Jan,
  asserted) are appended only to be scored, their dummy labels never enter a fit or a frame (asserted).
