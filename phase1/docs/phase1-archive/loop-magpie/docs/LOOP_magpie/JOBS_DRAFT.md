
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

## JOB-magpie-L8 [OPEN] L8 pairwise-difference factorisation (p_u.(q_click - q_skip) + b_j - b_i = 1 on within-slate pairs) + own head, val grid, gate, finals
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- code: loop-magpie@<COMMIT> (`mg_l8_pairfac.py`, repo root; self-written numpy/scipy, self-contained copy of L1's
  signed ALS as the init, does not import mg_l1_sals.py)
- what: at every cutoff c, squared loss on every pre-cutoff within-slate (clicked j, skipped i) pair:
  p_u.(q_j - q_i) + (b_j - b_i) = 1 (Bradley-Terry / RankSVM-style factorisation; no absolute targets on slates, so
  the per-user no-click level and slate-level noise difference away), plus pre-cutoff history-log clicks as weak
  absolute rows p_u.q_i + b_i = 1 at weight WH (NOCLK=1 arm: no-click slate items at -0.1, weight 0.05). Exact
  closed-form user step; damped Jacobi item step (each item a closed ridge solve against its partners' current
  vectors). 25 sweeps from L1's Q (INIT=l1: SVD + 10 signed-ALS sweeps; INIT=rand arm). Then a LightGBM head on columns
  from that fit as L1 (dot, dot+bias, cos, posterior variance, UCB, margin vs best other slate item, history cos,
  counts incl. pair win fraction, slate-relative versions). Untested (written without running; laptop runs no
  compute): run the smoke first. Each head log prints the objective, pair accuracy and Jacobi damping per sweep, and
  the raw dot+bias on the pool rows (AUC, within-AUC, within Spearman vs blend / rglgb) at init and every 5 sweeps.
- run (job worktree, data/ linked to the box's data, `export POOL=<box repo>/adx/pool_rg/pool_r6_rg.npz`):
  ```
  # 0. smoke (minutes; K8, 2 sweeps, 2 L1-init sweeps, subset rows, 20 rounds; writes *_smoke files, not gateable).
  #    Stop and report if either fails.
  SMOKE=1 MODE=head  NT=8 .venv/bin/python -u mg_l8_pairfac.py > l8_smoke_head.log 2>&1 && \
  SMOKE=1 MODE=final NT=8 .venv/bin/python -u mg_l8_pairfac.py > l8_smoke_final.log 2>&1 && echo SMOKE_OK
  # 1. val grid (every line independent; run all at once). Each writes data/<OUTN>_va.npy (head), data/<OUTN>_raw_va.npy
  #    (raw p.q + b) and the row file data/<OUTN>_Rva.npy (= pool va_rowidx; 479,090 rows). cfg = K LAM WH NOCLK INIT
  for cfg in "16 3 0.5 0 l1" "32 3 0.5 0 l1" "16 10 0.5 0 l1" "16 3 0.2 0 l1" "16 3 1 0 l1" "16 3 0.5 1 l1" "16 3 0.5 0 rand" "32 10 0.5 1 l1"; do
    set -- $cfg; MODE=head K=$1 LAM=$2 WH=$3 NOCLK=$4 INIT=$5 SW=25 TRDAYS=1,2,3 NR=600 NSEED=2 NT=8 OUTN=mg_l8_k$1l$2h$3n$4$5 \
      .venv/bin/python -u mg_l8_pairfac.py > l8_k$1l$2h$3n$4$5.log 2>&1 &
  done; wait
  ```
  If a log shows the damping climbing to 0.9 and the objective still rising, rerun that line with DAMP=0.7 (and
  report it).
- gate (box repo root), for every grid config X = mg_l8_k..l..h..n..:
  `python box/gate.py gate --name X --val <job>/data/X_va.npy --val-rows <job>/data/X_Rva.npy`
  and, optional (raw column, cheap): `python box/gate.py gate --name X_raw --val <job>/data/X_raw_va.npy --val-rows <job>/data/X_Rva.npy`.
  If an L1 family is already kept, gate against pool + kept. Prototype pass: head >= 0.795 and Spearman vs blend
  <= 0.96, or held-out >= +0.00005 with >= 3/4 folds.
- final (only for configs whose gate passes; same K/LAM/WH/NOCLK/INIT as its val line), e.g.:
  ```
  MODE=final K=16 LAM=3 WH=0.5 NOCLK=0 INIT=l1 SW=25 TRDAYS=1,2,3,4,5,6 NR=660 NSEED=2 NT=16 OUTN=mg_l8_k16l3h0.5n0l1 \
    .venv/bin/python -u mg_l8_pairfac.py > fin_l8_k16l3h0.5n0l1.log 2>&1
  ```
  writes `data/l1/<OUTN>_ev.npy` (head) and `data/l1/<OUTN>_raw_ev.npy` in eval.npz row order and
  `data/l1/mg_l8_Rev.npy` (= arange(529390)).
- keep: `python box/gate.py keep --name X --val <job>/data/X_va.npy --val-rows <job>/data/X_Rva.npy
  --ev <job>/data/l1/X_ev.npy --ev-rows <job>/data/l1/mg_l8_Rev.npy`. After a keep, re-gate the next-best L8 sibling
  against pool + kept.
- needs: data/train.npz, data/eval.npz, the pool npz. No caches.
- outputs: the 8 `data/mg_l8_*_va.npy` (+ `_raw_va.npy`, `_Rva.npy`), the final ev files, logs, gate lines. Upload to
  box-results.
- resources (estimates, measure on the smoke/first run): per fit about 2.3M pairs at day 4 (more at 27 Jan); pair
  outer products chunked to <= ~320 MB; user/item normal matrices NU x K x K float64 (K32: ~450 MB each); head runs
  4-7 GB peak at K16, 8-12 GB at K32. One sweep about 2x an L1 sweep; 4 fits x (10 init + 25 sweeps) + 4 frames,
  30-90 min per head run at 8 threads. Final: 7 fits + 6 frames, 8-14 GB, 1.5-3 h. Smoke: < 3 GB, < 10 min each.
- leak check: the fit at cutoff c reads only slates (impressions + labels) with e_ts < c (asserted: no eval event can
  enter) and history entries with h_ts < c; every scored slate (frame events in [c, c + 1 day), pool events >= 24 Jan,
  eval events >= 27 Jan) has e_ts >= c (asserted), so it contributes no pair and no row, only its 10 candidate items as
  columns; a row's own history enters only its own history columns (HCUT=1: h_ts < c, fold-in a no-op); head training
  rows at c' use the c' fit; eval dummy labels are never read.

## JOB-magpie-L6 [OPEN] L6: L1 variance bag (8 random-init seeds x K 16/24/32 signed-ALS fits per cutoff, bag-mean columns + per-fit cos) + LightGBM bag and 11-way MNL heads, gate, finals
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- code: loop-magpie@<COMMIT> (`mg_l6_bag.py`, repo root; self-contained copy of L1's fit, does not import mg_l1_sals.py)
- what: at every cutoff c, 24 independent L1 fits (signed observed-only ridge ALS: clicks +1, skips -0.3 at weight WS,
  LAM 3, 24 sweeps, RANDOM init; seeds 0-7 x K 16/24/32, WS 0.25 at K16 and 0.1 at K24/32) run in parallel (fork pool,
  NJOBS processes x FIT_NT BLAS threads). Per fit: p.q, cos, posterior variance q'G^-1 q, |p|, |q| (fit-intrinsic scaling
  so K's average on one scale), history-mean / max / last-click cos. Columns: mean and sd of each across the 24 fits,
  the 24 per-fit cos columns, fit-free counts/history/time context, slate-relative versions (about 80 columns). Heads:
  LightGBM 4 seeds x 900 rounds (lr 0.03, 63 leaves, min_data 300) -> `<OUTN>`; 11-way MNL net (2 x 128 MLP row
  utility + no-click logit from the slate mean/max, 6 epochs, Adam 1e-3, 2 seeds) -> `<OUTN>mnl`; raw bag-mean cos ->
  `<OUTN>_rawcos`. Removes L1's estimator variance without borrowing the team's SVD geometry (random init only).
  Untested (written without running; laptop runs no compute): run the smoke first.
- run (job worktree, data/ linked to the box's data, `export POOL=<box repo>/adx/pool_rg/pool_r6_rg.npz`):
  ```
  # 0. smoke (minutes each; seeds 0,1 x K 8,12, 2 sweeps, 2,000 events per frame / scored set, 20 rounds, 1 MNL epoch;
  #    writes *_smoke files with NaN outside the subset, not gateable). Stop and report if either fails.
  SMOKE=1 MODE=head  NJOBS=4 NT=8 .venv/bin/python -u mg_l6_bag.py > l6_smoke_head.log 2>&1 && \
  SMOKE=1 MODE=final NJOBS=4 NT=8 .venv/bin/python -u mg_l6_bag.py > l6_smoke_final.log 2>&1 && echo SMOKE_OK
  # 1. val runs (independent; may run together, ~150 GB summed at these NJOBS). Each writes data/<OUTN>_va.npy (LightGBM),
  #    data/<OUTN>mnl_va.npy (MNL), data/<OUTN>_rawcos_va.npy and data/<OUTN>_Rva.npy (= pool va_rowidx, 479,090 rows).
  MODE=head TRDAYS=1,2,3 NR=900 NSEED=4 NT=16 NJOBS=24 FIT_NT=2 OUTN=mg_l6 \
    .venv/bin/python -u mg_l6_bag.py > l6.log 2>&1 &
  MODE=head KS=16 TRDAYS=1,2,3 NR=900 NSEED=4 NT=16 NJOBS=8 FIT_NT=2 OUTN=mg_l6k16 \
    .venv/bin/python -u mg_l6_bag.py > l6k16.log 2>&1 &
  wait
  ```
  Each log prints, on the pool rows: raw bag-mean cos/dot, one single fit's cos, the per-K bag cos (bag vs single fit
  is the point of L6; L1's single SVD-init fit was 0.7744 raw cos), then each head's standalone AUC, within-AUC and within
  Spearman vs the r6_rg blend / rglgb (prototype pass: >= 0.795 and <= 0.96), and MNL vs LightGBM within Spearman.
- gate (box repo root), for X in mg_l6, mg_l6mnl, mg_l6k16, mg_l6k16mnl (row file of mg_l6mnl is mg_l6_Rva.npy, of
  mg_l6k16mnl is mg_l6k16_Rva.npy):
  `python box/gate.py gate --name X --val <job>/data/X_va.npy --val-rows <job>/data/<OUTN>_Rva.npy`
  optional (raw, cheap): `--name mg_l6_rawcos --val <job>/data/mg_l6_rawcos_va.npy --val-rows <job>/data/mg_l6_Rva.npy`.
  If an L1 config is already kept, gate against pool + kept (L6 is L1's lineage and will overlap it). Keep the better of
  the LightGBM / MNL heads first, then re-gate the other against pool + kept.
- final (only for configs whose gate passes, >= +0.00005 with >= 3/4 folds; one run writes both heads):
  ```
  MODE=final TRDAYS=1,2,3,4,5,6 NR=990 NSEED=4 NT=16 NJOBS=24 FIT_NT=2 OUTN=mg_l6 \
    .venv/bin/python -u mg_l6_bag.py > fin_l6.log 2>&1
  MODE=final KS=16 TRDAYS=1,2,3,4,5,6 NR=990 NSEED=4 NT=16 NJOBS=8 FIT_NT=2 OUTN=mg_l6k16 \
    .venv/bin/python -u mg_l6_bag.py > fin_l6k16.log 2>&1
  ```
  writes `data/l1/<OUTN>_ev.npy`, `data/l1/<OUTN>mnl_ev.npy`, `data/l1/<OUTN>_rawcos_ev.npy` (eval.npz row order) and
  `data/l1/mg_l6_Rev.npy` (= arange(529390)).
- keep: `python box/gate.py keep --name X --val <job>/data/X_va.npy --val-rows <job>/data/<OUTN>_Rva.npy
  --ev <job>/data/l1/X_ev.npy --ev-rows <job>/data/l1/mg_l6_Rev.npy` (X = mg_l6 or mg_l6mnl, etc.).
- needs: data/train.npz, data/eval.npz, the pool npz. No caches.
- outputs: `data/mg_l6{,mnl,_rawcos}_va.npy`, `data/mg_l6k16{,mnl,_rawcos}_va.npy`, the two `_Rva.npy`, the final ev files
  + `mg_l6_Rev.npy`, logs, gate lines. Upload to box-results.
- resources (estimates, measure on the smoke / first run): one fit process 2-4 GB at K32 (dense NU x K^2 normal
  matrices in float64), less at K16; 24 workers -> about 70-100 GB, plus the main process (per-fit columns of all
  frames: about 3 GB head / 6 GB final; frame matrices 1 GB head / 2 GB final; MNL tensors 2-3x that) about 10-20 GB.
  Fit time: an L1 K16 sweep took about 17 s on the laptop, K32 about 4x; 24 sweeps -> about 7-30 min per fit.
  Head: 4 cutoffs x 24 fits = 96 fits, about 1-1.5 h on 24 x 2 cores, then LightGBM 4 x 900 rounds on ~3M x 80
  (about 20-40 min on 16 threads) and MNL 2 x 6 epochs (about 20 min). Final: 7 x 24 = 168 fits (2-3 h) + heads on
  ~6M rows (about 1 h). mg_l6k16 is about a third of the fit cost. Smoke: < 5 GB, < 15 min each.
- leak check: every fit at cutoff c reads only slates (impressions + labels) with e_ts < c and history entries with
  h_ts < c (eval rows asserted outside every fit); a scored row adds only its own 10-item slate and its own history with
  h_ts < c (HCUT=1); head training rows at c' use the c' fits; scaling is fit-intrinsic (no statistics of other scored
  rows; MNL standardisation from the training frames only); eval events (all >= 27 Jan, asserted) are appended only to
  be scored, their dummy labels never enter a fit or a frame (asserted).

## JOB-magpie-L5 [OPEN] L5: production recipe (log-FT -> leak-free sphfit -> caches -> box/family.py exposure family) warm-started from L1's signed-ALS Q
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- code: recipe = claude-dev@<CLAUDE_DEV_COMMIT> (b4a2631 when written: build_ft/softmax_ft/sphfit with the companion-rate
  leak fix/pipeline.py, box/drivers/fam2.sh, box/family.py, box/gate.py, r5b_expo.py), **plus three new files copied in
  from loop-magpie@<COMMIT>**: `mg_l5_l1init.py`, `mg_l5_build_ft.py`, `mg_l5_driver.sh`. No existing file is edited; no
  Russ-YANG/hw_comp code.
- what: the only change to the production lineage is the fine-tune's init. `build_ft.py` starts `pipeline.get_ft` from
  the row-normalised popularity-damped click SVD; `mg_l5_build_ft.py` starts it from L1's item factors Q (signed
  observed-only ridge ALS, JOB-magpie-1 config K16 INIT=svd WS=0.1 LAM=3 SW=20 A=0.3) fitted at the same cutoff,
  rotated onto Q's own singular axes (a rotation: every dot/cosine unchanged, coordinates aligned as in the SVD init) and
  row-normalised (same scale as production). It writes the same `ft_c*_k*_r0.4_c0.35_e*_lw0.3.npz` name (+ a `.l5init`
  marker), so fam2.sh, sphfit.py, pipeline.py and family.py run unchanged in the arm's own DATA_DIR `box/work/l5k{K}e{E}`.
  The box's A grid says the fine-tune never leaves its init's basin (rho 0.97); L1's basin is 0.11 further from the blend
  (raw within Spearman 0.838), so this aims at production strength (expected 0.800-0.812) at rho 0.92-0.96.
  Arms (ARMS="K:FT_EPOCHS"): `16:16` (full recipe), `16:4` and `16:0` (FT_EPOCHS=0: Q straight into sphfit; insurance in
  case FT drags it back to the team geometry). K24 (`24:16`) only if 16:16 passes.
- run (Linux bash):
  ```
  git fetch origin claude-dev loop-magpie; git worktree add ../job_l5 <CLAUDE_DEV_COMMIT>
  for f in mg_l5_l1init.py mg_l5_build_ft.py mg_l5_driver.sh; do git show <COMMIT>:$f > ../job_l5/$f; done
  cd ../job_l5; export BOX=<box repo root>          # has .venv, data/{train,eval,meta}.npz, adx/pool_rg/, box/kept.json
  bash mg_l5_driver.sh dry                          # links .venv + data/*.npz, checks inputs + leak-fixed sphfit -> DRY_OK
  bash mg_l5_driver.sh smoke                        # day 4: Q (2 sweeps) -> FT 1 epoch -> sphfit 1 epoch, ~15 min -> SMOKE_OK
  nohup bash mg_l5_driver.sh run > box/logs/l5_driver.out 2>&1 &     # ARM_P=2 arms at once (default), resumable
  ```
  Stop and report if dry or smoke fails. `run` = 7 Q fits (K16, days 1-7, in parallel) -> per arm: 7 L5 fine-tunes ->
  `box/drivers/fam2.sh l5k16eE 16 "FT_EPOCHS=E"` (sphfit days 1-7, VAL_DAY=4 cache v_*, final cache) -> family.py val ->
  gate (run from $BOX, so pool + kept) -> family.py final (every arm; `FINAL=pass` to restrict to passes).
- gate: done by the driver (`box/gate.py gate --name l5k16eE --val <job>/box/work/l5k16eE/fam_l5k16eE_pva_bag.npy
  --val-rows <job>/box/work/l5k16eE/fam_l5k16eE_Rva.npy`), plus the pipeline's own no-exposure LightGBM as `l5k16eE_sf`
  for reference. Please paste `box/logs/l5_summary.txt` (standalone, within Spearman vs pool, 4 fold deltas per arm).
  Keep the best passing arm: `gate.py keep --name X --val ... --val-rows ... --ev <job>/box/work/X/l1/fam_X_ev.npy
  --ev-rows <job>/box/work/X/final_Rev.npy --w <best>`. If two arms pass, keep the better and re-gate the other against
  pool + kept. If 16:16 is strongest but rho > 0.96 and 16:4 is <= 0.95 at >= 0.805, keep 16:4.
- needs: the box repo's .venv, data/{train,eval,meta}.npz, adx/pool_rg/pool_r6_rg.{npz,json}. Nothing from the box's
  own caches (Q files in `<job>/data_l5q/`, everything else in `<job>/box/work/l5*`).
- outputs per arm: `fam_X_pva_bag.npy` + `fam_X_Rva.npy` (VAL_DAY=4, train-row indices), `l1/fam_X_ev.npy` +
  `final_Rev.npy` (eval), `v_pva_bag.npy`/`v_Rva.npy` + `l1/sf_ev.npy` (pipeline's own), logs, gate lines. Upload the
  fam_* va/ev/row files and `l5_summary.txt` to box-results.
- resources (estimates; measure on the first run): Q fits 3-5 GB, 5-10 min each at 4 threads (7 at once); per arm as a
  fam2.sh lineage: 7 x (FT ~10 min + sphfit ~20 min, 4 threads, 3-5 GB), caches ~1 h at 7-10 GB each (val + final at
  once), family val + final ~1 h at 12 threads. 3 arms, ARM_P=2: about 4-5 h wall, < 60 GB peak.
- leak check: Q at cutoff c reads train impressions/labels with e_ts < c and click-log entries (train + eval history)
  with h_ts < c only (asserted), the same sources as pipeline.py's click log; the fine-tune is pipeline.get_ft (clicked
  events before c); sphfit is claude-dev's leak-fixed version (companion rates before c; the driver refuses a sphfit.py
  without it); caches and exposure columns are the production code (impressions before each row's cutoff plus the
  row's own slate). The ft writer refuses to reuse an ft file without its L5 marker, so no SVD-init file can slip in.

## JOB-magpie-L7 [OPEN] L7: Gibbs BPMF on L1's signed observed-only matrix (started from L1's ALS) -> posterior mean / sd / E[cos] / within-slate win-probability columns + LightGBM head, gate, finals
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- code: loop-magpie@<COMMIT> (`mg_l7_bpmf.py`, repo root; self-written numpy/scipy BPMF from Salakhutdinov & Mnih 2008,
  self-contained copy of L1's matrix / ALS / columns, does not import mg_l1_sals.py; no Russ-YANG/hw_comp code, and a
  different matrix from Q49: observed cells only, no implicit zeros)
- what: at every cutoff c, L1's matrix (clicks +1 weight 1, skips -0.3 weight 0.1, nothing on unobserved cells) and L1's
  ridge ALS (SVD init, K, LAM 3, 20 sweeps) as the start, then a Gibbs chain: Normal-Wishart hyperpriors on users and
  items (mu0 0, beta0 2, W0 I, nu0 K; hyperparameters from users/items with >= 1 observed cell), weighted Gaussian
  likelihood t ~ N(p.q, sigma^2 / w), sigma^2 fixed 0.25 or sampled (Gamma), batched-Cholesky conditional draws over
  blocks of 10k users / items. 400 sweeps, 100 burn-in, every 2nd sample (150) accumulated on that cutoff's scored rows:
  E[p.q], sd[p.q], E[cos], P(p.q > max of the other 9 slate items), E[within-slate rank], P-bar / Q-bar, variance
  traces. Head: those + P-bar.Q-bar dot/cos/norms + own-history cos from Q-bar + L1's counts/time context + slate-relative
  versions (about 75 columns); LightGBM 3 seeds x 800 rounds (lr 0.05). One chain per cutoff, run in parallel (fork pool,
  NJOBS = number of cutoffs). Each log prints per chain the ALS-init within-AUC, then every 25 sweeps alpha, weighted
  RMSE, prior sd, the sample's and the running posterior mean's within-AUC on the scored rows (labels read for logging
  only), and on the pool: raw pm_dot / pm_cos / pwin / prk / pucb / P-bar.Q-bar dot (L1 raw cos was 0.7744), then the
  head (AUC, within-AUC, within Spearman vs the r6_rg blend / rglgb / raw pm_dot). Untested (written without running;
  laptop runs no compute): run the smoke first.
- run (job worktree, data/ linked to the box's data, `export POOL=<box repo>/adx/pool_rg/pool_r6_rg.npz`):
  ```
  # 0. smoke (minutes each; K8, 2 ALS sweeps, 6 Gibbs sweeps (burn 2, thin 2), 2,000 events per frame / scored set,
  #    one train day, 20 rounds, no cache; writes *_smoke files with NaN outside the subset, not gateable).
  #    Stop and report if either fails.
  SMOKE=1 MODE=head  NT=8 .venv/bin/python -u mg_l7_bpmf.py > l7_smoke_head.log 2>&1 && \
  SMOKE=1 MODE=final NT=8 .venv/bin/python -u mg_l7_bpmf.py > l7_smoke_final.log 2>&1 && echo SMOKE_OK
  # 1. val runs (independent; run all at once, 4 chains each). Each writes data/<OUTN>_va.npy (head),
  #    data/<OUTN>_rawpm_va.npy (raw posterior mean E[p.q]), data/<OUTN>_rawwin_va.npy (raw win probability) and the
  #    row file data/<OUTN>_Rva.npy (= pool va_rowidx; 479,090 rows). Chains are cached in data/mg_l7_cache/ (keyed by
  #    config), so a rerun of the head (e.g. other NR) skips the chains.
  for cfg in "16 0.25 f" "16 sample s" "32 0.25 f" "32 sample s"; do
    set -- $cfg; MODE=head K=$1 SIG2=$2 SWEEPS=400 BURN=100 THIN=2 TRDAYS=1,2,3 NR=800 NSEED=3 NT=8 NJOBS=4 FIT_NT=2 \
      OUTN=mg_l7_k$1$3 .venv/bin/python -u mg_l7_bpmf.py > l7_k$1$3.log 2>&1 &
  done; wait
  ```
  If a log shows the running-mean within-AUC still climbing at the last sweep, report it (a longer chain, SWEEPS=800
  BURN=200, is the follow-up, not a rerun now).
- gate (box repo root), for X in mg_l7_k16f, mg_l7_k16s, mg_l7_k32f, mg_l7_k32s (f = sigma^2 fixed 0.25, s = sampled):
  `python box/gate.py gate --name X --val <job>/data/X_va.npy --val-rows <job>/data/X_Rva.npy`
  optional (raw, cheap): `python box/gate.py gate --name X_rawpm --val <job>/data/X_rawpm_va.npy --val-rows <job>/data/X_Rva.npy`
  (same with `_rawwin`). If an L1 / L6 config is already kept, gate against pool + kept (L7 is L1's lineage and will
  overlap it). Prototype pass: head >= 0.795 and Spearman vs blend <= 0.96, or held-out >= +0.00005 with >= 3/4 folds.
- final (only for configs whose gate passes; same K/SIG2 as its val line; 7 chains), e.g.:
  ```
  MODE=final K=16 SIG2=0.25 SWEEPS=400 BURN=100 THIN=2 TRDAYS=1,2,3,4,5,6 NR=880 NSEED=3 NT=16 NJOBS=7 FIT_NT=2 \
    OUTN=mg_l7_k16f .venv/bin/python -u mg_l7_bpmf.py > fin_l7_k16f.log 2>&1
  ```
  writes `data/l1/<OUTN>_ev.npy` (head) and `data/l1/<OUTN>_rawpm_ev.npy` in eval.npz row order and
  `data/l1/mg_l7_Rev.npy` (= arange(529390)).
- keep: `python box/gate.py keep --name X --val <job>/data/X_va.npy --val-rows <job>/data/X_Rva.npy
  --ev <job>/data/l1/X_ev.npy --ev-rows <job>/data/l1/mg_l7_Rev.npy`. After a keep, re-gate the next-best L7 sibling
  against pool + kept.
- needs: data/train.npz, data/eval.npz, the pool npz. No caches (writes its own to data/mg_l7_cache/, ~30-60 MB per chain).
- outputs: the 4 `data/mg_l7_*_va.npy` (+ `_rawpm_va.npy`, `_rawwin_va.npy`, `_Rva.npy`), the final ev files +
  `mg_l7_Rev.npy`, logs, gate lines. Upload to box-results.
- resources (estimates, measure on the smoke / first run): one chain process 2-3 GB at K16, 4-6 GB at K32 (sparse W
  matrices, NI x K^2 outer products in float64, accumulators for ~1M scored rows); main process (frames ~3M rows x ~75
  cols float32 head, ~6M final, + LightGBM) 5-10 GB head, 10-15 GB final. A Gibbs sweep is about one L1 ALS sweep plus
  a batched Cholesky (scipy sparse matmul is single-threaded): 5-15 s at K16, 20-40 s at K32 -> 400 sweeps = 0.5-1.7 h
  per chain at K16, 2-4.5 h at K32; chains run in parallel, then LightGBM 3 x 800 rounds (~20-40 min at 8 threads).
  The 4 val runs together: 16 chain processes, about 50-70 GB peak, wall = the K32 runs (3-5 h). Final: 7 chains,
  15-40 GB, 1.5-5 h. Smoke: < 5 GB, < 15 min each.
- leak check: the chain at cutoff c reads only slates (impressions + labels) with e_ts < c and history entries with
  h_ts < c (asserted: no eval event can enter); every scored event (frame events in [c, c + 1 day), pool events >= 24
  Jan, eval events >= 27 Jan) has e_ts >= c (asserted), so it is only scored by the chain's samples, never fitted;
  hyperparameters are sampled from pre-cutoff cells only; a row adds only its own 10-item slate and its own history with
  h_ts < c (HCUT=1); head training rows at c' use the c' chain; labels of scored rows are read for log lines only;
  eval dummy labels never enter a chain or a frame.

## JOB-magpie-L13 [OPEN] L13 decision run: production sphere-8 items FIXED + L1's signed-ridge user (arm U, raw + head), and L1's items + Rocchio user (arm I, raw); decides whether JOB-magpie-7 (L5) is worth its compute
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- code: loop-magpie@<COMMIT> (`mg_l13_qfix.py`, repo root; copy of `mg_l1_sals.py` with a fixed-Q fit and a Rocchio user;
  self-written numpy/scipy/LightGBM, no Russ-YANG/hw_comp code)
- what: L1 differs from the team's production lineage in two places at once (item basin, user estimator). Arm U takes
  the production sphere-8 item vectors at each cutoff as a FIXED Q and runs one closed-form L1 user solve
  (p_u = (sum w q q' + 3 I)^-1 sum w t q; clicks t=+1 w=1, skips t=-0.3 w=0.1), then L1's columns and head (K=8). Arm I
  keeps L1's own items (K16 SVD-init ALS, JOB-magpie-1 config) and swaps in the team's Rocchio user (mean clicked q -
  0.8 x ns/(ns+50) x mean skipped q). MODE=raw prints the whole 2x2 {prod items, L1 items} x {ridge, Rocchio} with
  within-AUC and within Spearman vs the r6_rg blend / rglgb and between cells. **This result decides JOB-magpie-7 (L5,
  ~4-5 h of box time):** if arm U head >= 0.80 at rho_blend <= 0.92, the ridge user on production items is itself the
  lineage and L5 is pointless (skip JOB-magpie-7); if arm U is at rho >= 0.95 and arm I at <= 0.90, the item basin is
  what decorrelates and JOB-magpie-7 should run first. Please run this before JOB-magpie-7. Untested (written without
  running; laptop runs no compute): run the smoke first.
- needs: the box's J1 prep output (box/QUEUE.md J1, `KS="24 16" bash box/drivers/prep.sh`): the production sphere-8
  item files `<BOX>/data/sphfit_c<c>_k24_lw.npy` for c = 1737417600, 1737504000, 1737590400, 1737676800 (days 1-4: raw
  + head) and 1737763200, 1737849600, 1737936000 (days 5-7: final), each 50,000 x 8 unit rows, plus their prep logs
  `<BOX>/box/logs/prep_data_k24_d<d>.log`. The script checks before loading anything: file exists, shape/unit norm, its
  prep log records `sphfit c=<c> K=24 ...` and `saved .../sphfit_c<c>_k24_lw.npy` with matching mtime, and
  `<BOX>/sphfit.py` has the companion-rate leak fix (claude-dev 92ef594). It exits with the list of missing files and
  the prep command otherwise. If a file exists without a prep log (prep.sh skips existing files, so a pre-fix copy, e.g.
  the laptop's 28 Oct files, would never be rebuilt), move it aside and rerun `KS=24 DAYS="<d>" bash box/drivers/prep.sh`.
  If only K16 was prepped: add `QK=16` to every line. Also data/train.npz, data/eval.npz, the pool npz.
- run (job worktree, data/ linked to the box's data, `export POOL=<box repo>/adx/pool_rg/pool_r6_rg.npz BOX=<box repo>`):
  ```
  # 0. smoke (minutes; subset rows, *_smoke outputs, not gateable). Stop and report if any fails.
  SMOKE=1 MODE=raw   NT=8 .venv/bin/python -u mg_l13_qfix.py > l13_smoke_raw.log 2>&1 && \
  SMOKE=1 MODE=head  NT=8 .venv/bin/python -u mg_l13_qfix.py > l13_smoke_head.log 2>&1 && \
  SMOKE=1 MODE=final NT=8 .venv/bin/python -u mg_l13_qfix.py > l13_smoke_final.log 2>&1 && echo SMOKE_OK
  # 1. decision report (both arms, 2x2 raw; ~10-15 min) and arm U head (~30 min), at the same time
  MODE=raw  INIT=svd K=16 WS=0.1 LAM=3 SW=20 NT=8 OUTN=mg_l13 .venv/bin/python -u mg_l13_qfix.py > l13_raw.log 2>&1 &
  MODE=head WS=0.1 LAM=3 TRDAYS=1,2,3 NR=600 NSEED=2 NT=16 OUTN=mg_l13u L1VA=<job of JOB-magpie-1>/data/mg_l1b_va.npy \
    .venv/bin/python -u mg_l13_qfix.py > l13_head.log 2>&1 &
  wait
  ```
  (L1VA is optional: if mg_l1b_va.npy is not at hand, drop it; the head is then compared to blend/rglgb only.)
  Outputs (pool va_rowidx order, 479,090 rows): `data/mg_l13_{U,I,L1,P}_rawcos_va.npy`, `data/mg_l13_U_rawdot_va.npy`,
  `data/mg_l13_Rva.npy`; `data/mg_l13u_va.npy` (head), `data/mg_l13u_rawdot_va.npy`, `data/mg_l13u_rawcos_va.npy`,
  `data/mg_l13u_Rva.npy`.
- gate (box repo root): `python box/gate.py gate --name mg_l13u --val <job>/data/mg_l13u_va.npy --val-rows
  <job>/data/mg_l13u_Rva.npy`; optional, cheap: same with `--name mg_l13_U_rawcos --val <job>/data/mg_l13_U_rawcos_va.npy`.
  **Please paste:** from l13_raw.log the 5 report lines (armU dot, armU cos, armI, L1 raw, ctrl) and the 4x4 Spearman
  matrix; from l13_head.log the `raw armU` lines, the `L13 armU head` line and top-gain line; the gate folds.
- final (only if mg_l13u passes the gate, i.e. it is a lineage in its own right):
  ```
  MODE=final WS=0.1 LAM=3 TRDAYS=1,2,3,4,5,6 NR=660 NSEED=2 NT=16 OUTN=mg_l13u .venv/bin/python -u mg_l13_qfix.py > fin_l13u.log 2>&1
  ```
  writes `data/l1/mg_l13u_ev.npy` (+ `_rawdot_ev`, `_rawcos_ev`) in eval.npz row order and `data/l1/mg_l13_Rev.npy`
  (= arange(529390)). Keep: `python box/gate.py keep --name mg_l13u --val <job>/data/mg_l13u_va.npy --val-rows
  <job>/data/mg_l13u_Rva.npy --ev <job>/data/l1/mg_l13u_ev.npy --ev-rows <job>/data/l1/mg_l13_Rev.npy`.
- outputs: the va/raw/Rva files above, the final ev files if run, logs, gate lines. Upload them to box-results.
- resources (estimates; measure on the smoke): raw: one K8 user solve (seconds) + one K16 L1 fit (~5 min) + raw columns,
  3-4 GB. Head: 4 fixed-Q solves (seconds each) + L1's column build on 3 frames + pool rows, 3-5 GB, ~30 min at 16
  threads (L1's K16 head was 2.7 GB / 15 min). Final: 7 solves + 6 frames, 6-10 GB, ~1-1.5 h.
- leak check: every fit at cutoff c reads train impressions/labels with e_ts < c and history entries with h_ts < c only;
  the fixed Q at c is the file named with that exact c, fitted only on data before c: build_ft.py fine-tunes from the SVD
  of clicks with L_ts < c and clicked train events with e_ts < c; sphfit.py (leak-fixed) trains on events with e_ts < c,
  logged clicks L_ts < c (train history + eval users' history entries with h_ts < c, real pre-cutoff clicks), warm-up
  clicks r_ts < c, companion rates from impressions r_ts < c, and early-stops on a dev split of pre-c events (its post-c
  within-AUC is a log line only). The script refuses files without a matching prep log or a sphfit.py without the fix.
  A row's own history enters only its own columns (HCUT=1: h_ts < c); head frames at c' use the c' fit and c' file;
  slate-relative columns use only the row's own 10 candidates; eval rows (>= 27 Jan, asserted) carry dummy labels never read.

## JOB-magpie-L10 [OPEN] L10: honest selection over the magpie siblings: nested many-rep house gate + one joint Caruana over all magpie val files (val files only, CPU minutes)
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- code: loop-magpie@<COMMIT> (`tools/loop/mg_gate_nested.py`, new file; reads the box's pool/kept/train like
  `box/gate.py`, edits nothing). Untested (written without running; laptop runs no compute): run the smoke first.
- when: AFTER the other magpie jobs (JOB-magpie-1/2 L1 grid, L3, L2, L6, L8, L5, L7) have written their VAL_DAY=4 val
  files; it takes whatever exists at run time, so rerun it (same command) each time a new batch lands. No finals needed.
- what: base = r6_rg pool columns + every family in `box/kept.json`; candidates = every magpie val file (rows aligned to
  the pool by train-row index; row files resolved next to each file: `<OUTN>_Rva.npy`, `mg_l1_Rva.npy`, `mg_l2_Rva.npy`,
  `mg_l6_Rva.npy` for `mg_l6mnl`, ...; raw-column and smoke files skipped). House rule (Caruana 48 steps refit on event
  halves; reps 0-1 = box/gate.py's folds) over 20 reps x 2 halves: (a) per-candidate paired gate, mean delta, SE across
  reps, folds > 0, plus a within-event-permuted null per candidate (max over candidates = chance best-of-N); (b) nested:
  on each outer train half (10 reps) the inner house gate picks the best passing candidate (and greedily adds more),
  refit on the train half, scored on the test half (honest delta next to the optimistic inner delta); (c) one joint
  Caruana over pool + kept + ALL candidates vs pool on the same halves: joint delta and each candidate's mean weight.
- run (box repo root; magpie jobs write into the box's data/ through their data/ links, so `data/mg_*_va.npy` holds
  them; L5 writes under its own worktree):
  ```
  git fetch origin loop-magpie && mkdir -p tools/loop && git show <COMMIT>:tools/loop/mg_gate_nested.py > tools/loop/mg_gate_nested.py
  ls data/mg_*_va.npy ../job_l5/box/work/*/fam_*_pva_bag.npy 2>/dev/null     # what will be gated
  # 0. smoke (2 candidates, 2 reps, 16 steps; minutes). Stop and report if it fails.
  .venv/bin/python -u tools/loop/mg_gate_nested.py --smoke --cand 'data/mg_*_va.npy' > l10_smoke.log 2>&1 && echo SMOKE_OK
  # 1. full run (quote the globs; add --cand 'VA@ROWS' for any file whose row file is elsewhere)
  .venv/bin/python -u tools/loop/mg_gate_nested.py --cand 'data/mg_*_va.npy' \
    --cand '../job_l5/box/work/*/fam_*_pva_bag.npy' --reps 20 --nested-reps 10 --inner-reps 2 --null \
    --nested-mode greedy --jobs 48 --out box/gate_nested_l10.tsv --gate-log box/gate_log.tsv > l10_nested.log 2>&1
  ```
  If the magpie val files were fetched from box-results instead (`gh release download box-results --pattern "mg_*"
  -D box_out/magpie`), use `--cand 'box_out/magpie/mg_*_va.npy'` (the `_Rva.npy` files must be in the same directory).
- outputs: `l10_nested.log` (table + summary), `box/gate_nested_l10.tsv` (one row per candidate),
  `box/gate_nested_l10.summary.tsv`, `box/gate_nested_l10.folds.tsv`, NESTED lines in `box/gate_log.tsv`. Please post
  the summary block (nested best-pass outer vs inner, optimism, joint delta, joint weights) and upload the TSVs + log
  to box-results. Decision use: keep only what the nested outer / joint numbers support; the joint weights say which
  siblings to keep together.
- resources: one Caruana per process, 1 BLAS thread, ~0.5-1 GB per process (240k rows x up to ~60 columns float64
  ranks). About 2R(N+1) + 2R*N(null) + 4*2*RN*(N+1) + 2R fits; at N = 30 candidates, R = 20, RN = 10: ~5,000 fits of
  5-60 s -> ~15-25 CPU-h, ~25-40 min wall on 48 processes (greedy rounds add a few minutes). Smoke < 10 min.
- leak check: val labels only, in event halves as the house rule; the nested selection is made on the outer train half
  only and scored on the untouched test half, which removes the select-and-score-on-the-same-folds leak; no eval
  labels or eval files are read. No VAL_DAY=5/6 leg (that would need the Russ-YANG pipeline; not part of this job).

## JOB-magpie-L11 [OPEN] L11: L1's signed-ALS column block inside the production exposure family (box/family.py recipe on the K24 caches), arms with / without backbone + a no-L1 reference
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- code: recipe = claude-dev@<CLAUDE_DEV_COMMIT> (62636aa when written; r5b_expo.py, box/family.py, box/gate.py), **plus four
  files copied in from loop-magpie@<COMMIT>**: `mg_l1_sals.py` (unchanged, imported as a library), `mg_l11_cols.py`,
  `mg_l11_family.py`, `mg_l11_driver.sh`. No existing file is edited; no Russ-YANG/hw_comp code.
- what: rglgb's route (several factorisations inside one GBDT) for L1. (1) `mg_l11_cols.py`, one process per cutoff
  day: fits L1's signed observed-only ALS (JOB-magpie-1 config K16 INIT=svd WS=0.1 LAM=3 SW=20 A=0.3) at c_d and scores
  exactly the cache rows whose own cutoff is c_d: training block d of the val cache (days 1-3) / final cache (days 1-6),
  recovered from `Rtr` as box/family.py does, plus all val rows (day-4 fit) / all eval rows (27 Jan fit). Saves
  `data_l11/mg_l11_{val,final}_c{d}.npz` keyed by train-row (eval.npz row) index. Asserts: block count, c_d <= e_ts < end,
  whole 10-row events, complete join. (2) `mg_l11_family.py` = box/family.py (claude-dev@0468ba9) unchanged except the
  41 `l1_*` columns (dotf, cosf, pvar, dot_ucb, norms, history cosines and their slate-relative versions) joined by row
  index after the kept base columns, a gain-rank SANITY line, and outputs in the job dir. Arms: `l11_bb` (backbone init),
  `l11_nobb` (NOINIT=1), `l11_ref` (NOL1=1: the same run without the L1 block, the apples-to-apples reference).
- needs: **waits for the box's own K24 caches (its J2)**. The driver auto-detects them: fam2.sh layout
  `$BOX/box/work/k24/{v_*,final_*}` (with VAL_CACHE_DONE / FINAL_CACHE_DONE), else caches.sh layout `$BOX/data/s4b24_*` +
  `$BOX/data_fb24/final_*`; override with `VDIR= VPRE= FDIR=`. `run` polls every 5 min and starts the val leg / final leg
  as soon as each cache exists. Caches are read only. Also: the box .venv, data/{train,eval,meta}.npz,
  adx/pool_rg/pool_r6_rg.npz (mg_l1_sals reads it at import), box/kept.json. The exposure cache `expo_{val,final}.npz` is
  reused from box/work/k24 if family.py already built it there, else built once into <job>/box/work/l11.
- run (Linux bash):
  ```
  git fetch origin claude-dev loop-magpie; git worktree add ../job_l11 <CLAUDE_DEV_COMMIT>
  for f in mg_l1_sals.py mg_l11_cols.py mg_l11_family.py mg_l11_driver.sh; do git show <COMMIT>:$f > ../job_l11/$f; done
  cd ../job_l11; export BOX=<box repo root>
  bash mg_l11_driver.sh dry      # links .venv + data/*.npz, compiles, prints which K24 caches exist -> DRY_OK
  bash mg_l11_driver.sh smoke    # needs the val cache: L1 cols (SW=2, 2,000 events/cutoff) for val days 1-4 + final
                                 # days 6-7, exposure cache, family val SMOKE (20 rounds) -> SMOKE_OK (10-40 min,
                                 # mostly the exposure cache, which the run then reuses)
  nohup bash mg_l11_driver.sh run > box/logs/l11_driver.out 2>&1 &    # resumable
  ```
  Stop and report if dry or smoke fails. `run`: val leg (4 col fits in parallel -> expo -> JOINCHECK -> 3 arms val in
  parallel -> gate each from $BOX) and final leg (7 col fits in parallel -> expo -> JOINCHECK) run concurrently, then the
  3 finals (FINAL=all; `FINAL=pass` restricts to gate passes).
- gate: done by the driver from $BOX: `box/gate.py gate --name l11_X --val <job>/box/work/l11/fam_l11_X_pva_bag.npy
  --val-rows <job>/box/work/l11/fam_l11_X_Rva.npy` for X in bb, nobb, ref. Please paste `box/logs/l11_summary.txt`
  (VAL bag AUC, SANITY gain-rank line, gate folds per arm). Read l11_bb vs l11_ref (the L1 block's own effect, same
  recipe) before the pool delta. If the SANITY line says STOP-CHECK (best L1 column below gain rank 60), report and do
  not keep. Keep the better passing L1 arm: `gate.py keep --name l11_X --val ... --val-rows ... --ev
  <job>/box/work/l11/l1/fam_l11_X_ev.npy --ev-rows <job>/box/work/l11/fam_l11_X_Rev.npy --w <best>`; if lsfx24g-like
  overlap makes both fail, report the l11_bb - l11_ref standalone delta anyway (L10 decides replacements).
- outputs per arm: `box/work/l11/fam_l11_X_pva_bag.npy` + `fam_l11_X_Rva.npy` (VAL_DAY=4, train-row indices),
  `box/work/l11/l1/fam_l11_X_ev.npy` + `fam_l11_X_Rev.npy` (eval.npz row indices), `fam_l11_X_GATED`, logs. Upload the
  va/ev/row files and `l11_summary.txt` to box-results.
- resources (estimates; measure on the first run): L1 col process 3-6 GB, 10-25 min at 4 threads (val 4 + final 7 at
  once: < 60 GB); exposure cache (if not reused) ~20-40 min per mode; family val per arm ~40 min at 12 threads, 10-15 GB
  (the L1 block adds ~1-2 GB); final ~1 h. ARM_P=3: about 3-4 h wall after the caches land, < 100 GB peak.
- leak check: the L1 fit at c_d reads train impressions/labels with e_ts < c_d and history with h_ts < c_d only (final:
  eval events appended as in mg_l1_sals MODE=final, all e_ts >= 27 Jan, dummy labels never fitted); every scored event
  has c_d <= e_ts (asserted) and adds only its own slate and its own history with h_ts < c_d (HCUT=1); each cache row
  takes the columns of its own block's cutoff (a row in two blocks gets each block's fit), the same rule as the cache's
  own columns; val columns from the day-4 fit, eval from the 27 Jan fit; labels of scored rows are read for log lines
  only; exposure / Q23 / backbone are the production code unchanged.

## JOB-magpie-L12 [OPEN] L12: observed-only hierarchical Poisson factorisation with an impression offset (y_ui ~ Poisson(n_ui theta_u.beta_i), closed-form CAVI) -> rate / sd / cos columns + LightGBM head, gate, finals
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- code: loop-magpie@<COMMIT> (`mg_l12_hpf.py`, repo root; self-written numpy/scipy CAVI from Gopalan, Hofman & Blei 2015
  with the exposure offset added; data load / context columns / MODE plumbing copied from mg_l7_bpmf.py / mg_l1_sals.py,
  nothing imported; no external code)
- what: at every cutoff c, the observed (user, item) cells only: y = pre-cutoff clicks, n = pre-cutoff impressions of
  that pair, plus de-duplicated (u, i, h_ts) history-log clicks with h_ts < c counted as shown-and-clicked exposures
  beyond the logged train clicks (HDUP=max). Model y ~ Poisson(n theta_u.beta_i), theta ~ Gamma(0.3, xi_u),
  beta ~ Gamma(0.3, eta_i), xi / eta ~ Gamma(0.3, 0.3) (HPF defaults); CAVI over the clicked cells (phi) with the offset
  sums n E[beta] / n E[theta] as sparse matmuls, ITERS 60, no SGD. Columns: E[theta.beta] (expected CTR), its sd,
  log-rate, geometric-mean rate, z / ucb, cos and topic-share overlap of the factors, activity / popularity scalars
  (sum theta, sum beta, E[xi], E[eta]), the pair's own pre-cutoff n / y, own-history cos from E[beta], L1's counts / time
  context, slate-relative versions (about 80 columns); LightGBM 3 seeds x 800 rounds. One fit per cutoff, in parallel
  (fork pool). Each fit logs its cell counts, then every 10 iterations the Poisson log-lik per cell, sum mu*n vs sum y,
  median E[xi] / E[eta] and the raw within-AUC on that cutoff's scored rows (labels for logging only); then on the pool:
  raw rate / glrate / cos / l1cos / ucb / pz / rsd, and the head (AUC, within-AUC, within Spearman vs the r6_rg blend /
  rglgb / raw rate). Untested (written without running; laptop runs no compute): run the smoke first.
- run (job worktree, data/ linked to the box's data, `export POOL=<box repo>/adx/pool_rg/pool_r6_rg.npz`):
  ```
  # 0. smoke (minutes each; K8, 6 iterations, 2,000 events per frame / scored set, one train day, 20 rounds, no cache;
  #    writes *_smoke files with NaN outside the subset, not gateable). Stop and report if either fails.
  SMOKE=1 MODE=head  NT=8 .venv/bin/python -u mg_l12_hpf.py > l12_smoke_head.log 2>&1 && \
  SMOKE=1 MODE=final NT=8 .venv/bin/python -u mg_l12_hpf.py > l12_smoke_final.log 2>&1 && echo SMOKE_OK
  # 1. val runs (independent; run all at once, 4 fits each). Each writes data/<OUTN>_va.npy (head),
  #    data/<OUTN>_rawrate_va.npy, data/<OUTN>_rawcos_va.npy and the row file data/<OUTN>_Rva.npy (= pool va_rowidx;
  #    479,090 rows). Fits are cached in data/mg_l12_cache/ (keyed by config), so a head rerun skips the fits.
  for cfg in "24 0.3 k24" "48 0.3 k48" "48 0.1 k48s"; do
    set -- $cfg; MODE=head K=$1 HA=$2 HC=$2 ITERS=60 TRDAYS=1,2,3 NR=800 NSEED=3 NT=8 NJOBS=4 FIT_NT=2 \
      OUTN=mg_l12_$3 .venv/bin/python -u mg_l12_hpf.py > l12_$3.log 2>&1 &
  done; wait
  ```
  (k48s = sparser factor priors a = c = 0.1.) If a log shows the scored within-AUC still rising at iteration 59, report
  it (ITERS=150 is the follow-up, not a rerun now). If sum mu*n is far from sum y at the end (> 2x), report it.
- gate (box repo root), for X in mg_l12_k24, mg_l12_k48, mg_l12_k48s:
  `python box/gate.py gate --name X --val <job>/data/X_va.npy --val-rows <job>/data/X_Rva.npy`
  optional (raw, cheap): `python box/gate.py gate --name X_rawrate --val <job>/data/X_rawrate_va.npy --val-rows <job>/data/X_Rva.npy`
  (same with `_rawcos`). Prototype pass: head >= 0.795 and Spearman vs blend <= 0.96, or held-out >= +0.00005 with
  >= 3/4 folds. If an L1-lineage config is already kept, gate against pool + kept.
- final (only for configs whose gate passes; same K/HA/HC as its val line; 7 fits), e.g.:
  ```
  MODE=final K=48 HA=0.3 HC=0.3 ITERS=60 TRDAYS=1,2,3,4,5,6 NR=880 NSEED=3 NT=16 NJOBS=7 FIT_NT=2 \
    OUTN=mg_l12_k48 .venv/bin/python -u mg_l12_hpf.py > fin_l12_k48.log 2>&1
  ```
  writes `data/l1/<OUTN>_ev.npy` (head) and `data/l1/<OUTN>_rawrate_ev.npy` in eval.npz row order and
  `data/l1/mg_l12_Rev.npy` (= arange(529390)).
- keep: `python box/gate.py keep --name X --val <job>/data/X_va.npy --val-rows <job>/data/X_Rva.npy
  --ev <job>/data/l1/X_ev.npy --ev-rows <job>/data/l1/mg_l12_Rev.npy`. After a keep, re-gate the next-best L12 sibling
  against pool + kept.
- needs: data/train.npz, data/eval.npz, the pool npz. No caches (writes its own to data/mg_l12_cache/, ~30-60 MB per fit
  at K48).
- outputs: the 3 `data/mg_l12_*_va.npy` (+ `_rawrate_va.npy`, `_rawcos_va.npy`, `_Rva.npy`), the final ev files +
  `mg_l12_Rev.npy`, logs, gate lines. Upload to box-results.
- resources (estimates, measure on the smoke / first run): one fit process 2-4 GB at K48 (cell arrays ~5-8M cells,
  phi buffer clicked-cells x K float32, 1M-cell float64 chunk ~0.4 GB, (NU+NI) x K Gamma params); an iteration is a
  digamma pass + phi on the clicked cells + 4 sparse matmuls: ~2-6 s at K48 -> 60 iterations 2-6 min per fit. Main
  process (frames ~3M rows x ~80 cols float32 head, ~6M final, + LightGBM) 5-10 GB head, 10-15 GB final. The 3 val runs
  together: 12 fit processes < 40 GB peak, wall ~40-60 min (mostly LightGBM 3 x 800 rounds and the frame columns). Final:
  7 fits, < 30 GB, ~1-1.5 h. Smoke: < 5 GB, < 10 min each.
- leak check: the fit at cutoff c reads only slates (impressions + labels) with e_ts < c and history entries with
  h_ts < c (asserted: no eval row enters any fit, and no row of a scored slate is a cell source); every scored event
  (frame events in [c, c + 1 day), pool events >= 24 Jan, eval events >= 27 Jan) has e_ts >= c (asserted), so it is only
  scored with the fitted factors; a row adds only its own 10-item slate and its own history with h_ts < c (HCUT=1, so no
  fold-in); head training rows at c' use the c' fit; labels of scored rows are read for log lines only; eval dummy labels
  never enter a fit or a frame.

## JOB-magpie-L14 [OPEN] L14 L1-sphere: L1's signed-ALS items denoised onto the 8-dim unit sphere (PCA-8 after the sweeps, or spherical ALS every sweep), ridge users re-solved on the sphere items, L1 head unchanged + item-variance / weak-zero / split-skip riders; val arms, gate, finals
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- code: loop-magpie@<COMMIT> (`mg_l14_sph.py`, repo root; copy of `mg_l1_sals.py` with the L14 changes behind env
  switches, nothing imported, no external code)
- what: L1 (`mg_l1b`: SVD init, w_skip 0.1, lambda 3, 20 sweeps) at every cutoff, then (SPH_MODE=end) centre Q on the
  observed items, keep the top-8 principal axes, unit-normalise, and re-solve L1's ridge users against those 8-dim sphere
  items (fold-in / pvar / history columns / LightGBM head unchanged, + i_qnorm0 / i_qres = the dropped norm and residual);
  or (SPH_MODE=every, K=8) project Q to the centred unit sphere after every item solve. Riders: ivar = p' Gi^-1 p from the
  item normal matrices, tvar, dot_lcb = dotf - sqrt(pvar + ivar) + slate-relative versions (on in every arm); W0 = weak
  eALS prior (W0 * F'F in every normal matrix); ANC / WSNC = target / weight of skips from no-click slates. Each fit logs
  the kept variance share of the 8 axes; the day-4 fit runs FIRST and prints raw cosf / dotf / dot_lcb / hmean_cos on the
  pool rows (AUC, within-AUC, within Spearman vs r6_rg blend, rglgb and L1 = mg_l1b) before any head work: compare with
  L1 raw cos 0.77439 / within-AUC 0.7806. Untested (written without running; laptop runs no compute): run the smoke first.
- run (job worktree, data/ linked to the box's data, `export POOL=<box repo>/adx/pool_rg/pool_r6_rg.npz`;
  `export L1REF=<JOB-magpie-1 worktree>/data/mg_l1b_va.npy` if that file is reachable, else leave L1REF unset):
  ```
  # 0. smoke (minutes each; 2 sweeps, 2,000 events per frame / scored set, one train day, 20 rounds; exercises sphere-end
  #    + W0 + split skips + ivar in head mode and spherical-every in final mode; writes *_smoke files with NaN outside
  #    the subset, not gateable). Stop and report if either fails.
  SMOKE=1 MODE=head  INIT=svd K=16 SPH=8 SPH_MODE=end W0=0.003 ANC=0.1 WSNC=0.05 WS=0.1 NT=8 \
    .venv/bin/python -u mg_l14_sph.py > l14_smoke_head.log 2>&1 && \
  SMOKE=1 MODE=final INIT=svd K=8 SPH=8 SPH_MODE=every WS=0.1 NT=8 \
    .venv/bin/python -u mg_l14_sph.py > l14_smoke_final.log 2>&1 && echo SMOKE_OK
  # 1. val arms (all independent; run all 7 at once). Each writes data/<OUTN>_va.npy (head), data/<OUTN>_rawcos_va.npy,
  #    data/<OUTN>_rawdot_va.npy, and the row files data/mg_l1_Rva.npy = data/<OUTN>_Rva.npy (= pool va_rowidx, 479,090).
  #    arm: K SPH_MODE W0 ANC WSNC  (a = K16 end, b = K24 end, c = K8 spherical-every; 0/3 = W0 0 / 0.003;
  #    d = a0 + split no-click-slate skips; ANC/WSNC defaults = A 0.3 / WS 0.1 = plain L1 skips)
  for cfg in "a0 16 end 0 0.3 0.1" "a3 16 end 0.003 0.3 0.1" "b0 24 end 0 0.3 0.1" "b3 24 end 0.003 0.3 0.1" \
             "c0 8 every 0 0.3 0.1" "c3 8 every 0.003 0.3 0.1" "d 16 end 0 0.1 0.05"; do
    set -- $cfg; MODE=head INIT=svd K=$2 SPH=8 SPH_MODE=$3 W0=$4 ANC=$5 WSNC=$6 WS=0.1 LAM=3 SW=20 TRDAYS=1,2,3 \
      NR=600 NSEED=2 NT=8 FIT_NT=2 OUTN=mg_l14_$1 .venv/bin/python -u mg_l14_sph.py > l14_$1.log 2>&1 &
  done; wait
  ```
  The spec's arm d is "best of a-c + split skips"; it is run on a0 here so all 7 go in parallel. If b* or c* beats a0 by
  > 0.001 head AUC, rerun d with that arm's K / SPH_MODE / W0 (OUTN=mg_l14_d2). Report every arm's raw lines + head line.
- gate (box repo root), for X in mg_l14_a0 a3 b0 b3 c0 c3 d:
  `python box/gate.py gate --name X --val <job>/data/X_va.npy --val-rows <job>/data/mg_l1_Rva.npy`
  If mg_l1b (or another L1-lineage file) is kept by then, gate against pool + kept. House gate pass: held-out >= +0.00005
  with >= 3/4 folds. Then L10 (nested gate) over the passing siblings.
- final (only for arms whose gate passes; same K / SPH_MODE / W0 / ANC / WSNC as its val line), e.g. for a0:
  ```
  MODE=final INIT=svd K=16 SPH=8 SPH_MODE=end W0=0 ANC=0.3 WSNC=0.1 WS=0.1 LAM=3 SW=20 TRDAYS=1,2,3,4,5,6 \
    NR=660 NSEED=2 NT=16 FIT_NT=4 OUTN=mg_l14_a0 .venv/bin/python -u mg_l14_sph.py > fin_l14_a0.log 2>&1
  ```
  writes `data/l1/<OUTN>_ev.npy` (eval.npz row order, rank-averaged seeds) + `data/l1/mg_l1_Rev.npy` (= arange(529390)).
- keep: `python box/gate.py keep --name X --val <job>/data/X_va.npy --val-rows <job>/data/mg_l1_Rva.npy
  --ev <job>/data/l1/X_ev.npy --ev-rows <job>/data/l1/mg_l1_Rev.npy`. After a keep, re-gate the next-best L14 arm
  against pool + kept (siblings overlap); if both L14 and L5 e0 (JOB-magpie-7) pass, re-gate the second against pool + the
  first (L13 decides which to prefer).
- needs: data/train.npz, data/eval.npz, the pool npz; optional mg_l1b_va.npy (L1REF, report only). No caches.
- outputs: 7 x `data/mg_l14_<arm>_va.npy` (+ `_rawcos_va.npy`, `_rawdot_va.npy`, `_Rva.npy`), `data/mg_l1_Rva.npy`,
  finals `data/l1/mg_l14_<arm>_ev.npy` + `mg_l1_Rev.npy`, logs, gate lines. Upload to box-results.
- resources (estimates, measure on the smoke / first run): as L1: 3-5 GB peak and 15-25 min per val arm (K24 arms ~1.5x;
  K8 every arms faster; the extra 50,000 x 8 x 8 item inverse is ~10 MB); 7 arms in parallel at NT=8 / FIT_NT=2:
  < 35 GB, ~30-40 min wall. Finals 8-12 GB and 1-2 h each. Smoke < 4 GB, < 10 min each.
- leak check: the fit at cutoff c reads only slates (impressions + labels) with e_ts < c and history entries with
  h_ts < c (asserted: no eval row and no row of a scored slate is inside any fit); the sphere projection, W0 Gram and the
  item normal matrices are functions of that fit only; the no-click flag of a skip row comes from its own pre-cutoff event;
  every scored event (frames in [c, c + 1 day), pool >= 24 Jan, eval >= 27 Jan) has e_ts >= c (asserted) and adds only its
  own slate and its own history with h_ts < c (HCUT=1); pool rows / labels asserted aligned with va_rowidx; observed
  sphere rows asserted unit norm; eval dummy labels never enter a fit or a frame.

## JOB-magpie-L17 [OPEN] L17: price the bar: house-gate delta of synthetic candidates over a (standalone AUC x within rho) grid + binormal column + two-sibling table (val files only, CHEAP, HIGH PRIORITY: decides the last-48-h compute allocation)
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- priority: HIGH and cheap (~15-25 min wall, CPU only, no fits of any model). Its table decides whether the box keeps
  spending on L14/L15 or moves to L16/L5/L6, so please run it ahead of the queued magpie builds.
- code: loop-magpie@<COMMIT> (`tools/loop/mg_price_bar.py`, new file; reads the box's pool/kept/train like
  `box/gate.py`, edits nothing). Untested (written without running; laptop runs no compute): run the smoke first.
- what: synthetic candidates built from probit ranks over the pool rows: zb = the fixed-weight base blend (r6_rg pool
  weights + box/kept.json), zl = the mg_l1b head; cand = (1-u)[(1-t) zb + t zl] + u e (= zb + b zl + g e). Mode A:
  e = event-level noise (one draw per event), so t alone sets the within-event Spearman vs the blend and u sets the
  standalone AUC (kind case). Mode B: e = within-event noise (centred per event), t/u solved by nested bisection, the
  largest-t solution kept (harsh case). Grid AUC {0.796, 0.800, 0.804, 0.808, 0.812} x rho {0.85, 0.88, 0.91, 0.94}
  (unreachable cells print n/a with the reachable range), plus mg_l1b itself as the real reference point (skipped if
  it is already in box/kept.json). Each column through the house rule (Caruana 48 steps refit on event halves,
  reps 0-1 = box/gate.py's 2x2 folds) over 10 reps for an SE; binormal prediction (r15_binorm formula, k-score form)
  and x0.93 beside each cell; "AUC needed for +0.0003" per rho row. Second table: two siblings (mode B, shared L1
  signal, noise mixed to mutual within rho 0.90) at AUC {0.800, 0.804, 0.808} x rho {0.88, 0.91}: joint vs the better
  single, paired per fold.
- run (box repo root; data/mg_l1b_va.npy is there through the magpie job worktrees' data links; its row file is found
  as data/mg_l1b_Rva.npy, else data/mg_l1_Rva.npy, else data/s4_Rva.npy; pass --l1 / --l1-rows if elsewhere):
  ```
  git fetch origin loop-magpie && mkdir -p tools/loop && git show <COMMIT>:tools/loop/mg_price_bar.py > tools/loop/mg_price_bar.py
  ls -l data/mg_l1b_va.npy data/mg_l1_Rva.npy data/mg_l1b_Rva.npy 2>/dev/null
  # 0. smoke (20,000 events, 2x2 cells, 1 sibling cell, 1 rep, 8 steps; a few minutes). Stop and report if it fails.
  .venv/bin/python -u tools/loop/mg_price_bar.py --smoke --jobs 16 > l17_smoke.log 2>&1 && echo SMOKE_OK
  # 1. full run
  .venv/bin/python -u tools/loop/mg_price_bar.py --reps 10 --jobs 48 --out box/mg_price_bar.tsv > l17_price_bar.log 2>&1
  ```
- outputs: `l17_price_bar.log` (per-candidate table, one grid table per mode with the binormal in brackets, the
  "AUC for +0.0003" column, the sibling table), `box/mg_price_bar.tsv`. Please post the two mode grids + the sibling
  table + the mg_l1b reference line, and upload log + TSV to box-results.
- resources: solve phase ~5-10 min (a few thousand AUC / within-rho evaluations per cell on 479k rows, one process per
  rho / cell); gate ~20 folds x ~60 column sets = ~1,200 Caruana fits of 10-20 s on 48 processes, ~5-10 min.
  < 1 GB per worker (1 BLAS thread), main ~2-3 GB (pool + ~55 synthetic columns float32).
- leak check: val labels only, in event halves as the house gate; the synthetic columns are deterministic functions of
  existing val scores + seeded noise; no model fitting, no eval rows or eval files read; produces a price table, not a
  submission.

## JOB-magpie-L15 [OPEN] L15: head upgrade pack (mg_head.py) for the magpie L-heads, first arm L1: TARGETS=all frames on the K24 cache rows + production exposure block + LightGBM 4 x 900 + 11-way MNL, rank-averaged; gate, final
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- code: recipe = claude-dev@<CLAUDE_DEV_COMMIT> (r5b_expo.py, box/gate.py), **plus four files copied in from
  loop-magpie@<COMMIT>**: `mg_l1_sals.py` (unchanged, imported as a library with MODE=lib), `mg_l11_family.py` (only its
  EXPO_ONLY=1 NOL1=1 path, to build the exposure cache when the box has none), `mg_head.py` (new), `mg_l15_driver.sh`
  (new). No existing file is edited; no external code. Untested (written without running; laptop runs no compute): run
  dry and smoke first.
- what: one shared head for every L-lineage, keyed to the ROWS of the box's K24 production caches. (1) `STEP=cols`, one
  process per cutoff day: the lineage's fit at c_d (L1: JOB-magpie-1 config K16 INIT=svd WS=0.1 LAM=3 SW=20 A=0.3) scores
  exactly the cache rows whose own cutoff is c_d: training block d of `Rtr` (val days 1-3, final days 1-6; = the
  production TARGETS=all frame: events in [c_d, c_d + 1 day) plus each user's first event up to the val cutoff / 27 Jan,
  i.e. the later-first, eval-like events), plus all val rows (day-4 fit) / all eval rows (27 Jan fit). Unlike L11 the
  lineage's FULL column set is kept (about 75 `l1_*` columns: counts / context stay in, the head has no production base
  columns). Asserts: block count, block events inside the TARGETS=all frame (coverage >= 0.95), c_d <= e_ts < end,
  whole 10-row events, complete join. (2) `STEP=head`: [lineage columns | cache exposure columns (regex XCOLS:
  i_imp, u_imp, ui_imp, ui_imp_dmax/_rk, u_since_last_imp_h, u_exp_clicks; the real list is printed) | production
  exposure block Q11 + Q23 (`expo_{mode}.npz`, row-aligned with the cache)], LightGBM bag 4 seeds x 900 rounds (lr 0.03,
  63 leaves, min_data 300, no backbone init, no production taste columns), 11-way MNL net (2 x 128 MLP per row + no-click
  logit from slate mean/max, 6 epochs Adam 1e-3, CPU torch), probit-rank average of the two. Arms: `l15_l1` (the pack on
  L1's columns) and `l15_l1_nox` (same head without any exposure column: prices the exposure block; compare with mg_l1b
  0.79559 for frames + bag). Later lineages plug in through an adapter class in `mg_head.ADAPTERS` (a new job).
- needs: **waits for the box's own K24 caches (its J2)**. The driver auto-detects them: fam2.sh layout
  `$BOX/box/work/k24/{v_*,final_*}` (with VAL_CACHE_DONE / FINAL_CACHE_DONE), else caches.sh layout `$BOX/data/s4b24_*` +
  `$BOX/data_fb24/final_*`; override with `VDIR= VPRE= FDIR=`. `run` polls every 5 min and starts the val leg / final leg
  as soon as each cache exists. Caches are read only. Exposure cache reused from `$BOX/box/work/k24/expo_{mode}.npz` if
  box/family.py built it there, or from `EXPO_DIR=<job_l11>/box/work/l11` if the L11 job built one, else built once into
  `<job>/box/work/l15`. Also: the box .venv **with torch** (dry checks), data/{train,eval,meta}.npz,
  adx/pool_rg/pool_r6_rg.npz (mg_l1_sals reads it at import), box/kept.json.
- run (Linux bash):
  ```
  git fetch origin claude-dev loop-magpie; git worktree add ../job_l15 <CLAUDE_DEV_COMMIT>
  for f in mg_l1_sals.py mg_l11_family.py mg_head.py mg_l15_driver.sh; do git show <COMMIT>:$f > ../job_l15/$f; done
  cd ../job_l15; export BOX=<box repo root>
  bash mg_l15_driver.sh dry      # links .venv + data/*.npz, compiles, imports torch/lightgbm, prints cache status -> DRY_OK
  bash mg_l15_driver.sh smoke    # needs the val cache: L1 cols (SW=2, 2,000 events/cutoff, LEAKTEST=1: refit with every
                                 # label / non-own slate item / history item at or after the cutoff randomised, columns must
                                 # not move) for val days 1-4 (+ final days 6-7 if that cache exists), exposure cache, head
                                 # val SMOKE (20 rounds, 1 MNL epoch) -> SMOKE_OK (10-40 min, mostly the exposure cache)
  nohup bash mg_l15_driver.sh run > box/logs/l15_driver.out 2>&1 &    # resumable
  ```
  Stop and report if dry or smoke fails (paste the LEAKTEST and `training block` lines). `run`: val leg (4 col fits in
  parallel -> expo -> 2 heads in parallel -> gate xm and x of each from $BOX) and final leg (7 col fits -> expo) run
  concurrently, then the final head for `l15_l1` if its gate passes (FINAL=pass; FINAL=all forces it).
- gate: done by the driver from $BOX: `box/gate.py gate --name l15_l1xm --val <job>/box/work/l15/l15_l1xm_va.npy
  --val-rows <job>/box/work/l15/l15_l1_Rva.npy` (also `l15_l1x` = GBDT alone, and both for `l15_l1_nox`). Please paste
  `box/logs/l15_summary.txt` (later-first counts, VAL AUCs, POOL lines with within Spearman vs blend, SANITY line, gate
  folds). If SANITY says STOP-CHECK (no exposure column in the top 20 by gain), report and do not keep. Read l15_l1 vs
  l15_l1_nox (exposure effect) and vs mg_l1b (0.79559) before the pool delta. If mg_l1b is already kept, gate l15_l1
  against pool + kept as usual (it replaces mg_l1b only through L10). Keep the better passing variant:
  `gate.py keep --name l15_l1xm --val ... --val-rows ... --ev <job>/box/work/l15/l1/l15_l1xm_ev.npy --ev-rows
  <job>/box/work/l15/l15_l1_Rev.npy --w <best>`.
- outputs per arm N: `box/work/l15/N{x,m,xm}_va.npy` + `N_Rva.npy` (VAL_DAY=4, train-row indices = the cache's Rva),
  `box/work/l15/l1/N{x,m,xm}_ev.npy` + `N_Rev.npy` (eval.npz row indices), `N_GATED_{xm,x}`, logs, column files in
  `data_l15/l1/`. Upload the va/ev/row files and `l15_summary.txt` to box-results.
- resources (estimates; measure on the first run): col process 3-6 GB, 15-30 min at 4 threads (val 4 + final 7 at once:
  < 60 GB); exposure cache (if not reused) ~20-40 min per mode; head val ~5-8 GB, ~40 min LightGBM at 16 threads + 20-30
  min MNL; final head 12-15 GB, ~2 h. ARM_P=2: about 2-3 h wall after the caches land, < 100 GB peak.
- leak check: the lineage fit at c_d reads train slates with e_ts < c_d and history with h_ts < c_d only (final: eval
  events appended as in mg_l1_sals MODE=final, all e_ts >= 27 Jan, dummy labels never fitted); every scored event has
  c_d <= e_ts (asserted) and adds only its own slate and its own history with h_ts < c_d (HCUT=1); the smoke's LEAKTEST
  asserts it at runtime (columns unchanged when everything at/after c_d except the scored slates' items is randomised);
  each cache row takes the columns of its own block's cutoff (a row in two blocks gets each block's fit), the same rule
  as the cache's own columns; later-first frame events have e_ts < 24 Jan (val) / < 27 Jan (final) and take the c_d fit;
  exposure columns are the production cache's / production expo code's (impressions before the row's cutoff plus its
  own slate); labels of scored val rows are read for log lines only; no eval labels.

## JOB-magpie-L9 [OPEN] L9 "L1x" column pack: L1 + L2 + L3 + L7 + L8 + L12 + L14 factorisation columns in one upgraded head (rglgb-style multi-factorisation), plus each lineage alone through the same head; gate, final
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- **order: run only after JOB-magpie-15 has shown the upgraded head works** (its dry + smoke OK and an `l15_l1` gate
  line in `box/logs/l15_summary.txt`); this job reuses that head unchanged, and can reuse JOB-15's L1 column files and
  exposure cache.
- code: recipe = claude-dev@<CLAUDE_DEV_COMMIT> (r5b_expo.py, box/gate.py), **plus files copied in from
  loop-magpie@<COMMIT>**: `mg_head.py` (L15 head; one 2-line hook: `MG_ADAPTERS=<module>` imports extra adapter modules),
  `mg_l9_adapters.py` (new: one mg_head adapter per lineage + the pack merge CLI), `mg_l9_driver.sh` (new), the lineage
  scripts `mg_l1_sals.py mg_l2_mnl_box.py mg_l3_clickals.py mg_l7_bpmf.py mg_l8_pairfac.py mg_l12_hpf.py mg_l14_sph.py`
  (imported as libraries with MODE=lib; the only change vs their own jobs: the MODE assert also accepts `lib`), and
  `mg_l11_family.py` (EXPO_ONLY path only). No external code. Untested (written without running; laptop runs no compute):
  run dry and smoke first.
- what: every lineage's OWN per-cutoff fit and OWN column builder, scored on exactly the rows of the box's K24 caches
  (mg_head STEP=cols: training block d of Rtr = TARGETS=all frame of c_d, all val rows at the day-4 fit, all eval rows
  at the 27 Jan fit), columns prefixed per lineage (`l1_ l2_ l3_ l7_ l8_ l12_ l14_`). Configs = each lineage job's
  default arm: L2 K16 COLS=l2 (L1 fit -> 11-way MNL refinement, Laplace variance), L3 K32 BM25 iALS on clicks only, L8 K16
  pairwise, L12 HPF K24 (fit reused from `L12_CACHE_DIR` = JOB-magpie-L12's `data/mg_l12_cache` when its k24 file exists),
  L14 a0 (K16 sphere-8 end), L1 = JOB-magpie-1 config (reused from JOB-15's `data_l15/l1` if `L1_CD` is given). L7 is
  optional: on iff `L7_CACHE_DIR` = JOB-magpie-L7's `data/mg_l7_cache` is given (k16f chain caches): P-bar / Q-bar /
  variance traces reused, "lite" columns (P-bar.Q-bar dot / cos / norms / traces / isotropic sd + context + slate-relative;
  the chain's own row accumulators belong to the lineage's rows and are not used); a missing cache file -> the chain runs
  here for that cutoff (same lite columns). Arms: (a) `l9_l2 l9_l3 l9_l8 l9_l12 l9_l14` (+ `l9_l7`) = each lineage alone
  through the L15 head (exposure block + LightGBM 4 x 900 + MNL, probit-rank average); L1 alone is JOB-15's `l15_l1`;
  (b) `l9_pack` = all lineages' columns joined on the same rows (`mg_l9_adapters.py pack`: identical row sets asserted,
  columns that are byte-exact copies of an earlier one on every day dropped, e.g. e_tb / e_dt / i_rimp; about 450
  columns) through the same head with NR=1200. Final: `l9_pack` only, if its gate passes (FINAL=pass).
- needs: the box's K24 caches (auto-detected as in JOB-15; `VDIR= VPRE= FDIR=` override), torch in the .venv,
  data/{train,eval,meta}.npz, adx/pool_rg/pool_r6_rg.npz (the driver exports POOL; L3/L8 read it at import),
  box/kept.json. Optional reuse (all read-only): `L1_CD=<job_l15>/data_l15/l1`, `EXPO_DIR=<job_l15>/box/work/l15`,
  `L12_CACHE_DIR=<job_l12>/data/mg_l12_cache`, `L7_CACHE_DIR=<job_l7>/data/mg_l7_cache` (L7 off without it; `L7=1`
  without it runs a 400-sweep Gibbs chain per cutoff here: hours, do not).
- run (Linux bash):
  ```
  git fetch origin claude-dev loop-magpie; git worktree add ../job_l9 <CLAUDE_DEV_COMMIT>
  for f in mg_head.py mg_l9_adapters.py mg_l9_driver.sh mg_l1_sals.py mg_l2_mnl_box.py mg_l3_clickals.py mg_l7_bpmf.py \
           mg_l8_pairfac.py mg_l12_hpf.py mg_l14_sph.py mg_l11_family.py; do git show <COMMIT>:$f > ../job_l9/$f; done
  cd ../job_l9; export BOX=<box repo root>
  export L1_CD=<job_l15>/data_l15/l1 EXPO_DIR=<job_l15>/box/work/l15                 # if JOB-15 produced them
  export L12_CACHE_DIR=<job_l12>/data/mg_l12_cache L7_CACHE_DIR=<job_l7>/data/mg_l7_cache   # if those jobs ran
  bash mg_l9_driver.sh dry      # compiles, checks the MG_ADAPTERS hook / MODE=lib copies, torch, caches -> DRY_OK
  bash mg_l9_driver.sh smoke    # needs the val cache: every adapter (l1 l2 l3 l7 l8 l12 l14) val days 1-4 (+ final 6-7 if
                                # that cache exists) at SMOKE size (2 sweeps / 1 epoch / 6 iterations, 2,000 events) with
                                # LEAKTEST=1 (refit with every label / non-own slate item / history item at or after the
                                # cutoff randomised, caches bypassed: columns must not move), the L7 lite path, the cache
                                # check (which L7 / L12 lineage caches would be reused), the pack merge, head SMOKE for
                                # l9_pack and l9_l3 -> SMOKE_OK (30-60 min, mostly the col processes + exposure cache)
  nohup bash mg_l9_driver.sh run > box/logs/l9_driver.out 2>&1 &    # resumable
  ```
  Stop and report if dry or smoke fails (paste the `LEAKTEST_OK in N of M` line, any `LEAKTEST FAILED` line and the
  pack's `dropping` line). `run`: val leg (col files for 5-6 lineages x 4 days, CP=8 at once -> pack -> expo -> heads,
  ARM_P=2 -> gate xm and x of each arm from $BOX) and final leg (pack lineages x 7 days -> pack -> expo) concurrently, then
  the final head for `l9_pack` if it passes.
- gate: by the driver from $BOX, `box/gate.py gate --name <arm>xm --val <job>/box/work/l9/<arm>xm_va.npy --val-rows
  <job>/box/work/l9/<arm>_Rva.npy` (also `<arm>x`). Please paste `box/logs/l9_summary.txt` (VAL AUCs, POOL lines with
  within Spearman vs blend / rglgb, SANITY lines, gate folds, the pack's dropped columns, which caches were reused).
  Read `l9_pack` vs the best single arm and vs `l15_l1` (the pack should beat both standalone; the spec expects
  0.805-0.812, within rho 0.88-0.92). If any L-family is already kept, gate `l9_pack` against pool + kept, and also as a
  REPLACEMENT for them (L10). Keep the better passing variant: `gate.py keep --name l9_packxm --val ... --val-rows ...
  --ev <job>/box/work/l9/l1/l9_packxm_ev.npy --ev-rows <job>/box/work/l9/l9_pack_Rev.npy --w <best>`.
- outputs per arm N: `box/work/l9/N{x,m,xm}_va.npy` + `N_Rva.npy` (train-row indices = the cache's Rva),
  `box/work/l9/l1/l9_pack{x,m,xm}_ev.npy` + `l9_pack_Rev.npy` (eval.npz row indices), `N_GATED_{xm,x}`, logs, column
  files in `data_l9/<lin>/` and `data_l9/pack/`. Upload the va/ev/row files and `l9_summary.txt` to box-results.
- resources (estimates; measure on the smoke / first run): col process 3-7 GB (L2: torch refinement 5-7 GB), 15-60 min
  at 4 threads; val leg 20-28 col processes + final leg 35-49, CP=8 per leg (16 at once): < 100 GB, about 2-3 h for the
  col files; pack merge 3-6 GB, minutes; single-lineage heads as JOB-15 (5-8 GB, about 1 h each, ARM_P=2); pack head val
  about 3.4M rows x ~450 + exposure columns: 25-35 GB, LightGBM 4 x 1200 at 16 threads 1.5-2 h + MNL 30-45 min; pack final
  head 6.4M rows: 45-60 GB, 3-4 h. About 6-8 h wall after the caches land (less with L1_CD / EXPO_DIR / L12 reuse).
- leak check: each adapter is its lineage's own fit at c_d (train slates with e_ts < c_d, history with h_ts < c_d; final:
  eval events appended exactly as mg_l1_sals MODE=final, all e_ts >= 27 Jan, dummy labels never fitted) and its own
  columns for scored events with c_d <= e_ts (asserted by mg_head and by the lineage code), adding only the row's own
  slate and its own history with h_ts < c_d (HCUT=1); a reused L7 / L12 / L1 cache is the same lineage fit at the same
  cutoff and mode (pre-cutoff data only; the L7 row accumulators of the lineage's rows are not used); the pack only joins
  per-row columns of the same cache rows (identical row sets asserted); the smoke's LEAKTEST checks every adapter at run
  time with all caches bypassed; exposure columns are the production cache's / expo code's; labels of scored val rows
  are read for log lines only; no eval labels.

## JOB-magpie-L18 [OPEN] L18: honest value of the box's WHOLE kept set: nested greedy over kept.json + every gate_log PASS line, drop-one table with SE, SE rule for autokeep, honest kept_l18.json + CSV (val files only, CPU ~20-40 min)
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- when: NOW, again on 3 Nov evening once the magpie siblings and J3/J4 finals are kept, and once more right BEFORE the
  last upload (same command; it reads whatever box/kept.json and box/gate_log.tsv hold at run time).
- code: loop-magpie@<COMMIT>: `tools/loop/mg_l18_kept_honest.py` (new; also holds the shared loaders L19/L20 import) and
  `tools/loop/mg_gate_nested.py` (L10 file + one additive flag `--bag-weights`; default behaviour unchanged). Reads the
  box's pool/kept/gate_log/train/eval like `box/gate.py`; evaluation only, no model fitting. **Never writes
  box/kept.json** (autokeep owns it): it writes box/kept_l18.json, box_l18_honest.csv, box/l18_kept_audit.md and
  box/work/l18/. Untested (written without running; laptop runs no compute): run the smoke first.
- what: (a) base = r6_rg pool ALONE, candidates = every kept.json family + every PASS line not yet kept (dedup by real
  path): nested greedy (greedy-max 12, 20 reps x 2 outer halves, selection on the train half, scored on the test half)
  = the honest value of "autokeep as a procedure", next to the sum of the autokeep deltas and the joint Caruana.
  (b) drop-one per kept family f: base = pool + (kept minus f), candidate f, 20 reps: f's marginal value vs the OTHER
  kept families with an SE; `--iterate` = backward elimination (drop the worst failing family, recompute). (c) rule: stays
  iff drop-one mean >= +0.00005 AND >= 2 SE -> box/kept_l18.json (same weights) and box_l18_honest.csv (pool + kept_l18,
  fixed weights as `box/gate.py write`, rowid order of submission_r6_rg.csv, values rank/(n+1) in (0,1)); full-val AUC +
  gate.py 4 folds of the autokeep and honest sets. (e) autokeep set vs honest set on the outer halves (joint Caruana, SE)
  + `--bag` rider: Caruana weights averaged over 8 inner halves vs one fit-on-train vs the fixed weights, on the test
  halves, and mean step counts over the train halves (`*.bagw.json`).
- run (box repo root):
  ```
  git fetch origin loop-magpie && mkdir -p tools/loop
  for f in mg_gate_nested.py mg_l18_kept_honest.py; do git show <COMMIT>:tools/loop/$f > tools/loop/$f; done
  # 0. smoke (every gate at mg_gate_nested --smoke size, <= 2 drop-one families, outputs only under box/work/l18_smoke/;
  #    exercises the CSV writer as box/work/l18_smoke/box_l18_honest_smoke.csv). Stop and report if it fails.
  .venv/bin/python -u tools/loop/mg_l18_kept_honest.py --smoke --jobs 16 > l18_smoke.log 2>&1 && echo SMOKE_OK
  # 1. full run
  .venv/bin/python -u tools/loop/mg_l18_kept_honest.py --reps 20 --greedy-max 12 --iterate --bag --jobs 48 > l18_kept.log 2>&1
  ```
- outputs: `box/l18_kept_audit.md` (per family: alone, rho, autokeep delta, single vs pool, drop-one +- SE, joint
  weight, greedy selections, KEEP/DROP; the honest-vs-optimistic summary; both sets' val + folds; autokeep-vs-honest
  and bag lines), `box/kept_l18.json`, `box_l18_honest.csv`, `box/work/l18/` (lists, nested TSVs, logs), `l18_kept.log`.
  Please paste the audit .md and upload it + `box_l18_honest.csv` + the TSVs to box-results. Do NOT copy kept_l18.json
  over kept.json and do not upload the CSV to the board: Luka decides which file is final.
- resources: val files only, < 2 GB per worker (1 BLAS thread). (a) with ~15 candidates: ~20 x (15 x 4 + 12) Caruanas of
  15-30 s = ~12 CPU-h, 15-20 min on 48 processes; (b) ~40 fits per kept family (+ re-rounds with --iterate), ~5 CPU-h;
  (e) minutes. Smoke < 10 min.
- leak check: val labels only, in event halves as the house gate; every selection is made inside an outer train half and
  scored on its test half (that optimism is what it measures); no eval labels; the CSV is a fixed-weight rank blend of
  already-kept finals.

## JOB-magpie-L19 [OPEN] L19: final-pick protocol for the 70% private board: paired public/private SE of file differences from a 30%-row bootstrap of val, P(public confirms d), winner's curse, val->board carry table, written rule (val files only, minutes)
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- when: ANYTIME (minutes); best after JOB-magpie-L18 so the `honest` file exists; rerun with the final CSV pair on 4 Nov.
- code: loop-magpie@<COMMIT>: `tools/loop/mg_l19_pick.py` (new; imports `mg_l18_kept_honest.py`). Evaluation only.
  Untested (written without running; laptop runs no compute): run the smoke first.
- what: fixed-weight rank-blend files over the 479,090 pool val rows (pool; pool + first kept magpie family; pool + kept;
  pool + box/kept_l18.json if present; pool + kept - rglgb; pool + kept + each `--cand`). B = 400 random 30% ROW masks
  (the board split is by row), the same masks for every file: per pair the delta on the 30% subset (public) and on its 70%
  complement (private) -> SE_public / SE_private for the eval board (finite-population + size corrections), P(public
  delta > 0) and P(public and private agree) at true d in {0.00005, 0.0001, 0.0002, 0.0003, 0.0006}, the winner's curse
  of picking the best of n = 2/3/5/10 equal uploads, the val-vs-board carry table typed in from the board history
  (v94/v96h/v97/v100/v101, r6 rglgb step; Luka fills any n/a), and the proposed pick rule.
- rider, FOR LUKA'S DECISION ONLY (`--norg`; not a team file, never upload, never keep): pool without rglgb + kept: val
  with fixed weights renormalised, with full-val Caruana weights, and the house-refit honest cost vs the full set; writes
  `box_norg_LUKA_DECISION_ONLY.csv`. If any other pool family embeds Russ-YANG/hw_comp columns (README: tsfx24g carries
  rglgb columns), add it: `--norg-drop rglgb,tsfx24g`.
- run (box repo root):
  ```
  git fetch origin loop-magpie && mkdir -p tools/loop
  for f in mg_l18_kept_honest.py mg_l19_pick.py; do git show <COMMIT>:tools/loop/$f > tools/loop/$f; done
  # 0. smoke (B = 20, 1 norg rep with 8 steps, box/l19_pick_se_smoke.md, no CSV). Stop and report if it fails.
  .venv/bin/python -u tools/loop/mg_l19_pick.py --smoke --norg --jobs 8 > l19_smoke.log 2>&1 && echo SMOKE_OK
  # 1. full run (add --cand NAME=VA@ROWS for two L1 sibling val files to get their pair)
  .venv/bin/python -u tools/loop/mg_l19_pick.py --B 400 --jobs 16 > l19_pick.log 2>&1
  # 2. optional, ONLY if Luka asks for the licence-safe number / file:
  .venv/bin/python -u tools/loop/mg_l19_pick.py --B 100 --norg --norg-drop rglgb --norg-reps 4 --jobs 16 \
     --out box/l19_pick_se_norg.md > l19_norg.log 2>&1
  ```
- outputs: `box/l19_pick_se.md` (+ `.tsv`, one row per pair), logs; with --norg also `box_norg_LUKA_DECISION_ONLY.csv`.
  Please paste the paired-SE table, the carry table and the rule; upload the .md/.tsv to box-results (the norg CSV goes
  only to Luka, labelled as his decision file).
- resources: < 3 GB, single core for the bootstrap (400 masks x ~6 files x 2 AUCs on 144k/335k rows, ~3-6 min); --norg
  adds 2 full-val Caruanas (~1-2 min each) + 16 half-fits on --jobs processes (minutes).
- leak check: val labels only; no eval labels exist; the row-subset SE is a property of the files' val rankings; nothing
  here changes any score file or kept.json.

## JOB-magpie-L20 [OPEN] L20: basin consolidation: rank average of all magpie siblings that pass the prototype bar (mg_basin + K / estimator sub-baskets), gated vs the best single sibling; zero new fits (seconds + gate minutes)
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- when: AFTER the magpie sibling val files exist and are gated into box/gate_log.tsv (JOB-magpie-2 grid, L6/L8/L12/L14/
  L2/L15 heads); rerun when a new batch lands. Members without a final are averaged on val only and listed: queue their
  MODE=final line (JOB-magpie-2 rule) before the box keeps an arm.
- code: loop-magpie@<COMMIT>: `tools/loop/mg_l20_basin.py` (new; imports `mg_l18_kept_honest.py`, runs
  `mg_gate_nested.py` and `box/gate.py gate`). Rank-averages existing val / ev files only; no model fitting; never writes
  box/kept.json (the keep command is printed for the box to decide). Untested (written without running): smoke first.
- what: members = gate_log rows named mg_* / l<n>_* (never mg_basin*) with alone >= 0.785 and within rho <= 0.90 (newest
  line per val file) + magpie families in kept.json (+ `--member NAME=VA@ROWS`); arms (>= 2 members each): mg_basin
  (equal weight), mg_basin_w (weights alone - 0.78), mg_basin_k (L1 lineage K/config average), mg_basin_est (best member
  per lineage). Each arm: mean of rank/(n+1) columns -> `box/work/l20/<arm>_va.npy` (+ `mg_basin_Rva.npy`) and, when every
  member has a final (kept.json ev, else `<name>_ev.npy` / `_ev_seed*.npy` + `_Rev.npy` under the val dir, ../jobs/*/data/l1,
  data/l1, box/work/*/l1, ../job_*/box/work/*/l1; add `--ev-dir GLOB`), `box/work/l20/l1/<arm>_ev.npy` (+ `mg_basin_Rev.npy`).
  Prints members (alone, rho, lineage, ev), each arm's alone vs its best member and the basin's mutual rho. Gates:
  `box/gate.py gate` per arm (appends to gate_log as usual); mg_gate_nested over [arms + best single sibling], 20 reps,
  base = pool + NON-magpie kept (PAIRED arm minus best sibling per fold) and base = pool + kept.json.
- run (box repo root):
  ```
  git fetch origin loop-magpie && mkdir -p tools/loop
  for f in mg_gate_nested.py mg_l18_kept_honest.py mg_l20_basin.py; do git show <COMMIT>:tools/loop/$f > tools/loop/$f; done
  # 0. smoke (averages + files under box/work/l20_smoke/, nested --smoke, no gate.py call). Stop and report if it fails.
  .venv/bin/python -u tools/loop/mg_l20_basin.py --smoke --jobs 16 > l20_smoke.log 2>&1 && echo SMOKE_OK
  # 1. full run
  .venv/bin/python -u tools/loop/mg_l20_basin.py --reps 20 --jobs 48 > l20_basin.log 2>&1
  ```
- outputs: `l20_basin.log` (members, ARM lines, gate verdicts, nested tables, PAIRED lines), `box/work/l20/` (arm va/ev
  files, row files, `l20_arms.tsv`, nested TSVs, logs). Please paste the ARM, GATE and PAIRED lines and upload
  `box/work/l20/` to box-results. Keep decision: if an arm PASSES and beats the best sibling (PAIRED > 0 at >= 2 SE), the
  box may keep it with the printed `box/gate.py keep` command; whether the members it replaces leave kept.json follows
  JOB-magpie-L18's drop-one table, not this job.
- resources: seconds for the averages (< 3 GB); gate.py per arm ~2-4 min; two nested runs of ~(arms + 1) x 40 + joint
  Caruanas on 48 processes, ~5-10 min each.
- leak check: rank average of existing leak-free score files (each member's own leak argument stands: fit at cutoff c
  reads e_ts < c, h_ts < c; eval scores from the 27 Jan cutoff); val labels only in the gates; no eval labels.

## JOB-magpie-L23 [OPEN] L23: Procrustes-averaged multi-estimator item basin on the 8-sphere (L14 anchor + L8 pairwise + L12 HPF item vectors, sphere-projected, Procrustes-aligned, averaged) -> one L14 ridge user solve + L1 head; pre-test, val arms, gate, final
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- code: loop-magpie@<COMMIT>: `mg_l23_qavg.py` (new, repo root) + a QLOAD env hook in `mg_l14_sph.py` (default off: L14
  behaviour unchanged). Imports `mg_l14_sph`, `mg_l8_pairfac`, `mg_l12_hpf` with MODE=lib (as mg_l9_adapters does). Own
  numpy/scipy, no external code. Untested (written without running; laptop runs no compute): run the smoke first.
- what: at every cutoff, item vectors from three estimators: L14 b0 (K24 signed ALS -> sphere-8, = the kept mg_l14_b0's
  items, the ANCHOR), L8 (pairwise click-minus-skip factorisation, K16) and L12 (HPF K24, log of the item shape ls).
  L8 / L12 are projected like L14 (centre on observed items, top-8 PCs, unit norm), rotated onto L14's axes by orthogonal
  Procrustes over shared items, then averaged (w1 equal, w2 weights = raw within-AUC - 0.75; w1x / w2x without L12),
  renormalised. mg_l14_sph.py then runs with K=8 and QLOAD: it skips its own sweeps, loads those items, re-solves L14's
  ridge users against them, and the L1 head runs unchanged. The pre-test (day 4, before any head) prints the alignment cos
  for each member; the raw within-AUC through the L14 user solve and the within rho vs blend / rglgb / mg_l14_b0 raw for
  each member and each average; and the RULE lines. A member enters only with within-AUC >= 0.775 and alignment cos in
  [0.6, 0.97]. L8 / L12 alone through the same path = the sphere riders.
- run (job worktree, data/ linked to the box's data, `export POOL=<box repo>/adx/pool_rg/pool_r6_rg.npz`;
  `export L14RAW=<JOB-magpie-13 worktree>/data/mg_l14_b0_rawcos_va.npy` (report only); `export
  L12_CACHE_DIR=<JOB-magpie-12 worktree>/data/mg_l12_cache` if it exists (L12 fits reused per cutoff and mode; check with
  `CC_LINS=l12 L12_CACHE_DIR=... .venv/bin/python mg_l9_adapters.py cachecheck`), else leave unset (own CAVI fits)):
  ```
  # 0. smoke (whole chain on the members' smoke settings: L14 SW 2, L8 K8 SW 2, L12 K8 6 iters; 2,000 events; *_smoke
  #    files, not gateable). Run line by line; stop and report at the first failure.
  for m in l14 l8 l12; do SMOKE=1 STEP=qfit QMODE=val MEM=$m FIT_NT=4 .venv/bin/python -u mg_l23_qavg.py > l23_smoke_qv_$m.log 2>&1 & done; wait
  grep -L QFIT_OK l23_smoke_qv_*.log      # must print nothing
  SMOKE=1 STEP=qavg QMODE=val .venv/bin/python -u mg_l23_qavg.py > l23_smoke_qavg_val.log 2>&1
  SMOKE=1 MODE=head INIT=svd K=8 SPH=8 SPH_MODE=end ANC=0.3 WSNC=0.1 WS=0.1 W0=0 LAM=3 NT=8 OUTN=mg_l23_w1 \
    QLOAD='data/mg_l23q/mg_l23_Q8_w1_val_c{c}_smoke.npy' .venv/bin/python -u mg_l14_sph.py > l23_smoke_head.log 2>&1
  for m in l14 l8 l12; do SMOKE=1 STEP=qfit QMODE=final MEM=$m DAYS=6,7 FIT_NT=4 .venv/bin/python -u mg_l23_qavg.py > l23_smoke_qf_$m.log 2>&1 & done; wait
  grep -L QFIT_OK l23_smoke_qf_*.log      # must print nothing
  SMOKE=1 STEP=qavg QMODE=final DAYS=6,7 ARMS=w1 .venv/bin/python -u mg_l23_qavg.py > l23_smoke_qavg_final.log 2>&1
  SMOKE=1 MODE=final INIT=svd K=8 SPH=8 SPH_MODE=end ANC=0.3 WSNC=0.1 WS=0.1 W0=0 LAM=3 NT=8 OUTN=mg_l23_w1 \
    QLOAD='data/mg_l23q/mg_l23_Q8_w1_final_c{c}_smoke.npy' .venv/bin/python -u mg_l14_sph.py > l23_smoke_final.log 2>&1 && echo SMOKE_OK
  # (if the smoke qavg logs "w1: anchor only", the smoke heads still run: the file is the anchor's items)
  # 1. val member fits: 3 members x days 1-4 = 12 independent processes, 8 at a time
  for m in l14 l8 l12; do for d in 1 2 3 4; do echo "$m $d"; done; done | xargs -P 8 -L 1 sh -c \
    'STEP=qfit QMODE=val MEM=$0 DAYS=$1 FIT_NT=2 .venv/bin/python -u mg_l23_qavg.py > l23_qv_$0_d$1.log 2>&1'
  grep -L QFIT_OK l23_qv_*.log            # must print nothing
  # 2. align + average + day-4 PRE-TEST (writes data/mg_l23q/mg_l23_Q8_<arm>_val_c<cut>.npy, mg_l23_qavg_val.json)
  STEP=qavg QMODE=val FIT_NT=8 .venv/bin/python -u mg_l23_qavg.py > l23_qavg_val.log 2>&1
  grep -E "ALIGN .*day 4|PRETEST|RULE|AVG_VS_BEST|ARM |QAVG_OK" l23_qavg_val.log
  # 3. val heads: every arm in the QAVG_OK "heads to run" list (qavg leaves out "anchor only" arms and arms identical to
  #    another) + the member-alone riders l8 / l12. All in parallel.
  for a in w1 w2 w1x w2x l8 l12; do
    grep "QAVG_OK val" l23_qavg_val.log | grep -q "'$a'" || continue
    MODE=head INIT=svd K=8 SPH=8 SPH_MODE=end ANC=0.3 WSNC=0.1 WS=0.1 W0=0 LAM=3 TRDAYS=1,2,3 NR=600 NSEED=2 NT=8 FIT_NT=2 \
      L1REF=$L14RAW OUTN=mg_l23_$a QLOAD="data/mg_l23q/mg_l23_Q8_${a}_val_c{c}.npy" \
      .venv/bin/python -u mg_l14_sph.py > l23_$a.log 2>&1 &
  done; wait
  ```
  (`L1REF` only adds a "vs L1" rho column to the report lines; here it points at b0's raw cos.) Report the ALIGN (day 4),
  PRETEST, RULE, AVG_VS_BEST lines and every `L14 head mg_l23_<arm>` line. Expected: w1 / w2 head 0.809-0.814, rho blend
  0.91-0.93 (b0: 0.80614, rho 0.909). Read AVG_VS_BEST before spending the heads: if every average's raw within-AUC is
  below the l14 anchor's (PRETEST l14, ~0.7925 = b0 raw), run only the l8 / l12 riders and report. Sanity: PRETEST l14
  rho vs b0raw should be ~1.0 (same items, same user solve).
- gate (box repo root), for X in each mg_l23_<arm> that has a val file:
  `python box/gate.py gate --name X --val <job>/data/X_va.npy --val-rows <job>/data/mg_l1_Rva.npy` (base = pool + kept,
  which includes mg_l14_b0). As a b0 replacement (base = pool + kept with b0 removed, the best arm vs b0, paired):
  ```
  mkdir -p box/work/l23 && .venv/bin/python -c "import json; k=json.load(open('box/kept.json')); json.dump([f for f in k if f['name']!='mg_l14_b0'], open('box/work/l23/kept_nob0.json','w'), indent=1)"
  .venv/bin/python -u tools/loop/mg_gate_nested.py --kept box/work/l23/kept_nob0.json --reps 20 --jobs 32 \
    --cand mg_l14_b0=../jobs/m13/data/mg_l14_b0_va.npy@../jobs/m13/data/mg_l1_Rva.npy \
    --cand mg_l23_<best>=<job>/data/mg_l23_<best>_va.npy@<job>/data/mg_l1_Rva.npy \
    --out box/work/l23/nested_nob0.tsv > l23_nested_nob0.log 2>&1
  ```
  (fetch `tools/loop/mg_gate_nested.py` from loop-magpie@<COMMIT> as in JOB-magpie-L20 if the box lacks it). House pass:
  held-out >= +0.00005 with >= 3/4 folds vs pool + kept. The best passing arm has the highest held-out delta among the
  passing arms. If no arm passes vs pool + kept but one beats b0 in the no-b0 run (paired > 0 at >= 2 SE), report it as
  b0's replacement candidate and do not keep both (L18 / coordinator decide).
- final (best passing arm only; X = its arm name, e.g. w1):
  ```
  for m in l14 l8 l12; do for d in 1 2 3 4 5 6 7; do echo "$m $d"; done; done | xargs -P 8 -L 1 sh -c \
    'STEP=qfit QMODE=final MEM=$0 DAYS=$1 FIT_NT=2 .venv/bin/python -u mg_l23_qavg.py > l23_qf_$0_d$1.log 2>&1'
  grep -L QFIT_OK l23_qf_*.log            # must print nothing
  STEP=qavg QMODE=final ARMS=X .venv/bin/python -u mg_l23_qavg.py > l23_qavg_final.log 2>&1
  MODE=final INIT=svd K=8 SPH=8 SPH_MODE=end ANC=0.3 WSNC=0.1 WS=0.1 W0=0 LAM=3 TRDAYS=1,2,3,4,5,6 NR=660 NSEED=2 \
    NT=16 FIT_NT=4 OUTN=mg_l23_X QLOAD='data/mg_l23q/mg_l23_Q8_X_final_c{c}.npy' \
    .venv/bin/python -u mg_l14_sph.py > fin_l23_X.log 2>&1
  ```
  The final qavg uses the members and weights in `mg_l23_qavg_val.json` (no labels). It writes
  `data/l1/mg_l23_X_ev.npy` (eval.npz row order) + `data/l1/mg_l1_Rev.npy`. The final member fits are separate from the
  val ones: final fits also contain the eval users' pre-cutoff history, as in every MODE=final, and the hook asserts the
  file's mode.
- keep: `python box/gate.py keep --name mg_l23_X --val <job>/data/mg_l23_X_va.npy --val-rows <job>/data/mg_l1_Rva.npy
  --ev <job>/data/l1/mg_l23_X_ev.npy --ev-rows <job>/data/l1/mg_l1_Rev.npy` (only on a pass vs pool + kept). After a keep,
  re-gate the next-best L23 arm / the l8 / l12 riders against pool + kept.
- needs: data/train.npz, data/eval.npz, the pool npz; optional L14RAW (mg_l14_b0_rawcos_va.npy) and L12_CACHE_DIR.
- outputs: `data/mg_l23q/` (member P8 files, arm Q8 files per cutoff and mode, `mg_l23_qavg_val.json`),
  `data/mg_l23_<arm>_va.npy` (+ `_rawcos_va.npy`, `_rawdot_va.npy`, `_Rva.npy`), `data/mg_l1_Rva.npy`, final
  `data/l1/mg_l23_X_ev.npy` + `mg_l1_Rev.npy`, logs, gate lines. Upload the va / ev files, the json and logs to box-results.
- resources (estimates; measure on the smoke): qfit per (member, day) 3-4 GB; L14 / L8 10-20 min, L12 CAVI 20-40 min
  (0 with the cache). Val: 12 fits, 8 at a time, ~45-60 min wall, < 32 GB. qavg val: one L14 data load + ~7 user solves
  at K=8, ~4-6 GB, 15-25 min. Heads: up to 6 at K=8, 3-4 GB and 15-20 min each, in parallel (< 25 GB). Final: 21 fits
  (~1-1.5 h wall at 8 parallel, < 32 GB), a minutes-long qavg, then a head (~1 h, 6-8 GB). Smoke < 4 GB per process,
  ~15-25 min in total (full-data fits at smoke sweep counts).
- leak check: every member fit at cutoff c reads only slates with e_ts < c and history with h_ts < c, checked by each
  member's own asserts (L14 / L12: no eval row and no scored slate inside a fit; L8: no eval event in the pair build).
  qfit adds two more asserts: every event scored at c (frames [c, c+1 day), pool >= 24 Jan, eval >= 27 Jan) has
  e_ts >= c, and in final mode the appended eval rows are never inside a fit. Projection, Procrustes rotation and the
  average at c use only the c fits (no labels). The head is L14's: a scored row adds only its own slate and its own
  pre-cutoff history (HCUT=1), and head rows at c' use the c' items. The mode check stops val files from entering a
  final head (and the reverse). Day-4 pool labels set the w2 weights and the member rule: three numbers chosen on
  VAL_DAY=4, the same as picking an arm by its gate. Eval dummy labels never enter a fit or a frame.

## JOB-magpie-L22 [OPEN] **HIGH PRIORITY** L22: the L15 head pack (mg_head.py) on mg_l14_b0's columns (+ control without exposure, + L1 + L14 columns in one head); gate vs pool + kept and with mg_l14_b0 out of the base, final for passing arms
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- why high: JOB-magpie-15 showed the upgraded head on L1's columns + the production exposure block gives `l15_l1xm`
  standalone 0.80160, rho 0.878, gate PASS +0.00015 (4/4), and that it FAILS without the exposure block. mg_l14_b0 is
  the kept, stronger member of the same basin (0.80614 alone); this is the same head on its columns, ~1.5 h val.
- code: recipe = claude-dev@<CLAUDE_DEV_COMMIT> (r5b_expo.py, box/gate.py), **plus six files copied in from
  loop-magpie@<COMMIT>**: `mg_l1_sals.py`, `mg_l11_family.py` (EXPO_ONLY path only, if no exposure cache is reusable),
  `mg_head.py` (+ the MG_ADAPTERS hook since JOB-magpie-15), `mg_l15_driver.sh` (+ L22 arms; default ARMS behaviour
  unchanged), `mg_l9_adapters.py` (adapter `l14` + the column-pack merge), `mg_l14_sph.py` (imported with MODE=lib). No
  existing file is edited; no external code. The new driver paths are untested (laptop runs no compute): dry + smoke first.
- what: arms through the same head as JOB-magpie-15 (TARGETS=all frames on the K24 cache rows + cache exposure columns +
  production exposure block Q11/Q23 + LightGBM 4 x 900 + 11-way MNL, rank-averaged):
  `l15_l14` = L14 b0's columns (`LIN=l14`, `MG_ADAPTERS=mg_l9_adapters`; driver L14CFG = `K=24 SPH=8 SPH_MODE=end W0=0
  ANC=0.3 WSNC=0.1 INIT=svd WS=0.1 LAM=3 SW=20 A=0.3 BIAS=0 IVAR=1 SKAGG=mean`, all explicit: the adapter's own defaults
  are a0/K16 and only fill unset keys; the col files' cfg string carries the K24 TAG, check it in the cols logs);
  `l15_l14_nox` = the same without any exposure column (control); `l15_l1l14` = L1 + L14 columns in ONE head (per day,
  `mg_l9_adapters.py pack` hstacks data_l15/l1 and data_l15/l14 column files on identical rows, drops exact-copy count
  columns; LIN=l1l14).
- needs: the box K24 caches (already there for JOB-magpie-15), torch in .venv, and **JOB-magpie-15's outputs, reused**:
  (a) its L1 column files `../job_l15/data_l15/l1/mg_head_l1_{val,final}_c*.npz` (linked in below; the driver skips any
  col file that exists, so L1 is not refitted); (b) its exposure caches: if JOB-magpie-15 used
  `$BOX/box/work/k24/expo_{val,final}.npz` they are auto-detected; if it built them in `../job_l15/box/work/l15/`, pass
  `EXPO_DIR=$(cd ../job_l15/box/work/l15 && pwd)` (the `production exposure block <path>` line of
  `../job_l15/box/work/l15/l15_l1_val.log` says which). Nothing is rebuilt then; only the 4 + 7 L14 col fits are new.
- run (Linux bash):
  ```
  git fetch origin claude-dev loop-magpie; git worktree add ../job_l22 <CLAUDE_DEV_COMMIT>
  for f in mg_l1_sals.py mg_l11_family.py mg_head.py mg_l15_driver.sh mg_l9_adapters.py mg_l14_sph.py; do
    git show <COMMIT>:$f > ../job_l22/$f; done
  cd ../job_l22; export BOX=<box repo root>
  mkdir -p data_l15; ln -s "$(cd ../job_l15/data_l15/l1 && pwd)" data_l15/l1      # JOB-magpie-15's L1 columns
  export EXPO_DIR=$(cd ../job_l15/box/work/l15 && pwd)                             # only if its expo was built there
  export ARMS="l15_l14 l15_l14_nox l15_l1l14" FINAL_ARMS="l15_l14 l15_l1l14" FINAL=pass CP=7
  bash mg_l15_driver.sh dry                      # -> "L14 [...]" line + DRY_OK
  SMOKE_LIN=l1l14 bash mg_l15_driver.sh smoke    # L1 + L14 cols (SW=2, 2,000 events/cutoff, LEAKTEST=1) val days 1-4
                                                 # (+ final 6-7), SMOKE pack of the val days, head val SMOKE -> SMOKE_OK
  nohup bash mg_l15_driver.sh run > box/logs/l15_driver.out 2>&1 &    # resumable
  ```
  Stop and report if dry or smoke fails (paste the LEAKTEST, `training block`, `L14 MODE lib ... K 24 -> 8` and pack lines).
  If the pack path fails but `l15_l14` smoke is fine (`SMOKE_LIN=l14`), drop `l15_l1l14` from ARMS / FINAL_ARMS and run.
- gate: done by the driver from $BOX vs pool + kept (as JOB-magpie-15): `box/gate.py gate --name <N>{xm,x} --val
  <job>/box/work/l15/<N>{xm,x}_va.npy --val-rows <job>/box/work/l15/<N>_Rva.npy` for each arm; finals only for arms with
  a PASS (FINAL=pass). **Also gate each passing arm with mg_l14_b0 OUT of the base** (it may replace b0): use the box's
  drop-one route (as for L18); if there is none, run gate.py from a scratch dir holding links to `adx/` and `box/gate.py`
  and a copy of `box/kept.json` without mg_l14_b0 (never edit the live kept.json while autokeep runs). Keep rule: keep the
  best passing variant vs pool + kept; if it ALSO passes with b0 dropped and beats b0's own drop-one value, say so
  (replacement candidate; the coordinator decides the swap). Please paste `box/logs/l15_summary.txt` (L14 cfg line, sanity
  AUCs, pack PACK_OK / dropped columns, VAL / POOL lines with within Spearman vs blend and vs mg_l14_b0 if printed,
  SANITY, gate folds) and both gate outputs. SANITY STOP-CHECK (no exposure column in the gain top 20) -> do not keep.
- outputs per arm N: `box/work/l15/N{x,m,xm}_va.npy` + `N_Rva.npy`, `box/work/l15/l1/N{x,m,xm}_ev.npy` + `N_Rev.npy`
  (passing arms), `N_GATED_{xm,x}`, column files `data_l15/l14/`, `data_l15/l1l14/`. Upload va/ev/row files and the summary.
- resources (estimates): L14 K24 col process ~3.3 GB, 20-30 min at 4 threads (val 4 + final 7, CP=7: < 30 GB); pack
  < 2 min/mode, < 4 GB; heads as JOB-magpie-15 (val ~40 min LightGBM + 20-30 min MNL, 6-8 GB; l1l14 ~1.3x columns; final
  12-15 GB ~2 h). ARM_P=2: ~1.5-2 h wall to the val gates, < 4 h with finals.
- leak check: as JOB-magpie-15 + L14: the L14 fit at c_d reads slates with e_ts < c_d and history with h_ts < c_d only
  (final: eval events appended by mg_head.append_eval, dummy labels never fitted; the adapter rebuilds ev_clk from the
  current labels per call); every scored event has e_ts >= c_d (asserted); HCUT=1; the smoke's LEAKTEST covers the L14
  adapter (refit with everything at/after c_d except the scored slates' items randomised, columns must not move); the
  pack only joins per-row columns of identical cache rows (asserted) and adds no data path; exposure columns are the
  production cache's / expo code's; no eval labels.

## JOB-magpie-L25 [OPEN] L25: explicit taste x exposure columns (XPROD=1) in the L15 head on L1's columns, arm `l15_l1xp` (head step only, no col refits); gate vs pool + kept and with l15_l1xm out of the base, final only if it passes
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- why: JOB-magpie-15's `l15_l1xm` (kept) needs the exposure block NEXT TO L1's columns (POOL 0.80160 with, 0.79703
  without), i.e. the GBDT learns taste x exposure interactions with axis-aligned splits. This arm hands the head the
  interaction forms directly. Expected standalone 0.8020-0.8035; P(>= +0.00010 vs pool + kept) ~0.20; it may REPLACE
  l15_l1xm, hence the second gate with l15_l1xm dropped. ~1 h val, ~2 h with the final.
- code: recipe = claude-dev@<CLAUDE_DEV_COMMIT> (r5b_expo.py, box/gate.py), **plus four files copied in from
  loop-magpie@<COMMIT>**: `mg_l1_sals.py`, `mg_l11_family.py` (unused here: both expo caches are reused),
  `mg_head.py` (+ `xprod_cols`, only active with XPROD=1; defaults unchanged), `mg_l15_driver.sh` (+ arm
  `l15_l1xp) LIN=l1 XPROD=1`; default ARMS unchanged). No existing file is edited; no external code. Untested on the
  laptop (no compute there): dry + head smoke first.
- what: `l15_l1xp` = JOB-magpie-15's `l15_l1` head (TARGETS=all frames on the K24 cache rows + cache exposure columns +
  production expo block Q11/Q23 + LightGBM 4 x 900 + 11-way MNL, rank-averaged) plus ~98 XPROD columns: for T in
  `l1_{cosf,dotf,cosf_sm,hmean_cos}` (XPROD_T) and E in `xp_ex_cos, xp_ex1_17, xp_ex_nimp, ui_imp` (XPROD_E; E missing
  from the frame are skipped, the `XPROD: taste [...] x exposure [...]` log line lists what matched), each standardised by
  the TRAINING frame's median / IQR: `T*E`, `T-E` and each one's within-event `_dmax` and `_rk` (names
  `xx_<T>_{mul,sub}_<E>[_dmax|_rk]`), plus raw `xx_l1_cosf_raw_xp_ex_nimp`, `xx_l1_pvar_raw_xp_ex_nimp`. The xx_ columns
  count as exposure in the SANITY line.
- needs (all reused, nothing rebuilt): the box K24 caches; **JOB-magpie-15's L1 column files**
  `../job_l15/data_l15/l1/mg_head_l1_{val,final}_c*.npz` (linked in below; the driver skips existing col files, so no
  L1 refit); **its exposure caches**: val = `$BOX/box/work/k24/expo_val.npz` (auto-detected), final =
  `../job_l15/box/work/l15/expo_final.npz` (via EXPO_DIR, as JOB-magpie-22 did).
- run (Linux bash):
  ```
  git fetch origin claude-dev loop-magpie; git worktree add ../job_l25 <CLAUDE_DEV_COMMIT>
  for f in mg_l1_sals.py mg_l11_family.py mg_head.py mg_l15_driver.sh; do git show <COMMIT>:$f > ../job_l25/$f; done
  cd ../job_l25; export BOX=<box repo root>
  mkdir -p data_l15; ln -s "$(cd ../job_l15/data_l15/l1 && pwd)" data_l15/l1      # JOB-magpie-15's L1 columns
  export EXPO_DIR=$(cd ../job_l15/box/work/l15 && pwd)                             # its expo_final.npz
  export ARMS="l15_l1xp" FINAL_ARMS="l15_l1xp" FINAL=pass ARM_P=1 NT=8 CP=4
  bash mg_l15_driver.sh dry                     # -> DRY_OK
  # head smoke with XPROD on the full L1 col files (20 rounds, 1 seed, 1 MNL epoch; a few minutes):
  VD=$BOX/box/work/k24 VP=v_                    # = the "val cache:" dir and prefix the dry line prints
  env SMOKE=1 XPROD=1 STEP=head LIN=l1 HMODE=val CACHE="$VD" PRE="$VP" \
      CD=data_l15/l1 EXPO="$BOX/box/work/k24/expo_val.npz" OUT=box/work/l15 NAME=l15_xp_smoke NT=8 \
      .venv/bin/python -u mg_head.py > box/logs/l15_xp_smoke.log 2>&1; grep -E "XPROD|frame:|top 30|SANITY|VAL " box/logs/l15_xp_smoke.log
  nohup bash mg_l15_driver.sh run > box/logs/l15_driver.out 2>&1 &    # resumable; val leg first, final only on a PASS
  ```
  Stop and report if the smoke fails or its `XPROD:` line matched no taste or no exposure column. No LEAKTEST run is needed: no column file
  is refitted (JOB-magpie-15's files passed LEAKTEST) and the XPROD columns are row-local functions of them.
- gate: done by the driver from $BOX vs pool + kept: `box/gate.py gate --name l15_l1xp{xm,x} --val
  <job>/box/work/l15/l15_l1xp{xm,x}_va.npy --val-rows <job>/box/work/l15/l15_l1xp_Rva.npy`. **Also gate both with
  l15_l1xm OUT of the base** (replacement test): the box's drop-one route if there is one, else gate.py from a scratch dir
  holding links to `adx/` and `box/gate.py` and a COPY of `box/kept.json` without l15_l1xm (never edit the live kept.json
  while autokeep runs); report l15_l1xm's own drop-one value next to it. The final runs only if a vs-pool+kept gate
  PASSES (FINAL=pass); if it passes only with l15_l1xm dropped, run the final by hand (`FINAL=all bash mg_l15_driver.sh
  run`, resumable: the val leg is skipped by its done marker) and flag it as a replacement candidate (the coordinator
  decides the swap). Keep rule: box rule (>= +0.00010, >= 3/4 folds).
- please paste: `grep -E "XPROD|top 30 by gain|SANITY|VAL |POOL |Spearman GBDT|Maximum resident" box/work/l15/l15_l1xp_val.log`
  (**the top-30 gain line first: are `xx_*` columns in the top 20, and which?**), then standalone vs l15_l1xm (0.80160),
  then both gate outputs with folds, and `box/logs/l15_summary.txt`. SANITY STOP-CHECK -> do not keep.
- outputs: `box/work/l15/l15_l1xp{x,m,xm}_va.npy` + `l15_l1xp_Rva.npy`, (if final) `box/work/l15/l1/l15_l1xp{x,m,xm}_ev.npy`
  + `l15_l1xp_Rev.npy`, `l15_l1xp_GATED_{xm,x}`, the val log. Upload va/ev/row files, the log and the summary.
- resources (estimates): frame grows from 114 to ~212 columns, so head val ~1.8x JOB-magpie-15's (8.2 GB -> ~14 GB,
  ~70-90 min at NT=8); final 16.0 GB -> ~28 GB, ~1.5 h. No col fits, no expo build. ~1.5 h to the val gates, ~3 h with
  the final. If RAM is short: `HEAD_ENV="XPROD_E=^(xp_ex_cos|xp_ex1_17)$"` halves the new block (say so in the report).
- leak check: XPROD columns are products / differences of columns already in the same row (L1 columns: fit at c_d with
  e_ts < c_d, h_ts < c_d, LEAKTEST-checked in JOB-magpie-15; exposure: impressions before the row's cutoff + own slate),
  their within-event dmax / rank use the row's own 10-row slate only, and the standardisation constants (median / IQR)
  come from training-frame rows only (val / eval rows never enter them). No labels in any feature; eval labels never read.

## JOB-magpie-L24 [OPEN] L24: cross-fitted JOINT head over the team pool (family probit ranks + production exposure block + L1 columns in one small LightGBM + MNL), fitted INSIDE each house-gate train half, scored on the held-out half, vs pool + kept; final CSV (val files + JOB-15 columns only, < 1 h)
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- why: the one magpie gain above the noise floor is an INTERACTION (L1 taste next to exposure, L15). The team blend is
  linear in ranks; wasabi W14 / feinmaster A1 show exposure signal survives on top of it. L24 asks whether one small tree
  head over [10 r6_rg family probits + kept family probits (+ event mean / centred) | exposure block | L1 columns] beats
  pool + kept in an HONEST house gate. P(>= +0.00010 net) ~0.4.
- code: loop-magpie@<COMMIT>: `tools/loop/mg_l24_joint.py` (new; reuses mg_gate_nested.py's house folds / Caruana and
  mg_head.py's join rules + MNL, copied, nothing imported). Evaluation + one small model; **never writes box/kept.json or
  box/gate_log.tsv**. Untested (laptop runs no compute): run the smoke first.
- reads (all read-only): `adx/pool_rg/pool_r6_rg.{npz,json}` + `submission_r6_rg.csv`; the kept families from
  `box/kept.json` (default; each family's val/ev files as box/gate.py) **or** `box_pool.npz` + `box_pool.json`
  (`--box-pool`, export_pool.py format: va_/ev_ columns on the pool rows); `data/{train,eval}.npz`; the K24 caches
  `box/work/k24/{v_Rva,v_Xva,v_cols.txt,final_Rev,final_Xev,final_cols.txt}`; exposure caches `box/work/k24/expo_val.npz`
  and JOB-magpie-15's `expo_final.npz` (`<J15>/box/work/l15/`); JOB-magpie-15's L1 column files
  `<J15>/data_l15/l1/mg_head_l1_val_c4.npz` and `mg_head_l1_final_c7.npz`. <J15> = JOB-magpie-15's worktree (kept.json's
  l15_l1xm path says `../jobs/m15`). Optional: Nihal's `fm_exporesid_va.npy` (A1) if on the box (`--a1 VA[@ROWS]`).
- what: features = probit of each family's rank within the set, its event mean and within-event centred value (pool 10 +
  kept), the same for the fixed blend, the per-row family SD; cache XCOLS exposure columns + expo Q11/Q23 block; L1 c4
  columns minus `^l1_(e_tb|e_dt|u_clk|u_skip)$`. Every block joined by row index with an asserted complete join. Arms
  `x` LightGBM (31 leaves, min_data 500, lr 0.03, 300 rounds, ff 0.7, 2 seeds), `m` MNL (3 epochs), `xm` probit avg; all
  fixed in advance. House gate: for each (rep, half) of the box/gate.py event halves (reps 0-1 = gate.py's 2x2, `--reps 4`
  adds 2 more), the stacker is fitted only on the train half (its train-half values for the Caruana refit come from an
  inner 2-fold cross-fit inside the train half), scored on the test half; Caruana 48 refit on the train half for pool +
  kept vs + candidate. Asserted in every fit: no scored event is in the training events. Also: W0 artefact (fixed r6_rg
  blend and fixed pool + kept blend as candidates, same folds) and net = cand - W0; hash-fold cross-fitted stacker for the
  fixed-weight lines (w 1/2/4/8), standalone, within rho vs blend / rglgb; gain top 30 + share by block (L27 proxy: rglgb
  ranks). `--final`: the stacker refit on ALL val rows, applied to the eval inputs (pool ev_<fam>, kept ev files, final
  cache + expo_final + L1 c7), eval mapping check (Spearman vs blend eval ranks, want > 0.99), CSVs. The log states that
  val-trained stacking assumes each family's eval scores are distributed like its val scores (inputs are ranks within
  each set) and prints the largest val -> eval mean shifts of the raw exposure / L1 columns.
- run (box repo root, Linux bash):
  ```
  git fetch origin loop-magpie && mkdir -p tools/loop
  git show <COMMIT>:tools/loop/mg_l24_joint.py > tools/loop/mg_l24_joint.py
  J15=../jobs/m15                                     # JOB-magpie-15 worktree (see kept.json); adjust if elsewhere
  ARGS="--vdir box/work/k24 --vpre v_ --fdir box/work/k24 --expo-val box/work/k24/expo_val.npz
        --expo-final $J15/box/work/l15/expo_final.npz --l1-val $J15/data_l15/l1/mg_head_l1_val_c4.npz
        --l1-final $J15/data_l15/l1/mg_head_l1_final_c7.npz --mnl --out-dir box/work/l24"
  # add: --box-pool box_pool.npz   (instead of kept.json, if preferred)   --a1 <path>/fm_exporesid_va.npy[@ROWS]  (if on the box)
  # 0. smoke: 3,000 events, 1 rep, 50 rounds, 1 MNL epoch, final on all eval rows; outputs suffixed _smoke -> L24_DONE (SMOKE)
  .venv/bin/python -u tools/loop/mg_l24_joint.py $ARGS --smoke --final --jobs 12 --threads 4 > box/logs/l24_smoke.log 2>&1
  # 1. full: 8 house folds + 4 hash folds in parallel, then the final fit
  .venv/bin/python -u tools/loop/mg_l24_joint.py $ARGS --reps 4 --final --jobs 12 --threads 4 > box/logs/l24.log 2>&1
  # 2. (optional control, same command + --no-expo --no-l1 --out-dir box/work/l24_fam --name l24f --csv box_l24f.csv
  #    --csv-blend box_l24f_blend.csv): the scores-only stacker, prices what the two column blocks add
  ```
  Stop and report if the smoke fails (paste the join / assert lines).
- gate / keep: the script's `L24 house:` / `VERDICT` lines ARE the gate (keep bar +0.00010 net of W0, >= 3/4 folds).
  Do NOT run a plain `box/gate.py gate` on `l24*_va.npy` (a hash-fold stacker leaks across house halves). On a PASS only:
  `box/gate.py keep --name l24<arm> --val box/work/l24/l24<arm>_va.npy --val-rows box/work/l24/l24_Rva.npy --ev
  box/work/l24/l1/l24<arm>_ev.npy --ev-rows box/work/l24/l24_Rev.npy --w <w>` quoting the L24 house numbers, and only if
  the eval mapping check is > 0.99. Please paste from `box/logs/l24.log`: the families line, exposure / L1 join lines, the
  house table (W0 lines, per-arm vs pool + kept, net, A1 if run), `L24 house:` / `VERDICT` / `L24 fixed w` lines, hash
  standalone + rho lines, gain top 30 + block shares, FINAL shift and mapping lines.
- outputs: `box/work/l24/l24{x,m,xm}_va.npy` + `l24_Rva.npy` (hash-fold cross-fitted, pool va_rowidx order),
  `box/work/l24/l1/l24{x,m,xm}_ev.npy` + `l24_Rev.npy` (eval.npz row indices, pool ev_rowid order),
  `l24_summary.tsv`, `l24_folds.tsv`, `box_l24_joint.csv` (stacker xm alone) and `box_l24_blend.csv` (pool + kept +
  stacker, train-half Caruana weights averaged over the house folds), rowid order of submission_r6_rg.csv, values in
  (0,1). Upload the TSVs, the log and both CSVs to box-results; do not upload a CSV to the board (Luka decides).
- resources (estimates): features ~480k x ~170 float32 (~0.35 GB, shared by fork); per fold task 3 LightGBM fits on
  <= 240k rows (2 seeds x 300 rounds, ~1-2 min each at 4 threads) + 3 MNL fits (3 epochs, ~2-3 min) + ~8 Caruana refits
  (~20 s each); 12 tasks on 12 processes: ~15-25 min, ~1-1.5 GB per process (< 20 GB). Final: one fit on 480k rows +
  eval features, ~10 min, ~4 GB. Smoke < 5 min.
- leak check: inputs are the families' own val/eval scores (each leak-checked by its job), the exposure block
  (impressions before each row's cutoff + own slate) and L1 c4/c7 columns (fits with e_ts < cutoff); every join is by row
  index with an asserted complete match. Val labels train the stacker only on events disjoint from the events it scores
  (asserted in every fit: inner, house, hash); no hyperparameter, column or arm choice uses a held-out label (all fixed in
  advance); the Caruana weights are fitted on train halves only. The full-val fit is used only for EVAL rows (val labels
  are legitimate training labels for the 27 Jan rows). No eval labels are read.

## JOB-magpie-L28 [OPEN] L28 + L29: (a) `l15_l14h` = the kept l15_l14 head + history-as-exposure columns (feinmaster F1 `ex_cos_B`, gap, within-event centred forms), JOB-magpie-22's L14 b0 column files reused, NSEED=6 MNL_SEEDS=3; (b) `l15_l14c0` = the same head on L14 c0's columns (K8 spherical-every, own col fits); optional rider `l15_l23` (L23 averaged items via QLOAD); gate vs pool + kept (and with l15_l14xm out of the base), finals for passing arms only
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- why: the only magpie gain above the noise floor is L1-basin taste x the production exposure block in one head
  (l15_l14xm kept, +0.00035; without the block -0.00000). (a) feinmaster A1 found that each user's own HISTORY items are
  exposure evidence nobody uses (+0.00020 net as a linear rider on the blend, 4/4); L28 puts it where the head learns
  interactions. Expected standalone 0.8140-0.8155 (l15_l14xm 0.81336), vs pool + kept +0.00005..+0.00018,
  P(>= +0.00010) ~0.35; as the basin's representative (l15_l14xm out) +0.00045..+0.00060. (b) c0 is the one L14
  realisation with a different item geometry (light head 0.80138, rho 0.889 vs blend, 0.847 vs L1); expected
  `l15_l14c0xm` 0.808-0.811, rho 0.915-0.925, vs pool + kept +0.00003..+0.00014, P(>= +0.00010) ~0.25. It must sit as
  its OWN family (the l1l14 pack lesson), hence a separate arm with its own column dir.
- code: recipe = claude-dev@<CLAUDE_DEV_COMMIT> (r5b_expo.py, box/gate.py), **plus seven files copied in from
  loop-magpie@<COMMIT>**: `mg_l1_sals.py`, `mg_l11_family.py` (EXPO_ONLY path only; unused when the expo caches are
  reused), `mg_head.py` (+ `EXPO_EXTRA=<npz>` hook, default off: extra expo columns appended as `xp_<name>` after
  asserting mode and Rtr / Rte equal to the cache's; `EXTRA gain ranks` log line), `mg_l15_driver.sh` (+ arms
  `l15_l14h` (LIN=l14 + EXPOB=1), `l15_l14c0` / `l15_l23` (LIN=l14 with the job's L14CFG); `CDR` is now an env (default
  data_l15); `{mode}` in a lineage cfg -> val|final per column fit; check() refuses an L14CFG / CDR that does not match
  the arm; default ARMS / FINAL_ARMS / paths unchanged), `mg_l9_adapters.py`, `mg_l14_sph.py` (as JOB-magpie-22, + the
  L23 QLOAD hook), **`mg_l28_expoB.py` (new)**. No existing file is edited; no external code (the F1 computation is
  re-implemented from Nihal's `fm_f1_histexpo.py` on loop-feinmaster, read-only). Untested (laptop runs no compute):
  dry + smoke first.
- what (a): `mg_l28_expoB.py` MODE=val|final, on exactly the cache rows (Rtr blocks c_1..c_3 / c_1..c_6, test Rva at C4 /
  final_Rev at C7), at each cutoff c: old = r5b_expo's ex_cos / ex1_17 / ex_nimp (base impressions e_ts < c + target
  slates, SVD k=24); B = the same with each target user's history items (entries of its first target event in the frame
  with h_ts < T0; entries in [T0, c) are already base impressions, coverage printed; entries >= c never read) added to
  the SVD matrix and to the profile sum / count. Columns `exB_cos exB_dot exB_nimp exB_gap (= exB_cos - ex_cos)
  cen_ex_cos cen_exB_cos cen_exB_gap` (cen = minus the 10-row event mean, / training-frame sd), written to
  `box/work/l15/expoB_{val,final}.npz` (Ftr / Ate / names / Rtr / Rte / mode / cen_sd). Built-in checks: the recomputed
  old ex_cos / ex1_17 / ex_nimp must match the head's expo file column by column (corr > 0.999, proves the row
  alignment); exB_nimp >= ex_nimp everywhere and equal for users without extra history; LEAKTEST=1 recomputes block 1
  with every non-target slate item and label at/after c_1 and every history item at/after T0 randomised (columns must
  not move). Head `l15_l14h` = JOB-magpie-22's `l15_l14` + these 7 columns, `HEAD_ENV="NSEED=6 MNL_SEEDS=3"`.
- what (b): `l15_l14c0` = the same head (no extra columns, default NSEED 4 / MNL_SEEDS 1 as l15_l14xm) on L14 c0 columns:
  `L14CFG="MG_ADAPTERS=mg_l9_adapters K=8 SPH=8 SPH_MODE=every W0=0 ANC=0.3 WSNC=0.1 INIT=svd WS=0.1 LAM=3 SW=20 A=0.3
  BIAS=0 IVAR=1 SKAGG=mean"` (JOB-magpie-13's c0 line), `CDR=data_l15c0`; 4 val + 7 final col fits.
  Rider `l15_l23` ONLY if JOB-magpie-21's PRETEST says an L23 average beats b0 raw AND its Q8 files exist for that arm
  (val days 1-4; final days 1-7 = JOB-21's final qfit + `STEP=qavg QMODE=final ARMS=<arm>` run first):
  `L14CFG="MG_ADAPTERS=mg_l9_adapters K=8 SPH=8 SPH_MODE=end W0=0 ANC=0.3 WSNC=0.1 INIT=svd WS=0.1 LAM=3 SW=20 A=0.3
  BIAS=0 IVAR=1 SKAGG=mean QLOAD=<job_l23 abs path>/data/mg_l23q/mg_l23_Q8_<arm>_{mode}_c{c}.npy"`, `CDR=data_l15l23`
  (`{mode}` is filled by the driver, `{c}` by mg_l14_sph).
- needs: the box K24 caches; torch in .venv; **JOB-magpie-22's L14 b0 column files**
  `../job_l22/data_l15/l14/mg_head_l14_{val,final}_c*.npz` (linked below: no b0 refit); the expo caches JOB-magpie-22
  used (val `$BOX/box/work/k24/expo_val.npz`, auto-detected; final `../job_l15/box/work/l15/expo_final.npz` via EXPO_DIR).
- run (Linux bash; the two `run`s may go in parallel from the same worktree: separate column dirs and logs, the expo
  files are only read, expoB is built by (a) only, under flock):
  ```
  git fetch origin claude-dev loop-magpie; git worktree add ../job_l28 <CLAUDE_DEV_COMMIT>
  for f in mg_l1_sals.py mg_l11_family.py mg_head.py mg_l15_driver.sh mg_l9_adapters.py mg_l14_sph.py mg_l28_expoB.py; do
    git show <COMMIT>:$f > ../job_l28/$f; done
  cd ../job_l28; export BOX=<box repo root>
  mkdir -p data_l15; ln -s "$(cd ../job_l22/data_l15/l14 && pwd)" data_l15/l14     # JOB-magpie-22's b0 columns
  export EXPO_DIR=$(cd ../job_l15/box/work/l15 && pwd)                               # its expo_final.npz
  # (a) L28
  ARMS=l15_l14h FINAL_ARMS=l15_l14h bash mg_l15_driver.sh dry            # -> L14 [... K=24 ... end ...] + DRY_OK
  ARMS=l15_l14h FINAL_ARMS=l15_l14h SMOKE_LIN=l14 SMOKE_EXPOB=1 bash mg_l15_driver.sh smoke
      # b0 smoke cols (SW=2, 2,000 events, LEAKTEST=1) into data_l15_smoke/l14, then the FULL expoB val build with its
      # LEAKTEST (reused by the run), then the head smoke with EXPO_EXTRA -> SMOKE_OK
  ARMS=l15_l14h FINAL_ARMS=l15_l14h FINAL=pass ARM_P=1 NT=8 CP=4 HEAD_ENV="NSEED=6 MNL_SEEDS=3" \
      nohup bash mg_l15_driver.sh run > box/logs/l15_driver_l28.out 2>&1 &
  # (b) L29
  export C0CFG="MG_ADAPTERS=mg_l9_adapters K=8 SPH=8 SPH_MODE=every W0=0 ANC=0.3 WSNC=0.1 INIT=svd WS=0.1 LAM=3 SW=20 A=0.3 BIAS=0 IVAR=1 SKAGG=mean"
  L14CFG="$C0CFG" CDR=data_l15c0 ARMS=l15_l14c0 FINAL_ARMS=l15_l14c0 bash mg_l15_driver.sh dry
  L14CFG="$C0CFG" CDR=data_l15c0 ARMS=l15_l14c0 FINAL_ARMS=l15_l14c0 SMOKE_LIN=l14 bash mg_l15_driver.sh smoke
      # c0 smoke cols (LEAKTEST=1) into data_l15c0_smoke/l14, head smoke log box/logs/l15_smoke_head_data_l15c0.log
  L14CFG="$C0CFG" CDR=data_l15c0 ARMS=l15_l14c0 FINAL_ARMS=l15_l14c0 FINAL=pass ARM_P=1 NT=8 CP=4 \
      nohup bash mg_l15_driver.sh run > box/logs/l15_driver_l29.out 2>&1 &
  # rider (only on the condition above): L14CFG="<rider line>" CDR=data_l15l23 ARMS=l15_l23 FINAL_ARMS=l15_l23, then
  #   dry / smoke / run exactly as (b) (smoke final cols need the _final_ Q8 files; without them the smoke fails there)
  ```
  Stop and report at the first dry / smoke failure. Paste from the smokes: the cols `LEAKTEST_OK` count and the
  `L14 MODE lib ... K 24 -> 8 SPH 8 end` (a) / `K 8 -> 8 SPH 8 every` (b) lines; from `box/work/l15/expoB_val.log` the
  `cut`, `corr(ex_cos, exB_cos)`, `EXPO check` (corr must be > 0.999; if it fails the expo file was built on other rows
  or another base set: stop, and do not lower EXPO_CORR_MIN without saying so), `LEAKTEST_OK` and `EXPOB_OK` lines; from
  the head smoke the `extra exposure block` and `EXTRA gain ranks` lines.
- gate: the driver gates `<N>{xm,x}` vs pool + kept from $BOX (`box/gate.py gate --name <N>{xm,x} --val
  <job>/box/work/l15/<N>{xm,x}_va.npy --val-rows <job>/box/work/l15/<N>_Rva.npy`). By hand in addition, for
  **l15_l14h{xm,x} and l15_l14c0{xm,x} with l15_l14xm OUT of the base** (replacement test: should either be the basin's
  representative instead?): gate.py from a scratch dir holding links to `adx/` and `box/gate.py` and a COPY of
  `box/kept.json` without l15_l14xm (`python -c "import json; k=json.load(open('box/kept.json')); json.dump([f for f in k
  if f['name']!='l15_l14xm'], open('<scratch>/box/kept.json','w'), indent=1)"`); never edit the live kept.json while
  autokeep runs; report l15_l14xm's own drop-one value next to it. Optional, if the box has Nihal's A1 payload unpacked
  (`fm_exporesid_va.npy` + `fm_pool_rva.npy`): the same l15_l14h gate with A1 added to a scratch kept list (overlap
  check). Keep rule (box): >= +0.00010, >= 3/4 folds vs pool + kept. An arm that passes ONLY with l15_l14xm dropped is not
  kept: run its final by hand (`FINAL=all`, same env, resumable: the val leg is skipped by its done marker) and flag it
  as a replacement candidate (the coordinator decides the swap).
- please paste, per arm, in this order: (1) `grep -E "extra exposure|top 30 by gain|EXTRA gain|SANITY"
  box/work/l15/l15_l14h_val.log` (**are exB_* / cen_* in the gain top 30?** if none is, the information is already
  absorbed by the block: say so); (2) the VAL / POOL lines (standalone vs l15_l14xm 0.81336, rho vs blend, GBDT vs MNL
  Spearman); (3) all gate outputs with folds; (4) `box/logs/l15_summary.txt` (L28) and
  `box/logs/l15_summary_data_l15c0.txt` (L29). SANITY STOP-CHECK -> do not keep.
- outputs: `box/work/l15/expoB_{val,final}.npz` + logs; per arm N in {l15_l14h, l15_l14c0[, l15_l23]}:
  `box/work/l15/N{x,m,xm}_va.npy` + `N_Rva.npy`, `N_GATED_{xm,x}`; finals (passing arms only, FINAL=pass)
  `box/work/l15/l1/N{x,m,xm}_ev.npy` + `N_Rev.npy`; c0 column files `data_l15c0/l14/`. Upload va / ev / row files, the
  expoB logs and both summaries.
- resources (estimates): expoB build = 2 SVDs (k=24, 54k x 50k) per cutoff (+2 for the LEAKTEST): val ~20-30 min, final
  ~30-40 min, < 8 GB. l15_l14h head val ~50-60 min (6 GBDT seeds + 3 MNL seeds; JOB-22's l15_l14 was ~30 min / 9.3 GB),
  ~10 GB; final ~90 min, ~19 GB. c0 col fits 11 x ~15 min at K8 (~2.5 GB each, CP=4 -> ~45 min), head val ~30 min 9 GB,
  final ~55 min 18 GB. Both legs in parallel: < 35 GB peak, ~2.5-3 h wall to both finals.
- leak check: expoB at cutoff c reads base impressions with e_ts < c (labels never read), the target rows' own slates
  (production rule) and the target user's history entries with h_ts < T0 <= c (asserted < c; entries >= c are never
  read, HCUT=1); eval history is entirely < C7. The cen sd is a training-frame constant; within-event centring uses the
  row's own 10-row slate. The builder's LEAKTEST (smoke) randomises every non-target slate item and label at/after c_1
  and every history item at/after T0 and asserts identical columns; the expo-file match proves the row join, and the
  head asserts expoB's Rtr / Rte equal the cache's. c0 / L23 column fits at c_d read slates e_ts < c_d and history
  h_ts < c_d only (cols LEAKTEST in each smoke); every scored event has e_ts >= c_d (asserted); L23 QLOAD files come
  from fits at the same cutoff and mode (the driver refuses a QLOAD template that does not resolve to `_<mode>_c`).
  No eval labels are read.

## JOB-magpie-L32 [OPEN] L32: licence-safe fallback FOR LUKA'S DECISION ONLY: r6_rg pool minus Russ-YANG-derived columns (rglgb, tsfx24g) + kept minus {rgxe, rggen}, honest Caruana refit, nested greedy re-admission over every gate_log val file, box_norg_LUKA_DECISION_ONLY.csv (NOT for autokeep, NOT uploaded by the box)
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- why: the licence answer for rglgb / rgxe / rggen is open and Phase One ends in ~1.5 days; if it goes against us on
  4 Nov there is no time to build. L19 measured norg_fixed -0.00015 vs pool + kept; a refit (basin families take
  rglgb's weight) and re-admitting families absorbed while rglgb / rgxe were present (l11_bb, l15_l1l14xm, l9_packxm,
  l15_l1m, ...) should shrink it. Deliverable: the honest licence cost vs the r7joint refit set and one ready CSV.
- code: loop-magpie@<COMMIT>: `tools/loop/mg_l32_norg.py` (new; imports loaders / Caruana from
  `tools/loop/mg_l18_kept_honest.py`, runs `tools/loop/mg_gate_nested.py` as a subprocess). Weights only, no model
  fitting. **Only reads box/kept.json** (asserted: no output path equals it); never writes box/gate_log.tsv (the nested
  run gets no --gate-log). Untested (laptop runs no compute): run the smoke first.
- reads (read-only): `adx/pool_rg/pool_r6_rg.{npz,json}` + `submission_r6_rg.csv`, `box/kept.json`, `box/gate_log.tsv`,
  `data/{train,eval}.npz`, `data/s4_Rva.npy`, every gate_log val file + its row file, eval files of re-admitted families
  (looked up as `<dir>/l1/<stem>_ev.npy`, `<dir>/<stem>_ev.npy`, `<dir>/ev_<stem>.npy`, then the same relative path in a
  sibling `../jobs/*` worktree; rows `<stem>_Rev.npy` by stem, `final_Rev.npy`, a lone `*_Rev.npy`, length-checked),
  `box_r7joint_refit.csv` (rank corr only).
- what: strict drop list `rglgb,tsfx24g,rgxe,rggen` (regex on pool columns, kept names and candidate names; so
  wasabi_tsfx24g_* is out too); other teams' J6 code (`^riaz_,^atu,^h1di_`) also excluded from re-admission. (1) writes
  `box/work/l32/{pool_norg,kept_norg}.json`; (2) candidates = every gate_log line, dedup by real path, minus kept /
  dropped / raw / no-eval-file -> `mg_gate_nested.py --nested-mode greedy --greedy-max 6 --reps 20 --nested-reps 10
  --inner-reps 2` vs that base; re-admitted = picked in >= 15/20 nested outer folds; (3) on the same outer event halves
  (reps 0-1 = gate.py's folds): Caruana-48 fit on train halves for r7 (pool + all kept), norg, norg + re-admitted, pool;
  paired deltas vs each other and vs r6_rg fixed, mean +- SE (40 folds); (4) full-val Caruana-48 over norg + re-admitted
  -> CSV, with an eval-mapping guard per re-admitted family (val vs eval rank corr with the base blend, |diff| > 0.03 =
  STOP, no CSV); (5) paired public / private SE (L19 formulas, B = 400) of the file vs the r7 refit and vs r6_rg.
- run (box repo root, Linux bash):
  ```
  git fetch origin loop-magpie && mkdir -p tools/loop
  for f in mg_l32_norg.py mg_l18_kept_honest.py mg_gate_nested.py; do
    git show <COMMIT>:tools/loop/$f > tools/loop/$f; done
  # 0. smoke (2 candidates, 2 reps, 16 steps, B 20; everything under box/work/l32_smoke/, smoke CSV there) -> L32_DONE (SMOKE)
  python tools/loop/mg_l32_norg.py --smoke --jobs 8 2>&1 | tee box/logs/l32_smoke.log
  # 1. strict (the file Luka decides on)
  nohup python tools/loop/mg_l32_norg.py --jobs 48 > box/logs/l32_norg.log 2>&1 &
  # 2. only after 1 finishes, if time allows: lenient list (tsfx24g stays in), second file only if it beats strict by > +0.00005
  nohup python tools/loop/mg_l32_norg.py --lenient --jobs 48 > box/logs/l32_norg_lenient.log 2>&1 &
  ```
  If the eval-mapping guard STOPs or a re-admitted family has no eval file: paste the guard table and
  `box/work/l32/cands_skipped.tsv`; the fix is `--ev-map <file>` (lines `name ev_path ev_rows`) and rerun with
  `--skip-nested` (reuses the nested TSV). Do not use --force-ev without checking the mapping by hand.
- please paste: the "pool columns dropped / kept families dropped" line; the held-out table (all 7 rows); the
  re-admission section (nested greedy outer +- SE, the candidate table, the re-admitted list); the full-val weights and
  the CSV line (rank corr vs r6_rg and vs box_r7joint_refit.csv); the guard table; the paired SE table. Attach
  `box/l32_norg_LUKA_DECISION_ONLY.md` and `box/work/l32/{heldout.tsv,nested_readmit*.tsv,cands_skipped.tsv}`.
- outputs: `box_norg_LUKA_DECISION_ONLY.csv` + `box_norg_LUKA_DECISION_ONLY.csv.NOTICE.txt` (rowid order of
  submission_r6_rg.csv, values in (0,1)), `box/l32_norg_LUKA_DECISION_ONLY.md`, `box/work/l32/` (jsons, lists, TSVs, logs);
  `_lenient` variants for step 2. **FOR LUKA'S DECISION ONLY: do not put this CSV in box-candidates, do not autokeep,
  do not upload it to the board. Hand the paths to Luka; he decides.** box/kept.json must be unchanged afterwards
  (`git diff --stat box/kept.json` empty).
- resources (estimates): val files only, < 2 GB per worker. Nested greedy ~60-80 candidates x 10 nested reps x 4 inner
  folds per round, most folds stop after 1-3 rounds: ~25-35 CPU-h -> ~40-60 min on 48 processes (if short:
  `--nested-reps 5 --greedy-max 4` halves it); held-out 4 sets x 40 folds + 2 full-val fits ~5 min; bootstrap ~3 min.
- leak check: val labels only, in event halves; re-admission is selected inside the outer train halves (inner halves)
  and scored on the test halves (the honest number is the nested outer delta; the norg_adm-vs-norg held-out line is
  marked optimistic because the re-admitted set was chosen over all folds); no eval labels exist or are read; the CSV
  blends already-built eval columns of our own families with no Russ-YANG code or columns (strict list).

## JOB-magpie-L31 [OPEN] L31 + L33: honest blend-weighting bake-off on the r7joint set (fit / bag / shrink Caruana, 48/96/192 steps, rank vs probit, all vs L18-honest vs stability-selected columns, all on the SAME 40 nested outer test halves) + refit risk audit (optimism, rglgb->rgxe swap arm, e_ts early/late cross-fit, L19 paired SE); writes `box_r7joint_bag.csv` only if a recipe beats the single refit or the audit fails (val files only, CPU ~25-40 min)
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- when: NOW (decides how the final file's weights are fit). **Rerun the same command when the rgxe seeds 1+2 bag
  (box/drivers/j8_seeds.sh) replaces the rgxe column in kept.json**: the cache is keyed by a column fingerprint, so it
  refits everything automatically, and the refit file must be redone then anyway.
- code: loop-magpie@<COMMIT>: `tools/loop/mg_l31_blendbake.py` (new; imports Box / auc / caruana from
  `tools/loop/mg_l18_kept_honest.py`, folds identical to `tools/loop/mg_gate_nested.py`). Reads the box's
  adx/pool_rg/pool_r6_rg.{npz,json}, box/kept.json, data/train.npz (r_ev, e_ts), data/eval.npz like `box/gate.py`.
  Weights only, no model fitting. Never writes box/kept.json and changes no box/ file (the queue's refit_write.py flags
  are not needed: the full-val write step is inside this script). Untested (written without running; the laptop runs no
  compute): run the smoke first.
- what: base = r6_rg pool + the J8 r7joint kept families (`--fams` default mg_l1b,k20r5lw6g,mg_l14_b0,l15_l1xm,
  l15_l14xm,rggen,rgxe; `--fams all` = every kept.json family). One Caruana path of 192 steps per (transform, column
  set, fold); 48/96 = prefixes. 20 reps x 2 outer event halves, 8 inner halves per outer train half. Arms: fit / bag
  (mean of the 8 inner fits of THIS train half) x 48/96/192 x {rank all, rank honest (pool + l15_l14xm, rggen, rgxe),
  probit all, rank stable (>= 2 steps in >= 6/8 inner fits, selected inside the fold)}, shrink toward the fixed weights
  (lam .25/.5/.75, fit and bag), fixed, swap (fixed with rglgb's weight moved to rgxe). Table: mean delta vs R
  (= fit48_rank_all, the box/refit_write.py recipe applied nested) and vs fixed, SE across reps, folds > 0; pick rule
  (best mean with mean - 1 SE > 0 vs R; ties -> bag). L33: optimism of R (train-test gap minus fixed's), in-sample vs
  honest full-val number, swap-arm carry, e_ts early->late / late->early Caruana-48 vs fixed + weight drift vs random
  halves, L19 paired 30/70 bootstrap refit vs fixed (B 400); written verdict per L33's rule. `--write` fits the chosen
  recipe on full val (bag = 16 random val event halves) and writes `box_r7joint_bag.csv` (rowid order of
  submission_r6_rg.csv, rank/(n+1) in (0,1)) + rank corr and paired L19 SE vs box_r7joint_refit.csv. If every arm is
  within +-0.00003 of R and the audit passes it writes NOTHING ("single refit is enough").
- run (box repo root):
  ```
  git fetch origin loop-magpie && mkdir -p tools/loop
  for f in mg_l18_kept_honest.py mg_l31_blendbake.py; do git show <COMMIT>:tools/loop/$f > tools/loop/$f; done
  # 0. smoke: 2 reps, 1 inner rep, steps 24/48, 2 write halves, B 20; asserts the path prefix equals the house Caruana;
  #    outputs only under box/work/l31_smoke/ (exercises the CSV writer there). Stop and report if it fails.
  .venv/bin/python -u tools/loop/mg_l31_blendbake.py --smoke --write --force-write --jobs 16 > l31_smoke.log 2>&1 && echo SMOKE_OK
  # 1. full run (time short: add --inner-reps 2 --no-probit, roughly halves it)
  .venv/bin/python -u tools/loop/mg_l31_blendbake.py --write --jobs 48 > l31_blendbake.log 2>&1
  ```
- outputs: `box/l31_blendbake.md` + `.tsv` (arm table, pick, stable-set survival shares), `box/l33_refit_risk.md`
  (four checks + verdict), `box/work/l31/paths.npz` (path cache; a rerun with other flags reuses it), and
  `box_r7joint_bag.csv` only when the rule says so (or `--recipe <arm>` to force a named arm). Please paste both .md
  files and the last 3 lines of the log (`Write:`, `VERDICT`, `wrote`); upload the .md/.tsv (+ the CSV if written) to
  box-results. Do not upload the CSV to the board and do not touch kept.json: Luka picks the final file.
- resources: val files only, < 1.5 GB per worker (1 BLAS thread). ~1,450 paths x 192 steps (outer ~75 s, inner ~35 s)
  ~ 16 CPU-h -> 25-40 min on 48 processes; write step 16 half fits ~3 min; bootstrap ~3 min. Smoke < 10 min.
- leak check: val labels only, in event halves as the house gate; every weight / column selection is made inside an
  outer train half (or its inner halves) and scored on its test half; the temporal split uses val e_ts only; the
  full-val fit only writes the CSV from already-kept eval columns (no eval labels exist).

## JOB-magpie-B2 [OPEN] B2: between-event audit of the shipped refit blend (box_r7joint_refit = r6_rg pool + r7joint kept incl. l15_l14xm, rggen, rgxe, Caruana-48 refit): honest rebuild on house folds, cross-fit lambda scan, S_e has-click AUC, cohort calibration, pair decomposition, with a stop rule (val files only, ~10 min)
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- when: NOW (10 min; decides whether any between-event work is left for the shipped file; BIGSTEP.md §2 B2).
- code: loop-magpie@<COMMIT>: `tools/loop/mg_b2_between.py` (new; imports Box / auc / caruana from
  `tools/loop/mg_l18_kept_honest.py`; column set and loading as `tools/loop/mg_l31_blendbake.py`). Reads the box's
  adx/pool_rg/pool_r6_rg.{npz,json}, box/kept.json, data/train.npz, data/eval.npz (cohort features), and
  box_r7joint_refit.csv (rank-corr check only). Evaluation only; never writes box/kept.json or any CSV. Untested
  (written without running; the laptop runs no compute): run the smoke first.
- what: blend = r6_rg pool + `--fams` r7joint (mg_l1b,k20r5lw6g,mg_l14_b0,l15_l1xm,l15_l14xm,rggen,rgxe). Caruana-48
  (house rule) fitted on each house train half (box/gate.py folds: default_rng(0), 2 reps x 2 event halves), scored on
  the test half; plus the full-val in-sample refit (expect ~0.8183) and the rank corr of its eval blend vs
  box_r7joint_refit.csv (should be ~1.0 = the shipped blend rebuilt). On every test half, for the honest refit and two
  references (fixed-weight r7joint, r6_rg pool alone): (a) global + within AUC; (b) isotonic p(s) cross-fitted on 2
  inner event halves, S_e = sum p, has-click AUC of S_e (pool ref 0.6737); (c) lambda scan of log q + lambda log S_e,
  lambda in {0.6,0.8,0.9,1.0,1.1,1.2,1.5} chosen on one inner half, scored on the other (8 directions); (d) cohort
  calibration (mean S_e vs has-click rate) for u_imp = 0 / h_len = 0 / h 1-4 / delay >= 48 h / u_imp >= 300 / 0,1,2+
  in-history candidates / fold-in-only users / events with rgxe mean-filled rows; (e) pair decomposition (same-event,
  pos vs no-click-event rows, pos vs other clicked-event skips; shares x AUCs = global). Stop rule printed as
  PASS/FAIL (PASS = something to build): lambda* gain >= +0.0003; a cohort >= 2% of events with |delta| >= 0.03;
  S_e AUC < 0.670.
- run (box repo root):
  ```
  git fetch origin loop-magpie && mkdir -p tools/loop
  for f in mg_l18_kept_honest.py mg_b2_between.py; do git show <COMMIT>:tools/loop/$f > tools/loop/$f; done
  # 0. smoke: 6,000 random val events, 8 Caruana steps; outputs only under box/work/b2_smoke/. Stop and report if it fails.
  .venv/bin/python -u tools/loop/mg_b2_between.py --smoke --jobs 5 > b2_smoke.log 2>&1 && echo SMOKE_OK
  # 1. full run
  .venv/bin/python -u tools/loop/mg_b2_between.py --jobs 5 > b2_between.log 2>&1
  ```
- outputs: `box/b2_between.md` (rebuild line, AUC table, lambda scan, cohort table, pair decomposition, stop rule),
  `box/work/b2/{b2_scan,b2_cohorts,b2_pairs}.tsv`. Please paste `box/b2_between.md` and the last 2 lines of the log
  (`VERDICT B2`, `wrote`); upload the .md and the TSVs to box-results. Nothing to upload to the board; kept.json
  unchanged (`git diff --stat box/kept.json` empty).
- resources: val files only, < 2 GB. 5 Caruana-48 fits (4 half + 1 full, ~1.5-3 min each, parallel on 5 processes),
  12 isotonic cross-fits + scans ~2 min, eval columns for the rank-corr check ~1 min: ~10 min total. Smoke < 2 min.
- leak check: val labels only; weights fit on the house train half and scored on the test half; isotonic and lambda
  cross-fitted by event inside the test half; cohort features use pre-cutoff impressions/clicks and the event's own
  history only; no eval labels exist or are read; nothing written to kept.json or any CSV.

## JOB-magpie-B1 [OPEN] B1 pre-test: out-of-fold full-window item vectors for the TRAINING frames (5 event folds + 5 user folds at the split end) vs as-of-cutoff vectors, VAL_DAY=4, one light LightGBM; val frame unchanged (asserted byte-identical); PASS/BOMB/DEAD verdict (measurement only, ~1-1.5 h)
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- **RULE FLAG (read first).** The OOF arms' training rows use labels AFTER their own cutoff (other events before the
  split end C4; never the row's own event's fold, never a val/eval label). That crosses the team's self-imposed "labels
  strictly before each row's cutoff" rule for TRAINING rows. This job is a val-mode MEASUREMENT only. No final/eval
  build with FT_OOF may run without Luka's explicit OK (pipeline.py exits in final mode unless B1_LUKA_OK=1; nothing
  in this job sets it). The flag is printed at the top of the driver output, the pipeline logs and the summary.
- code: loop-magpie@<COMMIT>: `mg_b1_oof_ft.py`, `mg_b1_eval.py`, `mg_b1_driver.sh` (new) + an additive hook in
  `pipeline.py` (`FT_OOF` / `FT_VALSWAP`, default off: with both unset build() never takes the new path). Runs from a
  loop-magpie worktree (this branch's pipeline.py: plain fine-tune, no SPHFIT, so claude-dev's sphfit/log-FT are not
  used). claude-dev@<CLAUDE_DEV_COMMIT> is only needed for the build-if-PASS follow-up (port the hook there). Untested
  (written without running; the laptop runs no compute): run dry and smoke first.
- what: BIGSTEP.md §2 B1. Control = the pipeline's normal path with the spec's flags (`VAL_DAY=4 K_SVD=14 FT=1 SPH=1
  KAPPA=1 POST=1 POST_ITEM=1 POST_FIT=1 PSKIP=1 UCU=1 RATES=1 NOCAL=1 OE=1 EV=1 BAG=0`, FT_EPOCHS 8, FT_LOGW 0):
  training frames c = day 1..3 use `ft_c{day}_k14_r0.4_c0.35_e8.npz`. Arm `b1e` (FT_OOF=mg_oof): 5 fits at C4 =
  build_ft.py 4 with fold f = train event index % 5 removed (its slate examples, its clicked rows' click-log entries
  keyed (user, item, minute), the same keys inside the remaining events' 20-click histories, SVD init on the remaining
  log); each training row gets the fit that excludes its own event's fold; user-side inputs (click log, skips, history)
  stay as of c; sphere projection / Rocchio / posterior / UCU / OE recomputed from that fold's V inside build(). Arm
  `b1u` (FT_OOF=mg_oofu): users hashed into 5 folds, a fold's fit drops all its users' events and their click-log
  entries in [T0, C4) (warm-up kept) = the repeat-asymmetry bound. Sanity row `b1s`: control model scored on a val
  frame built with day-3 ft vectors. Val frame (c = C4, 47,909 events) = the normal all-data day-4 file for every arm.
  Eval: one light LightGBM per arm (lr 0.05, 63 leaves, 600 rounds fixed, no early stopping on val, 2 seeds averaged,
  same params), global + within-event AUC, paired event bootstrap (200 draws). The pipeline's own ES LightGBM AUC per
  arm is printed too (secondary).
- run (job worktree = loop-magpie@<COMMIT>; BOX = the box repo root with .venv and data/{train,eval,meta}.npz):
  ```
  BOX=<box repo> bash mg_b1_driver.sh dry     # DRY_OK
  BOX=<box repo> bash mg_b1_driver.sh smoke   # FT_EPOCHS=1: ctl day 3/4 + 5 event folds + hookcheck -> SMOKE_OK. Stop and report if not.
  BOX=<box repo> nohup bash mg_b1_driver.sh run > box/logs/b1_driver.out 2>&1 &
  ```
  Env: P=8 parallel fits (FT_T=4 BLAS threads each), PIPE_P=3 pipelines at once, NT=16 LightGBM threads, USERFOLD=1,
  LINK_CTRL=1 to link the box's cached `data/ft_c*_k14_r0.4_c0.35_e8.npz` instead of rebuilding them (default:
  rebuild in box/work/b1 with the worktree's code). Resumable (skips existing files).
- asserts: fold files consistent (same ev_fold / mode / cut = C4); every training event in a fold and < C4; merged
  OOF rows == the normal path's row order; hookcheck (4,000 day-3 events + 500 val events): non-taste columns equal,
  taste columns differ, val frame under FT_OOF identical to the normal path, FT_VALSWAP val frame differs -> HOOK_OK;
  eval: **val frame of b1e/b1u byte-identical to the control's** (hard stop otherwise, with per-column max |d|),
  Rva/yva/Rtr/ytr/cols identical, training frames differ only in taste columns (warning if a non-taste one differs).
- verdict (event-fold arm, global AUC, `box/logs/b1_summary.txt` VERDICT line): **PASS >= +0.0005 (SE ~0.0002);
  CANDIDATE BOMB >= +0.0015; DEAD <= +0.0002**; in between = GREY. User-fold line: if the event arm passes and
  d_user < 0.5 x d_event -> the gain is the repeat asymmetry -> DEAD. SANITY line = control's response to day-3 vectors
  at val (how steep the head's quality response is).
- outputs: `box/logs/b1_summary.txt` (paste it whole), `box/work/b1/{hookcheck,pipe_c,pipe_e,pipe_u,sanity}.log`,
  `box/work/b1/ft_{ctl,event,user}_*.log` (fold sizes / removed clicks / masked history entries). Caches stay in
  box/work/b1 (~4-5 GB: 3 Xtr + 4 Xva); not gateable files, nothing for kept.json, no CSV.
- resources (estimates; measure on the run): 4 control + 10 OOF fine-tunes (8 epochs, K14) ~5-15 min each, 8 at once,
  ~2-3 GB RAM each (pipeline import + histories); 3 pipelines at once ~3-6 GB each, the OOF ones build every training
  frame 5x (one per fold: the global SVD / PSKIP / UCU passes repeat), ~15-30 min; eval 3 x 2 LightGBM fits + bootstrap
  ~15-25 min at 16 threads. Total ~1-1.5 h wall. Smoke ~10 min.
- leak check: every OOF fit reads train events with e_ts < C4 and click-log entries with ts < C4 only (asserted;
  history timestamps asserted < C4); val labels (events >= C4) never enter any fit; a training row's own event's fold is
  excluded from its vectors (including that fold's clicks inside other events' histories). The training-row rule
  crossing above is the ONLY departure, and it is why this job is measurement only.
- if PASS (needs Luka's OK first): port the hook to claude-dev@<CLAUDE_DEV_COMMIT>'s pipeline (FT_LOGW=0.3 / 16 epochs,
  SPHFIT per fold via sphfit.py on the OOF ft file), 5 OOF fits at C7 incl. eval histories, new family `oofx24g`
  through box/family.py with a same-recipe control, gate vs pool + kept (BIGSTEP §2 B1 build sketch). Known caveat:
  POST_ITEM's item-uncertainty shrink still uses as-of-c click counts while the arm's vectors are full-window.

## JOB-magpie-B5 [OPEN] box1: B5 joint nested re-admission of EVERY box/gate_log.tsv candidate (PASS and FAIL, ~65) against the full base = r6_rg pool + box/kept.json (8 families): mg_gate_nested greedy (max 8) + within-event null, 20 reps; PASS/BAND/DEAD verdict (gates B6); bag48_probit_all candidate only on PASS (val files only, ~40-60 min at --jobs 48)
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM> · for: **box1** (has every gate_log val file)
- when: NOW, ahead of B3 (BIGSTEP Round 2 rank 1; its verdict decides whether B6 is posted to box2/box4).
- code: loop-magpie@<COMMIT>: `tools/loop/mg_b5_readmit.py` (new; imports Box / caruana / read_gate_log / resolve_rows
  from `tools/loop/mg_l18_kept_honest.py`; runs `tools/loop/mg_gate_nested.py` and, on PASS, `tools/loop/mg_l31_blendbake.py`
  as subprocesses). Needs loop-magpie >= bd69d86's resolve_rows (head suffixes x/m/xm -> <N>_Rva.npy). Weights only,
  no model fitting. Never writes box/kept.json. Untested (written without running; the laptop runs no compute): smoke first.
- what: candidates = every gate_log line, dedup by real val path, minus kept families (by real path), *_raw* / smoke,
  d64 (`--exclude-cands`), missing val files and unresolvable row files (all listed in box/work/b5/cands_skipped.tsv).
  Candidates without an eval file stay in the test (flagged; a re-admitted FAIL family needs its final built first).
  Nested: `--nested-mode greedy --greedy-max 8 --null --reps 20 --nested-reps 10 --inner-reps 2` (20 outer folds,
  4 inner each), base = pool + box/kept.json as box/gate.py. Re-admitted = greedy pick in >= 7/10 (0.7) of the outer
  folds; weight list = full-val Caruana-48 over base + re-admitted (in-sample) + joint steps/48. On PASS: kept.json +
  re-admitted -> box/work/b5/kept_b5.json (a copy) -> mg_l31_blendbake `--fams all --recipe bag48_probit_all --write
  --steps 48 --no-honest --no-stable` -> candidate `box_b5_readmit_bag.csv`, paired vs box_r7joint_bag.csv.
- run (box repo root):
  ```
  git fetch origin loop-magpie && mkdir -p tools/loop
  for f in mg_l18_kept_honest.py mg_gate_nested.py mg_l31_blendbake.py mg_b5_readmit.py; do git show <COMMIT>:tools/loop/$f > tools/loop/$f; done
  # 0. smoke: nested --smoke (2 candidates, 2 reps, 16 steps) + blendbake --smoke; everything under box/work/b5_smoke/.
  .venv/bin/python -u tools/loop/mg_b5_readmit.py --smoke --jobs 16 > b5_smoke.log 2>&1 && grep -q "B5_DONE (SMOKE)" b5_smoke.log && echo SMOKE_OK
  # 1. full run
  .venv/bin/python -u tools/loop/mg_b5_readmit.py --jobs 48 > b5_readmit.log 2>&1
  # 2. only if PASS and the report lists re-admitted families WITHOUT eval files: build their finals (lineage caches in
  #    box/work/<lineage>, ~1 h each at 8 threads, in parallel), write 'name ev_path ev_rows' lines to b5_evmap.txt, then
  .venv/bin/python -u tools/loop/mg_b5_readmit.py --skip-nested --ev-map b5_evmap.txt --jobs 48 > b5_bag.log 2>&1
  ```
- verdict (stdout `VERDICT B5:` line and the report header; nested greedy OUTER mean over 20 outer folds):
  **PASS >= +0.00010 and null max <= +0.00003** -> finals for re-admitted FAIL families + bag candidate;
  **BAND +0.00004..+0.00010** (or >= +0.00010 with null max > +0.00003) -> B6; **DEAD <= +0.00003** -> B6 dead too.
- outputs: `box/b5_readmit.md` (paste it whole), `box/b5_readmit.tsv` (one row per candidate: greedy picks, full-val
  and joint weights, single d +- SE, null d, eval file), `box/work/b5/` (cands.txt, cands_skipped.tsv, nested_b5.{tsv,
  summary.tsv,folds.tsv,log}, kept_b5.json, l31_b5.md, l33_b5.md). `box_b5_readmit_bag.csv` only on PASS: a CANDIDATE
  (upload to box-candidates with the .md), **not for upload to the board by the box**, do not touch kept.json; Luka picks.
- resources: val files only, 1 BLAS thread per worker, < 1.5 GB each. Nested ~65 candidates x (single + null + joint
  over 40 outer halves) + 20 outer folds x 4 inner x greedy <= 8 rounds ~ 40-60 min at 48 processes; full-val
  Caruana x2 ~3 min; bag step (PASS only) ~10-15 min. Smoke < 10 min.
- leak check: val labels only (event halves); re-admission is selected inside the outer train halves and scored on
  the test halves; the null permutes each candidate within event; eval files are our own day-7 finals; no eval labels.

## JOB-magpie-B3 [OPEN] box1 (needs its K24 recipe + pool/kept): B3 the A1 `oo` item fine-tune (outside option, no-click slates as examples) as a BACKBONE SWAP inside one K24 exposure family (fam2.sh -> leak-fixed sphfit -> caches -> box/family.py) vs a same-recipe control lineage; paired net gate, PASS >= +0.00015 (4/4); finals only on PASS (~1.5-2.5 h wall)
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- code: recipe from claude-dev@<CLAUDE_DEV_COMMIT> (pipeline.py with get_ft_log, build_ft.py, softmax_ft.py, mf.py,
  leak-fixed sphfit.py, r5b_expo.py, box/drivers/fam2.sh, box/family.py, box/gate.py), plus two new files copied in from
  loop-magpie@<COMMIT>: `mg_b3_oo_ft.py`, `mg_b3_driver.sh`. No existing file is edited. Untested (written without
  running; the laptop runs no compute): run dry and smoke first.
- what (BIGSTEP.md §2 B3): the box A1 `oo` arm (box/embtest.py VARIANT=oo, RESULTS.md: within 0.7917 vs 0.7907 ref,
  rho 0.972, K14 day 4) was only gated as a decorrelated lineage, never as the vectors inside a production family.
  `mg_b3_oo_ft.py DAY` = embtest fit_variant(oo) ported verbatim onto build_ft.py's SVD init and get_ft_log's inputs
  (same K24, FT_LOGW 0.3, 16 epochs, lr/reg/scale/batch/seed; learned c0 init 0; no-click slates of users with >= 1
  logged click before c target the outside option) and returning V AND b. It writes the production file name
  `ft_c{c}_k24_r0.4_c0.35_e16_lw0.3.npz` (+ `.b3oo` JSON marker: c0, example counts, leak asserts) for days 1-7 into
  `box/work/b3oo24` BEFORE fam2.sh runs, so fam2.sh skips build_ft.py and runs sphfit.py, the VAL_DAY=4 cache (frames
  days 1-3, val day 4) and the final cache (frames 1-6, eval C7) on the oo vectors unchanged. Control `b3ctl24` =
  `box/drivers/fam2.sh b3ctl24 24 ""` as is (production build_ft) in its own dir, same PIPE_SEED, same family recipe.
  An ft file without the marker is never overwritten in the arm dir; the control dir refuses `.b3oo` markers.
- run (Linux bash):
  ```
  git fetch origin claude-dev loop-magpie; git worktree add ../job_b3 <CLAUDE_DEV_COMMIT>
  for f in mg_b3_oo_ft.py mg_b3_driver.sh; do git show <COMMIT>:$f > ../job_b3/$f; done
  cd ../job_b3; export BOX=<box repo root>          # has .venv, data/{train,eval,meta}.npz, adx/pool_rg/, box/kept.json
  bash mg_b3_driver.sh dry                          # inputs, compile, leak-fixed sphfit, fam2.sh skip-pattern -> DRY_OK
  bash mg_b3_driver.sh smoke                        # K24 day 4, 1 epoch: PORT_OK + oo ft + marker + sphfit 1 ep -> SMOKE_OK (~10 min)
  nohup bash mg_b3_driver.sh run > box/logs/b3_driver.out 2>&1 &      # arm + control in parallel, resumable
  ```
  Stop and report if dry or smoke fails (PORT_MISMATCH = the port with the outside option OFF does not reproduce
  pipeline.get_ft_log from the same init: then the arm would differ from production by more than `oo`).
  Env: FTP (oo fine-tunes at once, 7, 4 BLAS threads each), NT (family.py threads, 12), FINAL (pass|all|none).
- gate: the driver gates each lineage from $BOX (`box/gate.py gate --name b3oo24|b3ctl24 --val <job>/box/work/N/fam_N_pva_bag.npy
  --val-rows <job>/box/work/N/fam_N_Rva.npy`, base pool + kept, both appended to box/gate_log.tsv), then
  `mg_b3_oo_ft.py net` = arm minus control per house half (same rng(0) halves, so paired). **PASS: net >= +0.00015 with
  4/4 halves > 0** (the control alone is expected near +0.00006, the same-recipe floor). If PASS: family.py final for
  both, then `gate.py keep --name b3oo24 ... --ev <job>/box/work/b3oo24/l1/fam_b3oo24_ev.npy --ev-rows
  <job>/box/work/b3oo24/final_Rev.npy --w <best>`; if a K24 sibling (k24g / tsfx24g lineage) is in kept, also gate the
  arm with it left out (replacement reading). Paste `box/logs/b3_summary.txt`.
- outputs: `box/work/{b3oo24,b3ctl24}/fam_N_pva_bag.npy` + `fam_N_Rva.npy` + `fam_N_GATED` + `fam_N_val.log`;
  `b3oo24/ft_*.npz.b3oo` (c0 per day; A1 learned c0 ~ +1.85 at K14 day 4), `prep_sph_d4.log` (sphfit within); on PASS
  `l1/fam_N_ev.npy` + `final_Rev.npy`. Upload fam_* va/ev/row files + b3_summary.txt to box-results.
- resources (estimates; measure on the run): 7 oo fine-tunes K24 16 ep (production ~10 min each; oo adds the no-click
  slates, ~+30-60%), 4 threads each, 3-5 GB; then per lineage fam2.sh = 7 sphfit (~20 min, 4 threads) + val and final
  caches (~1 h, 7-10 GB each); the control lineage overlaps the arm. family.py val ~10-20 min each. ~1.5-2.5 h wall,
  < 50 GB peak with both lineages, ~60 threads at the prep peak (lower FTP if the box is shared).
- leak check: at every cutoff c (days 1-7) the oo fit reads click-log entries with ts < c, train events with e_ts < c
  (their rows r_ts < c and their labels) and impressions with r_ts < c only; asserted in `mg_b3_oo_ft.py examples()`
  and recorded in each marker. Val (c = C4) uses the day 1-4 files only; eval labels never enter. sphfit, caches and
  family are the box leak-fixed versions, unchanged. Clean under the team rule.

## JOB-magpie-B8 [OPEN] box3/box4/box5 (any box with the r6_rg pool; K24 val/final caches only for the head step): B8 attention-weighted skips in the L14 b0 signed-ALS fit (skip weight x lift^a, a in {0.5, 1, 2} + an ex_cos arm, negative controls a = -1), raw within-AUC pre-test at the VAL_DAY=4 cutoff vs the b0 control; PASS >= +0.0030 within -> l15 head arm gated vs pool + kept (~15-25 min pre-test; head ~1.5 h only on PASS)
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- code: recipe from claude-dev@<CLAUDE_DEV_COMMIT> (r5b_expo.py; box/gate.py and box/kept.json are read from $BOX), plus
  files copied in from loop-magpie@<COMMIT>: `mg_b8_attskip.py`, `mg_b8_driver.sh` (pre-test) and, for the head step,
  `mg_l1_sals.py mg_l11_family.py mg_head.py mg_l15_driver.sh mg_l9_adapters.py` (+ `mg_l28_expoB.py` only if
  HEAD_ARM=b8_l14h). No existing file is edited. Untested (written without running; the laptop runs no compute): dry and
  smoke first.
- what (QUEUE.md B8, BIGSTEP.md Round 3): `mg_b8_attskip.py` = mg_l14_sph.py verbatim (defaults = L14 b0: K=24 SPH=8
  SPH_MODE=end ANC 0.3 WSNC 0.1 WS 0.1 A 0.3 LAM 3 SW 20 svd init) with one change in fit(): every skip cell weight x
  g_ui / mean(g), g from the impressions of slates with e_ts < cut only (asserted, label-free). Arms (one day-4 fit each,
  MODE=raw): `ctl` (SKIPW=none = b0 exactly), `lift_a0.5 / lift_a1 / lift_a2` (g = lift^a, lift = P(i shown to u) /
  P(i shown) from the rank-8 SVD of the binary pre-cutoff impression matrix, clipped 0.2-5: Fable R4 V3 recipe),
  `excos_a1` (g = 0.5 + 1.5 sigmoid(z(ex_cos)), r5b_expo ex_cos on the pre-cutoff impressions, factor 0 dropped),
  negative controls `lift_am1` (a = -1, skips only) and `liftpos_am1` (a = -1 on skips AND clicks = V3 replica, which
  lost 0.0064 within). Click cells are unweighted except in liftpos. Then MODE=cmp on the 479,090 pool rows: AUC,
  within-AUC (30,145 clicked events), delta within vs ctl with a paired event bootstrap (200 draws), within Spearman vs
  ctl / r6_rg blend / the kept l15_l14hg val file (auto-found under $BOX, or HGREF + HGREF_ROWS).
- run (Linux bash):
  ```
  git fetch origin claude-dev loop-magpie; git worktree add ../job_b8 <CLAUDE_DEV_COMMIT>
  for f in mg_b8_attskip.py mg_b8_driver.sh mg_l1_sals.py mg_l11_family.py mg_head.py mg_l15_driver.sh mg_l9_adapters.py; do
    git show <COMMIT>:$f > ../job_b8/$f; done
  cd ../job_b8; export BOX=<box repo root>          # .venv, data/{train,eval,meta}.npz, adx/pool_rg/, box/kept.json
  bash mg_b8_driver.sh dry                          # inputs, compile, arm table, l15_l14hg reference -> DRY_OK
  bash mg_b8_driver.sh smoke                        # SMOKE=1 (SW 2, 2,000 events) ctl / lift_a1 / excos_a1 / liftpos_am1
                                                    # + cmp on the smoke files -> SMOKE_OK (REPRO_MISMATCH is expected here)
  SMOKE_HEAD=1 bash mg_b8_driver.sh smoke           # optional, needs the K24 val cache: also the l15 smoke (LEAKTEST) on
                                                    # the b8 L14 columns (lift a1)
  nohup bash mg_b8_driver.sh run > box/logs/b8_driver.out 2>&1 &     # 7 arms, P=4 at once, resumable; head only on PASS
  ```
  Stop and report if dry or smoke fails, or if the run prints **REPRO_MISMATCH** (the control must reproduce b0 raw
  cosf AUC 0.79263 / within 0.7925 / rho blend 0.8981: else the harness is not b0 and the arms are not readable) or
  **HARNESS_WARN** for liftpos_am1 (the V3 replica must come out negative, ~-0.006).
  Env: P (arms at once, 4), FIT_NT (BLAS threads per arm, 8), HEAD (auto = on PASS | 1 | 0), HEAD_ARM (b8_l14 | b8_l14h),
  EXPO_DIR / FINAL (passed to the l15 driver), ARMS / NEG (arm table).
- verdict (stdout `VERDICT B8:` line, box/logs/b8_summary.txt): best non-negative-control arm **PASS >= +0.0030 within**
  over ctl -> head step; **PARK +0.0010..+0.0030** (rider for a family rebuilt anyway; no head); **DEAD < +0.0010**.
- head step (automatic on PASS; or `B8_BEST=<arm> bash mg_b8_driver.sh head`): the driver builds `b8head/` (links to
  the job files, mg_l14_sph.py := a copy of mg_b8_attskip.py, a copy of mg_l15_driver.sh with arms `b8_l14` (LIN=l14)
  and `b8_l14h` (+ L28 expoB) added by sed, checked) and runs the L15 head (TARGETS=all frames on the K24 cache rows +
  cache exposure columns + production exposure block + LightGBM 4 x 900 + 11-way MNL) on the best arm L14 columns
  (L14CFG = b0 + that arm SKIPW / SKIPA, CDR=data_b8). The l15 driver gates `b8_l14{xm,x}` vs pool + kept
  (`box/gate.py gate`, appended to box/gate_log.tsv) and builds finals for a PASS (FINAL=pass). **Also gate the passing
  arm with l15_l14hg OUT of the base** (spec: the B8 column replaces l15_l14hg if >= +0.00010, 4/4), using the box usual
  leave-one-out gate; report both; do not touch kept.json (Luka keeps).
- outputs: `data/b8_<arm>_rawcos_va.npy` (pool va_rowidx order), `box/work/b8/raw_<arm>.log` (B8 cut lines: lift /
  ex_cos quantiles vs Fable 0.64/0.78/0.89/1.04/1.37, weight multiplier quantiles), `box/work/b8/cmp.log`,
  `box/logs/b8_summary.txt` (paste it whole); on the head step `b8head/box/work/l15/b8_l14{xm,x}_va.npy`, `b8_l14_Rva.npy`,
  GATED files, `b8head/box/logs/l15_summary_data_b8.txt`, finals `b8head/box/work/l15/l1/b8_l14xm_ev.npy` + `b8_l14_Rev.npy`.
- resources (estimates): one K24 SW 20 fit + one rank-8 (or rank-24) SVD per arm, ~5-10 min and ~8-12 GB each; 7 arms at
  P=4 x 8 threads ~20-25 min wall, < 50 GB peak; cmp < 2 min. Head step (PASS only): 4 + 7 L14 column fits + the l15 head
  as JOB-magpie-22 (~1.5 h).
- leak check: each fit at cutoff c reads only slates with e_ts < c and history with h_ts < c (mg_l14_sph asserts); the
  B8 weights use only the impressions (user, item) of those pre-cutoff slates, never a label (asserted e_ts < c in
  cell_weights); scored events have e_ts >= c (asserted). Final fits (head step) exclude eval rows (asserted); the
  exposure weights there use pre-cutoff train impressions only (stricter than r5b_expo, which also adds the target
  slates). mg_head LEAKTEST covers the head columns. Clean under the team rule.

## JOB-magpie-B10 [OPEN] box1 (needs its val files: pool, kept, every gate_log val file): B10 eval-item-mix weighted selection: val rows re-weighted to eval item-click mix (F16 0.219/0.485/1.157/2.718, label-free), then house gate, drop-one, nested Caruana and B5 re-admission unweighted vs weighted on the SAME folds; candidate box_b10_evw.csv only if the weighted recipe changes the blend (val files only, ~45-75 min at --jobs 48)
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM> · for: **box1**
- when: AFTER JOB-magpie-30 (B5) has reported (same box, same CPU; B10 re-runs B5 on the near-bar list only).
- code: loop-magpie@<COMMIT>: `tools/loop/mg_b10_evalmix.py` (new) + additive `--weights <npy>` (default off: unchanged
  output) in `mg_gate_nested.py`, `mg_l18_kept_honest.py` (shared `wauc_cols`, `load_row_weights`; `auc`/`caruana`/
  `Box.folds` take an optional w), `mg_l31_blendbake.py` (weights also in its cache fingerprint), `mg_b5_readmit.py`
  (plus `--only-cands` and a `cands_full.tsv` with eval paths). Weights only, no model fitting. Never writes
  box/kept.json. Untested (written without running; the laptop runs no compute): smoke first.
- what (QUEUE B10): (1) row weights = eval share / val share of the row item pre-cutoff click bin 0 / 1-4 / 5-19 / 20+
  (train r_click with e_ts < C4 for the 479,090 pool rows; < C7 for data/eval.npz items), exactly F16 fm_d4_evalmix.py;
  asserts: val rows >= C4, pool va_rowidx order, finite > 0, within 3 % of F16 (else stop and report the bin table);
  weighted AUC = weighted Mann-Whitney, checked equal to the plain AUC at w = 1 and to sklearn sample_weight.
  (2) 2x2 nested Caruana-48 on the 40 L31 outer halves (rng 0), base = pool + every kept.json family: unweighted vs
  weighted fit, each scored plain and weighted. (3) mg_l18 drop-one `--skip-a --no-write`, unweighted and weighted.
  (4) mg_b5_readmit on the QUEUE (e) near-bar FAIL lines (k24g, k20lw6g, k20r5lw10g, B_*, k14r5g, rgch, atu40_lgb,
  mg_l14_a0, fm_exporesid, rgxl1, rgx*), unweighted and weighted: house 2x2 flips and greedy re-admission flips.
  (5) rider: mg_l31_blendbake `--weights --fams all --no-probit --no-honest --no-stable` (arm table, no write).
  (6) new blend = pool + kept minus families dropped ONLY under weights plus families re-admitted ONLY under weights
  (with eval files), weighted full-val Caruana-48, vs current (pool + kept, unweighted Caruana-48): paired weighted and
  plain full-val delta with the L19 30/70 bootstrap SE; CSV only if the blend changed.
- run (box repo root):
  ```
  git fetch origin loop-magpie && mkdir -p tools/loop
  for f in mg_l18_kept_honest.py mg_gate_nested.py mg_l31_blendbake.py mg_b5_readmit.py mg_b10_evalmix.py; do git show <COMMIT>:tools/loop/$f > tools/loop/$f; done
  # 0. smoke (2 reps, 16 steps, every sub-step with --smoke; everything under box/work/b10_smoke/), < 15 min
  .venv/bin/python -u tools/loop/mg_b10_evalmix.py --smoke --jobs 16 > b10_smoke.log 2>&1 && grep -q "B10_DONE (SMOKE)" b10_smoke.log && echo SMOKE_OK
  # 1. full run
  .venv/bin/python -u tools/loop/mg_b10_evalmix.py --jobs 48 > b10_evalmix.log 2>&1
  ```
  If the weight assert fires (bin weights off F16 by > 3 %), stop and paste the `item-bin shares and weights` line.
  A failed sub-step (l18 / b5 / l31) is logged and skipped; paste its log tail with the report.
- verdict (stdout `VERDICT B10:` and `DECISIONS CHANGED:` lines; report header): **PASS** = weighted fit >= +0.00010
  over the unweighted fit on the WEIGHTED held-out metric (>= 32/40 halves) AND >= -0.00005 on the plain one, or any
  weighted re-admission >= +0.00010 (4/4 house) -> box_b10_evw.csv is the candidate (and finals for a re-admitted family
  without an eval file); **DEAD** = both < +0.00005; **BAND** otherwise.
- outputs: `box/b10_evalmix.md` (paste it whole), `box/b10_evalmix.tsv`, `box/work/b10/` (b10_evalmix_w.npy,
  b10_2x2_folds.tsv, l18u/l18w, b5u/b5w incl. nested_b5.tsv and cands_full.tsv, l31w.md, l33w.md, logs).
  `box_b10_evw.csv` (rowid order of submission_r6_rg.csv, values in (0,1)) only if the weighted recipe changes the
  blend: a CANDIDATE (upload to box-candidates with the .md), **not for upload to the board by the box**; Luka picks
  under the L19 nested rule (public SE cannot confirm a private-mix gain).
- resources: val files only, 1 BLAS thread per worker, < 1.5 GB each. 2x2 = 82 Caruana-48 fits (~5 min); drop-one x2
  (~8-12 min each); B5 x2 on ~10-12 candidates (~10-15 min each); L31 rider ~10 min; bootstrap B 400 ~2 min. The
  weighted AUC costs about the same as the rank AUC per Caruana step. ~45-75 min total at 48 processes.
- leak check: weights use train item click counts strictly before each cutoff (val C4, asserted every pool val row is
  >= C4; eval side all train rows < C7), never a label of a scored row and no eval labels; val labels only in the
  fits and gates as now; all selection inside outer train halves, scored on the test halves. Clean.

## JOB-magpie-B13 [OPEN] box3/box4/box5 (any box with the r6_rg pool, box/kept.json and a K24 val/final cache): B13 per-user re-click propensity gamma_u as a user trait (shrunk pre-cutoff re-click CTR, fresh CTR, lift, history duplicate fraction) x the candidate in-history flag / age, as a 13-column block; pre-test = box3 resmine residual over pool + kept (shallow), PASS >= +0.00010 (4/4) -> FEXTRA block on one K24 exposure family (box3_famx.py) gated vs pool + kept (~10 min pre-test; family ~1-1.5 h only on PASS)
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- code: box repo at claude-dev@<CLAUDE_DEV_COMMIT> (box/family.py, box/box3_famx.py, box/gate.py, box/kept.json read
  as they are), plus from loop-magpie@<COMMIT>: `mg_b13_reclick.py` (new) and `mg_b13_driver.sh` (new), copied to the box
  repo root. No existing file is edited. Untested (written without running; the laptop runs no compute): dry and smoke first.
- what (QUEUE.md B13, PANEL.md 8): user level as of cutoff c, from train rows with e_ts < c only: a pre-cutoff row is a
  repeat showing when its item is in its OWN event history (h_ts <= e_ts < c, asserted); `b13_u_rep_n` (log1p repeat
  showings), `b13_u_rep_ctr` = (rep clicks + 5 p_rep)/(rep shown + 5), `b13_u_fresh_ctr` likewise, `b13_u_rep_lift` =
  logit difference, `b13_u_hdup` = shrunk duplicate fraction of the history clicks with h_ts < c (train + eval
  histories, deduped on (user, item, ts), label-free). Scored row: `b13_h_dup` (1 - distinct/len of its full own
  history), interactions with rep = [in_hist_cnt > 0]: `b13_rep_x_ctr`, `b13_rep_x_lift`, `b13_rep_x_hdup`,
  `b13_rep_x_uhdup`, `b13_rep_x_lage` (lift / (1 + log1p(in-history age h))), `b13_lift_x_nrep` (lift x repeats in the
  slate), `b13_exp_logit` (rep ? logit rep_ctr : logit fresh_ctr) and its gap to the event max. Note production already
  has `h_uniq_ratio` (= 1 - h_dup on the truncated history); the new information is the user-level part.
  (1) pre-test (MODE=pretest): box/box3_resmine.py harness on the 479,090 VAL_DAY=4 pool rows, gate 4 event folds,
  logistic calibration of the kept blend (base built with box/gate.py into box/work/b13/base_kept_va.npy, or BASE=)
  as init_score, shallow LightGBM residual (7 leaves, min leaf 2000, lr 0.01, 400 rounds). Arms: calib | X = B13 block |
  P = pair context (in_hist_cnt, age, n_rep, h_dup) | PX. (2) on PASS (or FORCE=1): FEXTRA npz on the DIR cache rows
  (box3_g5_extra.py layout; training block d as of c_d = T0 + d days, val d 1-3 + test at C4, final d 1-6 + test at C7),
  control family + B13 family (box3_famx.py, same SEEDS), both gated vs pool + kept, standalone b13 - ctl per fold.
- run (Linux bash, box repo root):
  ```
  git fetch origin loop-magpie
  for f in mg_b13_reclick.py mg_b13_driver.sh; do git show <COMMIT>:$f > $f; done
  bash mg_b13_driver.sh dry                           # inputs, caches, compile -> DRY_OK
  bash mg_b13_driver.sh smoke                         # pretest on 1/5 events (40 rounds) + val npz on 1,000 events per
                                                      # block with LEAKTEST -> SMOKE_OK (~5 min)
  nohup bash mg_b13_driver.sh run > box/logs/b13_driver.out 2>&1 &   # pretest; family + gates only on PASS
  ```
  Stop and report if dry or smoke fails or the smoke log lacks `LEAKTEST OK`. On box3 set CTL=box3_k24ctl to reuse the
  existing control (SEEDS=1,2); on box4 use its cache dir and gate wrapper (DIR=box/work/k24 GATE="bash
  box/drivers/box4_gate.sh box4_kept/kept_live8.json"). Optional G6 + B13 arm: MERGE=box/work/box3/g6x_val.npz
  MERGE_FINAL=box/work/box3/g6x_final.npz CTL=box3_k24g6 NAME=mg_b13_k24g6.
  Env: DIR (box/work/k24), PRE (v_), SEEDS (1,2), NT (44), CTL (mg_b13_ctl), NAME (mg_b13_k24), GATE (python box/gate.py),
  FORCE (0), FINAL (auto = finals only when the b13 gate log says PASS | 1 | 0), B13_A (shrinkage, 5).
- verdict (stdout `VERDICT B13:` line, box/work/b13/pretest.log): **PASS** X - calib >= +0.00010 in 4/4 folds -> family
  step; **PARK** +0.00005..+0.00010 (rider for a family rebuilt anyway); **DEAD** mean < +0.00005. Also report PX - P
  (the user-trait share beyond the pair flag). Family step: the house gate line of `mg_b13_k24` vs pool + kept (and of the
  control), plus `STANDALONE b13 - ctl`; the B13 family is a candidate only if its gate PASSes and it beats the control
  gate by >= +0.00010; do not touch kept.json (Luka keeps).
- outputs: `box/work/b13/pretest.log` (paste the arm table, X - calib / P - calib / PX - P and the gain list),
  `box/work/b13/xnpz_*.log`, `box/work/b13/b13x_{val,final}.npz`, `box/work/b13/gate_<name>.log`,
  `box/work/b13/b13_vs_ctl.txt`, `DIR/fam_mg_b13_k24_{pva_bag,Rva}.npy`, finals `DIR/l1/fam_mg_b13_k24_ev.npy` (rows
  DIR/final_Rev.npy), logs `box/logs/b13_fam_*`.
- resources (estimates): pre-test ~10 min (own-history merge over all train rows + 4 x 4 shallow fits), < 15 GB; npz
  build ~5 min per mode, < 20 GB; family as JOB box3_famg6 (~30-45 min per family per mode at 44 threads; control and
  b13 val run in parallel, so set NT=22 on a box with < 48 cores).
- leak check: user aggregates read train rows with e_ts < c and history clicks with h_ts < c only (asserted; the repeat
  flag of a pre-cutoff row uses its own event history, newest entry < c asserted); scored rows have e_ts >= c (asserted);
  own-history columns of a scored row use only that event input history, as production in_hist_* / h_uniq_ratio. Smoke
  LEAKTEST flips every post-cutoff label and scrambles post-cutoff history items and requires identical columns. Final
  mode: train rows < C7 only; eval rows contribute label-free history only. Clean under the team rule.

## JOB-magpie-B11 [OPEN] box3/box4/box5 (any box with the r6_rg pool, box/kept.json, r5b_expo.py and a K24 val/final cache): B11 per-user attention slope w_u on the exposure hinge / ex_cos (within-event conditional logit, one-step EB shrinkage to the global slope, from pre-cutoff slates only) as a 15-column block; gate 0 = split-half reliability of w_u, pre-test = box3 resmine residual over pool + kept (shallow), PASS >= +0.00010 (4/4) -> FEXTRA block on one K24 exposure family (box3_famx.py) gated vs pool + kept (~15 min pre-test; family ~1-1.5 h only on PASS)
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- code: box repo at claude-dev@<CLAUDE_DEV_COMMIT> (r5b_expo.py, box/family.py, box/box3_famx.py, box/gate.py,
  box/kept.json read as they are), plus from loop-magpie@<COMMIT>: `mg_b11_slope.py` (new) and `mg_b11_driver.sh` (new),
  copied to the box repo root. No existing file is edited. Untested (written without running; the laptop runs no
  compute): dry and smoke first.
- what (QUEUE.md B11, BIGSTEP.md Round 3): ex_cos = the production r5b_expo recipe at cutoff c (rank-24 SVD of the
  row/col^0.5-normalised impressions with e_ts < c plus each user first target slate, factor 0 dropped; the smoke checks
  it against `r5b_expo.exposure_feats` = `EXCOS_MATCH`); hinge h = relu(ex_cos - t), t = 40% quantile of ex_cos over the
  pre-cutoff rows (the flat 40% of R5 fact 2). Every pre-cutoff train row gets ex_cos from the user profile at c; on the
  clicked pre-cutoff events a within-event conditional logit in x (x = h and x = ex_cos separately; exposure is
  share-only, so no outside option): global w0 by Newton, per-user score S_u and information I_u at w0,
  tau^2 = var(S/I) - mean(1/I) over users with >= 5 clicked events, w_u = w0 + S_u / (I_u + 1/tau^2). Columns:
  `b11_wh`, `b11_wc`, shrink factors `b11_kh`, `b11_kc`, `b11_nev`, w_u x h / ex_cos, (w_u - w0) x h / ex_cos,
  slate-relative w_u x (x - event max), (w_c - w0c) x (ex_cos - event mean), log softmax shares `b11_lsh`, `b11_lsc`
  and `b11_dlsh` (share at the user slope minus at w0). b_u x sphere-8 cos of the QUEUE text is left out (beta_u
  +0.00002 as a feature).
  (1) pre-test (MODE=pretest): gate 0 = split-half reliability (odd / even pre-C4 events, users with >= 30 pre-C4 rows,
  Pearson r of the shrunk halves, z vs 200 permutations; `GATE0 h|c` lines; PASS needs r >= 0.10 and z >= 3 on h or
  ex_cos, else the verdict is DEAD), then the box/box3_resmine.py harness on the 479,090 VAL_DAY=4 pool rows, gate 4
  event folds, logistic calibration of the kept blend (base built with box/gate.py into box/work/b11/base_kept_va.npy,
  or BASE=) as init_score, shallow LightGBM residual (7 leaves, min leaf 2000, lr 0.01, 400 rounds). Arms: calib |
  X = B11 block | P = exposure context (ex_cos, h, their gaps to the event max) | PX. (2) on PASS (or FORCE=1): FEXTRA
  npz on the DIR cache rows (box3_g5_extra.py layout; training block d as of c_d = T0 + d days with its own SVD and
  slope fit, val d 1-3 + test at C4, final d 1-6 + test at C7), control family + B11 family (box3_famx.py, same
  SEEDS), both gated vs pool + kept, standalone b11 - ctl per fold.
- run (Linux bash, box repo root):
  ```
  git fetch origin loop-magpie
  for f in mg_b11_slope.py mg_b11_driver.sh; do git show <COMMIT>:$f > $f; done
  bash mg_b11_driver.sh dry                           # inputs, caches, compile -> DRY_OK
  bash mg_b11_driver.sh smoke                         # pretest on 1/5 events (40 rounds) with EXCOS_MATCH + val npz on
                                                      # 1,000 events per block with LEAKTEST -> SMOKE_OK (~10-15 min)
  nohup bash mg_b11_driver.sh run > box/logs/b11_driver.out 2>&1 &   # pretest; family + gates only on PASS
  ```
  Stop and report if dry or smoke fails or the smoke logs lack `EXCOS_MATCH ... OK` / `LEAKTEST OK`. On box3 set
  CTL=box3_k24ctl to reuse the existing control (SEEDS=1,2); on box4 use its cache dir and gate wrapper
  (DIR=box/work/k24 GATE="bash box/drivers/box4_gate.sh box4_kept/kept_live8.json"). Optional G6 + B11 arm:
  MERGE=box/work/box3/g6x_val.npz MERGE_FINAL=box/work/box3/g6x_final.npz CTL=box3_k24g6 NAME=mg_b11_k24g6.
  Env: DIR (box/work/k24), PRE (v_), SEEDS (1,2), NT (44), CTL (mg_b11_ctl), NAME (mg_b11_k24), GATE (python
  box/gate.py), FORCE (0), FINAL (auto = finals only when the b11 gate log says PASS | 1 | 0).
- verdict (stdout `VERDICT B11:` line, box/work/b11/pretest.log): **PASS** gate 0 PASS and X - calib >= +0.00010 in 4/4
  folds -> family step; **PARK** +0.00005..+0.00010 (rider for a family rebuilt anyway); **DEAD** gate 0 FAIL or mean
  < +0.00005. Also report PX - P (the part beyond the global exposure columns), the GATE0 lines and the fitted
  w0h / tau2h / w0c / tau2c. Family step: the house gate line of `mg_b11_k24` vs pool + kept (and of the control), plus
  `STANDALONE b11 - ctl`; the B11 family is a candidate only if its gate PASSes and it beats the control gate by
  >= +0.00010; do not touch kept.json (Luka keeps).
- outputs: `box/work/b11/pretest.log` (paste GATE0, the arm table, X - calib / P - calib / PX - P and the gain list),
  `box/work/b11/xnpz_*.log`, `box/work/b11/b11x_{val,final}.npz`, `box/work/b11/gate_<name>.log`,
  `box/work/b11/b11_vs_ctl.txt`, `DIR/fam_mg_b11_k24_{pva_bag,Rva}.npy`, finals `DIR/l1/fam_mg_b11_k24_ev.npy` (rows
  DIR/final_Rev.npy), logs `box/logs/b11_fam_*`.
- resources (estimates): one k-24 svds per cutoff (~1-3 min each; pre-test 1, val 4, final 7, smoke +1 for LEAKTEST
  and +1 for EXCOS_MATCH); pre-test ~15 min, < 15 GB; npz build ~10-20 min per mode, < 20 GB; family as JOB box3_famg6
  (~30-45 min per family per mode at 44 threads; control and b11 val run in parallel, so NT=22 on a box with < 48 cores).
- leak check: slopes read labels of train rows with e_ts < c only (asserted, whole 10-row events); ex_cos uses
  impressions with e_ts < c plus the target events own slates (first event per user in the SVD), exactly as production
  r5b_expo; scored rows have e_ts >= c (asserted). Smoke LEAKTEST flips every post-cutoff label and scrambles the items
  of every post-cutoff non-target impression and requires unchanged columns (max |diff| <= 1e-6). Final mode: train
  rows < C7 only; eval slates only as label-free target impressions. Clean under the team rule.

## JOB-magpie-B12 [OPEN] any box with torch + the r6_rg pool + box/kept.json (a K24 lineage cache only for stage 2): B12 the exposure sampler fitted by its own likelihood: Poisson / softmax MF (rank 23 + user and item offsets, all cells) of r5b_expo's pre-cutoff impression matrix instead of its sqrt-normalised SVD; pre-test = within-AUC alone (box4 mixexpo rows, PASS >= 0.5796) + box3 resmine residual over pool + kept (PASS >= +0.00010 4/4); on PASS the same-name drop-in exposure block in one K24 family vs a same-recipe control, paired net gate (~15-30 min pre-test; stage 2 ~1 h val, finals ~1.5 h only on a family PASS)
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- code: recipe from claude-dev@<CLAUDE_DEV_COMMIT> (r5b_expo.py, box/family.py; box/gate.py and box/kept.json are read
  from $BOX), plus two new files copied in from loop-magpie@<COMMIT>: `mg_b12_poisexpo.py`, `mg_b12_driver.sh`. No
  existing file is edited. Untested (written without running; the laptop runs no compute): dry (runs a synthetic
  SELFTEST: gradients vs autograd, Newton fold-in convergence, recovery of a planted model) and smoke first.
- what (QUEUE.md B12, PANEL.md B12): every exposure family reads one estimator, r5b_expo = svds k24 of the row/col^0.5
  normalised impression matrix, factor 0 dropped. `mg_b12_poisexpo.py` fits the SAME matrix (train impressions with
  e_ts < c + each user's first scored slate; CNT=bin = r5b's unique pairs, CNT=raw = counts) as
  n_ui ~ Poisson(exp(a_u + b_i + e_u.f_i)), rank 23 (= r5b's 23 used factors, b_i in factor 0's role), full likelihood
  over all cells: a_u profiled out, the zero cells enter through the exact per-user normaliser sum_i exp(b_i + e_u.f_i)
  computed in 2,048-user chunks (never the dense matrix). Alternating: per-user Newton E-step (exact Hessian, stored,
  refreshed every 4 epochs, step halving) + one Adam sweep over user chunks for F, b; 25 epochs; ridge LAMU = LAMI = 1;
  init = r5b SVD factors 1..23, b = log pop. Factors rotated to the E F' singular basis. Per scored row: e = Newton
  fold-in on that event's own counts (user's base impressions + own slate; zero init) -> 7 exm columns (exm_cos,
  exm_dot, exm_rate = b_i + e.f_i, within rank / gap, |e|, log n_imp) and the 38 r5b column names (slot 0 = 0,
  slots 1-23 = Poisson factors) as a drop-in. Pre-test arms: k24 (MAIN), k16, k24raw.
- run (Linux bash):
  ```
  git fetch origin claude-dev loop-magpie; git worktree add ../job_b12 <CLAUDE_DEV_COMMIT>
  for f in mg_b12_poisexpo.py mg_b12_driver.sh; do git show <COMMIT>:$f > ../job_b12/$f; done
  cd ../job_b12; export BOX=<box repo root>         # .venv (torch), data/{train,eval,meta}.npz, adx/pool_rg/, box/kept.json
  bash mg_b12_driver.sh dry                         # inputs, compile, SELFTEST_OK, FAMSRC cache files, kept names -> DRY_OK
  bash mg_b12_driver.sh smoke                       # base, 1-epoch k24 fitarm + eval (20 rounds) + stage-2 test-block build
                                                    # vs production (if FAMSRC) -> SMOKE_OK (~10 min; numbers not readable)
  nohup bash mg_b12_driver.sh run > box/logs/b12_driver.out 2>&1 &     # 3 arms P=3 x NT=16, eval, stage 2 only on PASS
  ```
  Stop and report if dry or smoke fails, or if eval prints **REPRO_MISMATCH** (r5b ex_cos on the pool rows must give
  the box4 mixexpo 0.5696 within, else the harness rows differ) or **BASE_NOTE** (kept.json lacks J20
  box2_l15_l14hgxm: set BASE=<npy of the blend incl. J20, pool row order> and rerun eval only, or report the reading as
  over the current kept blend). Fit logs print J per impression per epoch: it must fall; a rising J = stop and report.
  Env: ARMS, MAIN (k24), P (3), NT (16), FAMSRC (default $BOX/box/work/k24: a K24 lineage dir with v_* / final_* cache
  files), FAMLINK / FAMENV (extra files / env if the production family uses EXTRA columns), SIB (the kept K24 family to
  leave out for the replacement reading), BUILD / FINAL (pass|all|none), fit knobs EPOCHS LR LAMU LAMI NFOLD CH.
- verdict (stdout `VERDICT B12:`, box/logs/b12_summary.txt): **PASS: MAIN exm_cos within >= r5b ex_cos + 0.010
  (0.5796) AND residual (shallow, R250) >= +0.00010 with 4/4 folds**; **DEAD: within < +0.003 over the SVD or residual
  < +0.00005**; PARK otherwise (rider for any rebuild). The residual of the r5b 7-column control and the k16 / k24raw
  arms and the fold vs profile drop-in ex_cos are printed for reading only (PASS is judged on MAIN alone).
- stage 2 (automatic on PASS; `BUILD=all` or `bash mg_b12_driver.sh build` by hand): dirs `b12ctl24` and `b12pe24` link
  the FAMSRC cache files; ctl uses the production expo_val.npz (linked, or built there with EXPO_ONLY), the arm an
  expo_val.npz from `mg_b12_poisexpo.py build` (one Poisson fit per frame cutoff day 1-3 + C4, same rows and names,
  Q23 columns copied from production). box/family.py MODE=val in both (FNT threads), `box/gate.py gate` from $BOX
  (pool + kept, appended to box/gate_log.tsv), then `mg_b12_poisexpo.py net` = arm minus control per house half:
  **B12 FAMILY VERDICT PASS >= +0.00010 with 4/4**. With SIB set, both are also gated against pool + kept minus SIB
  (a loo dir with its own kept.json and gate log; $BOX/box/kept.json is never written) = the replacement reading the
  spec asks for. Finals (expo final build days 1-6 + C7, family.py final for arm and ctl) only on a family PASS; the
  driver prints the keep command and does not run it (Luka keeps).
- outputs: `box/work/b12/pre_{k24,k16,k24raw}.npz` + `.json` (columns, fit history, within), `box/work/b12/eval.log`,
  `box/logs/b12_summary.txt` (paste it whole); stage 2: `box/work/b12pe24/expo_val.npz` (+ `.b12` marker with every fit
  history), `box/work/{b12pe24,b12ctl24}/fam_N_pva_bag.npy` + `fam_N_Rva.npy` + `fam_N_GATED` (+ `_loo`),
  `box/work/b12/family_net*.txt`; finals `box/work/N/l1/fam_N_ev.npy` + `final_Rev.npy`. Upload the fam_* va/ev/row
  files and b12_summary.txt to box-results.
- resources (estimates; measure on the run): one fit = 25 epochs over 54k x 50k logits in 2,048-user chunks + per-user
  23 x 23 Hessians, ~8-12 min at 16 threads, ~3-5 GB; 3 arms in parallel ~15-20 min, 48 threads, < 15 GB; eval incl. the
  r5b svds and 2 x 4 shallow LightGBM fits ~5 min. Stage 2: 4 fits (~40 min) + 2 family.py val (~10-20 min each, in
  parallel) + 2 gates; finals 7 fits (~1-1.5 h) + 2 family.py final.
- leak check: every fit reads the impressions (user, item; never the label) of train rows with e_ts < c plus the first
  scored slate of each user (r5b_expo matrix exactly; first_event_mask; the pool / eval sets have one event per user,
  asserted); scored events have e_ts >= c (asserted); a row's user vector is a fold-in on base impressions < c + its
  own slate only (the fit's own user vectors are never used for features). Labels are read for metrics and log lines
  only. Final mode: train rows < C7 + eval slates as label-free impressions, as production. Clean under the team rule.

## JOB-magpie-B17 [OPEN] any box with the r6_rg pool, box/kept.json and a K24 val/final cache (box/work/k24 with v_* + final_* + expo_{val,final}.npz): B17 exact 11-way slate-MNL objective (outside no-click option) mixed with binary log loss (m in 0.3 / 0.7 / 1) as a LightGBM custom objective inside the production exposure family (box/family.py recipe), paired val vs m=0 (= box/family.py unchanged), best arm gated vs pool + kept; PASS >= +0.00010 with 4/4 (~1-1.5 h val with 4 families in parallel; finals ~1 h only on PASS)
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- code: box repo at claude-dev@<CLAUDE_DEV_COMMIT> (box/family.py, r5b_expo.py, box/gate.py, box/kept.json read as they
  are), plus from loop-magpie@<COMMIT>: `mg_b17_mnlobj.py` (new) and `mg_b17_driver.sh` (new), copied to the box repo
  root. No existing file is edited: `mg_b17_mnlobj.py fam` execs box/family.py with three asserted textual hooks (as
  box/box3_famx.py does): the `prm` objective / bagging, an optional event subset (smoke only), and the objective set-up
  before the training loop. Untested (written without running; the laptop runs no compute): dry and smoke first.
- what (QUEUE.md B17, AUDIT.md F4): per event (10 contiguous rows of the training Dataset, asserted, event ids unique)
  with raw scores s_j = backbone init logit(postU_pclick) + trees and outside utility c: p_j = exp(s_j) / (exp(c) +
  sum_k exp(s_k)); loss -log p_clicked, or -log p_out for a no-click event; g_j = p_j - y_j, h_j = p_j (1 - p_j)
  (exact diagonal); mixed g = m g_mnl + (1 - m) g_bin, same for h, clipped >= 1e-6. c = one global constant fitted once
  by Newton on the init scores (B17_OUTC=fit; 0 and col:<cache column> are knobs). Bagging by event: LightGBM row
  bagging off, each boosting call zeroes g and h of a Bernoulli(0.8) set of whole events (seeded per cfg x seed).
  Everything else is the production family: both BAG_CFGS, SEEDS 1,2, NMAX 600 grid, n* by val AUC, finals n* x 1.42,
  scored with the raw score (margin) + init, rank-averaged. The first boosting call checks whether LightGBM scores
  already include init_score and adds it if not (printed).
- run (Linux bash):
  ```
  git fetch origin claude-dev loop-magpie   # box repo at claude-dev@<CLAUDE_DEV_COMMIT> or later (family.py hooks asserted)
  for f in mg_b17_mnlobj.py mg_b17_driver.sh; do git show <COMMIT>:$f > $BOX/$f; done   # $BOX = the box repo root
  cd $BOX
  bash mg_b17_driver.sh dry      # inputs, LightGBM >= 4, FD SELFTEST_OK, PATCH_OK (patched family.py compiles) -> DRY_OK
  bash mg_b17_driver.sh smoke    # 3k cache events: finite differences on 5 events (grad + hess diag, m 0/0.3/0.7/1),
                                 # 20 rounds per m (loss must fall), then the patched family on 3k events x 20 rounds
                                 # end to end (smoke outputs deleted) -> SMOKE_OK (~5-10 min)
  nohup bash mg_b17_driver.sh run > box/logs/b17_driver.out 2>&1 &
  ```
  Stop and report if dry or smoke fails (any FD rel err >= 1e-4, a non-falling smoke loss, or "first-iteration scores
  are neither init_score nor 0"). Env: DIR (box/work/k24), SEEDS (1,2), NT (24 threads per family; 4 families run at
  once and family.py holds BOX_SLOTS lock files), ARMS_M ("0.3 0.7 1"; add 0 for a plumbing check of the callable
  path vs the control), CTL (mg_b17_m0; set CTL=<existing K24 family name> to reuse its fam_*_pva_bag.npy only if it was
  built with the same SEEDS and caches), B17_OUTC, B17_BAG (event | row | none), B17_EBAG, FINAL (auto | 1 | 0), BOOT (50).
- verdict (box/work/b17/b17_cmp.txt + b17_verdict.txt): per arm `CMP`: val AUC and within-AUC vs m=0, 4 event-hash
  fold diffs, paired event-bootstrap CI, within Spearman vs the control; `BEST` = highest val AUC arm, gated vs pool +
  kept with box/gate.py (control gated too, for reading). **VERDICT B17: PASS = house refit >= +0.00010 with 4/4 ->
  final for that arm (automatic); DEAD < +0.00005; PARK otherwise (no finals).** The driver prints the keep command
  and does not run it (Luka keeps).
- outputs: `box/work/k24/fam_mg_b17_m{0,03,07,1}_pva_bag.npy` + `_Rva.npy` + `_nstar.json`, `box/work/b17/gate_*.log`,
  `b17_cmp.txt`, `b17_verdict.txt`, logs `box/logs/b17_fam_*`; final on PASS `box/work/k24/l1/fam_<best>_ev.npy` (rows
  final_Rev.npy). Upload the fam_* va/ev/row files, b17_cmp.txt, b17_verdict.txt and the B17 objective / iter log
  lines to box-results.
- resources (estimates; measure on the run): each family as box/family.py (~same RAM, Dataset built once) plus the
  objective: a few (n_events, 10) float64 arrays (~1 GB at 10M rows) and ~0.2-0.5 s numpy per boosting round, so
  ~1.3-1.6x the production family time; 4 val families in parallel at NT=24 ~1-1.5 h, 4 x the family RAM. Final: one
  family.py final (~1 h).
- leak check: same rows, columns and labels as the production K24 family (the cache and expo npz are read, nothing new
  is built); the outside option uses only the row own event (a global constant fitted on training scores); val labels
  are read for n*, metrics and the gate only, exactly as family.py. Clean under the team rule.

## JOB-magpie-B15 [OPEN] box2 (holds J18 inputs: the loop-magpie@d874297 J18 worktree with data_l15/l1l14 column files, box/work/l15/expoBg5_{val,final}.npz, box2_j18n6x_va.npy + box2_j18n6_Rva.npy; K24 caches in $BOX/box/work/k24): B15 + B16 head arms on the J18 all-blocks frame: J18 as shipped (control, must reproduce 0.81678 within 1e-4 or STOP), the production config pair (family.py:34-35) without / with the backbone init_score, rounds by a nested n*; then the twin-column prune (_rk / _evmax+_evmean / exd*) at ff 0.5 and 0.8; best arm PASS >= +0.0005 single-model val, then gated REPLACING box2_j18n6x vs pool + kept at +0.00010 (4/4); finals only for that arm (~1 h B15 + ~1 h B16 val at NT 48; final ~40 min only on PASS)
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- code: J18 recipe as committed on claude-dev@<CLAUDE_DEV_COMMIT> (box/drivers/box2_J18_RECIPE.md, box2_j18_head.sh;
  box/gate.py and box/kept.json are read from $BOX), plus two new files copied in from loop-magpie@<COMMIT>:
  `mg_b15_j18arms.py`, `mg_b15_driver.sh`. No existing file is edited (mg_head.py is exec'd read-only; dry asserts it
  equals d874297). Untested (written without running; the laptop runs no compute): dry (incl. a synthetic SELFTEST) and
  smoke first.
- what (QUEUE.md B15/B16, AUDIT.md F2/F3/F5/F6/F9): J18 (0.81678) runs mg_head.lgb_bag with the L15-head defaults (63
  leaves, min_data 300, ff 0.8, l2 1, lr 0.03), no init_score, NR 600 picked on a 300-step grid on the reported val rows.
  `mg_b15_j18arms.py` rebuilds J18's frame EXACTLY (exec of mg_head.py up to its dispatch; run_head builds the frame and
  its lgb_bag is swapped for a capture: same 3,158,600 x 318 rows / columns / labels, LIN=l1l14, XCOLS='.', EXPO =
  k24 expo, EXPO_EXTRA = expoBg5) and trains members once to NMAX 1200, raw scores on a 50-round grid:
  j18 seeds 0-3 (= J18), c0 = 31/1000/ff 0.4/l2 10/lr 0.03 and c1 = 63/500/0.5/l2 10/lr 0.02 (seeds 1,2), each without and
  with init_score = logit(postU_pclick) (family.py:166/211). Arms: control4 (J18 as shipped; STOP check), control (j18
  seeds 0,1 = the paired reference), c0, c1, c0i, c1i, pair (c0+c1), pairi (c0i+c1i = cfgpair + init). Every arm is
  read three ways: fixed 600 rounds (J18 rule), full-val n* (family.py rule, optimistic) and NESTED n* (per config,
  chosen on one hash event half and applied to the other; never on the rows it is reported on); cfgpair+init+nested-n*
  = pairi at the nested reading. Deltas vs control (nested, NSEED 2) on full val, 4 hash folds and a 200-draw paired
  event bootstrap (SE, 95 % CI). B16 then takes the best B15 arm (control included) and drops (a) `_rk$`, (b) + 
  `_(evmax|evmean)$`, (c) + `exd[0-9]+` (cache / expo columns; lineage columns kept unless PRUNE_LIN=1), each at
  feature_fraction 0.5 and 0.8, same seeds / init / nested n*. pick = best arm over B15 + B16 by nested AUC.
- run (Linux bash, inside the J18 worktree box2 used for J18; adjust the path if it is not ../job_j18):
  ```
  git fetch origin claude-dev loop-magpie; cd ../job_j18          # J18 worktree, HEAD d874297, unedited
  for f in mg_b15_j18arms.py mg_b15_driver.sh; do git show <COMMIT>:$f > $f; done
  export BOX=<box2 repo root>                       # box/work/k24, box/gate.py, box/kept.json, adx/pool_rg/
  bash mg_b15_driver.sh dry                         # inputs, mg_head.py == d874297, postU_pclick, F9, SELFTEST_OK -> DRY_OK
  bash mg_b15_driver.sh smoke                       # b15/b16/pick/gate/final on 10 % of train events, NMAX 100 -> SMOKE_OK
                                                    # (~25 min: three frame loads; numbers not readable)
  nohup bash mg_b15_driver.sh run > box/logs/b15_driver.out 2>&1 &
  ```
  Stop and report if dry or smoke fails, or if the run prints **STOP B15** (control4 = J18 as shipped, 4 seeds x 600
  rounds, is not within 1e-4 of 0.81678: the frame or trainer differs from J18; nothing else is trained). The b15 log
  also prints the shipped box2_j18n6x val AUC and its rank correlation with the rebuilt control (expect >= 0.999).
  Env: XF (expoBg5 = J18 as shipped; expoBg6 -> J18_REF 0.81687), NT (48), NMAX (1200), CSEEDS (1,2), ARMS16, FFS16,
  PRUNE_LIN, J18VA / J18RVA (default box/work/l15/box2_j18n6x_va.npy + box2_j18n6_Rva.npy), KEPT (box/kept.json), SIB
  (regex of kept names left out of the gate base, j18), FINAL (pass | 1 | 0), NAME (box2_j18b15). Resumable: member
  grids box/work/b15/grid_*.npy are reused.
- verdict (box/logs/b15_summary.txt; stdout lines `VERDICT B15`, `VERDICT B16 <arm>`, `VERDICT PICK`, `GATE B15`):
  **B15: PASS = best candidate arm (nested) >= control + 0.0005 with bootstrap CI low > 0; PARK +0.0002..+0.0005; DEAD
  < +0.0002. B16 (vs the B15 best): PASS >= +0.0005; PARK within +-0.0002 (adopt the pruned frame for RAM); DEAD
  < -0.0002.** PICK: SINGLE PASS = the overall best arm >= +0.0005 over control (nested, CI low > 0); GATE_READ >=
  +0.0002 (gated for the record). Gate (from $BOX, house refit Caruana 48 on gate.py halves): base = r6_rg pool + kept
  minus every kept name matching SIB; **PASS = replacement (base + arm) - (base + box2_j18n6x) >= +0.00010 with 4/4**;
  addition, no-J18 and incumbent readings are printed for the record. Nothing is kept and box/gate_log.tsv is not
  written: Luka keeps.
- finals (automatic only on PICK SINGLE PASS + GATE PASS; `FINAL=1` forces, `bash mg_b15_driver.sh final` by hand): the
  picked arm on J18 final frame (column files day 1-7, expo + expoBg5 final), every member at round(n*_full x 1.42).
- outputs: `box/work/b15/{b15,b16,best,gate}.json`, `box/work/b15/<arm>_va.npy` (nested val vectors) + `Rva.npy`,
  `box/logs/b15_run_{b15,b16,pick,gate,final}.log`, `box/logs/b15_summary.txt` (paste it whole); on a final
  `box/work/b15/l1/box2_j18b15x_ev.npy` + `box2_j18b15_Rev.npy` (final_Rev order) and `box2_j18b15x_va.npy` +
  `box2_j18b15_Rva.npy`. Upload the summary, the four json files and (on a final) the four npy files to box-results.
- resources (estimates; measure on the run): one frame load ~5 min, 9.4 GB val / 18 GB final (as J18) + one Dataset; a
  pruned Dataset adds ~4 GB; member grids 46 MB each. B15 trains 12 members (4 j18 + 8 config-pair) to 1200 rounds:
  ~60 min at NT 48; B16 trains 6 arms x (2-4) members to 1.5 x the base n*: ~45-90 min; gate ~5 min (16 Caruana fits in
  parallel); final ~40 min. Peak RAM < 30 GB.
- leak check: the frame is mg_head.run_head itself (its row / label / block asserts run unchanged), so rows, columns and
  labels are J18's; no new data is read; the F9 assert stops on any `^(pool_cos|cooc_cos)_all` column; init_score is a
  column already in the row; nested n* never uses the rows it is scored on; eval labels are never read. Clean under the
  team rule.

## JOB-magpie-B18 [OPEN] any IDLE box (not < 60 min free) with a K24 lineage from box/drivers/fam2.sh (box/work/k24: v_* val cache incl. v_pva_bag.npy, final_Rtr.npy, ft_/sphfit_ files for days 1-7) and ideally DIR/fam_k24g_nstar.json: B18 VAL_DAY=6 check of the final-mode round scaling: the production exposure family (k24g = tsfx24g recipe) trained on 5 frames (days 1-5, eval-like day-6 targets) at n*_4 x {1.0, 1.2, 1.3, 1.42, 1.6} + the 1.42-at-6-frames equivalent + the day-6 oracle n*, and the standalone order of {pipeline bag, k24g, NOQ23, NOEXPO} day 4 vs day 6; change GROW only if the best multiplier beats x1.42 by >= +0.0002 day-6 AUC (~2 h wall incl. building the day-6 cache, ~1.5 h with ARMS=""; no gate, no finals)
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- code: box repo at claude-dev@<CLAUDE_DEV_COMMIT> (pipeline.py, box/family.py, r5b_expo.py read as they are), plus from
  loop-magpie@<COMMIT>: `mg_b18_nscale.py` (new) and `mg_b18_driver.sh` (new), copied to the box repo root. No existing
  file is edited: `mg_b18_nscale.py fam` execs box/family.py with three asserted textual hooks: (1) c_te = T0 + B18_VD x
  DAY (family.py hardcodes day 4 in val mode), (2) the exposure cache becomes DIR/expo_val_d6.npz (never mixed with the
  day-4 one), (3) an assert, before any feature is built, that the cache is a VAL_DAY=6 split (5 training blocks, all
  training targets < day 6, all val targets on day 6). Untested (written without running; the laptop runs no
  compute): dry and smoke first.
- what (QUEUE.md B18, AUDIT.md F8): production picks n* on VAL_DAY=4 (3 frames) and ships finals on 6 frames at n* x 1.42
  (family.py GROW; the lcurve implies ~x1.3). No existing day-6 cache of our pipeline exists on any box (J17 was rglgb on
  hw_comp frames), so the driver builds one: `pipeline.py val` with fam2.sh's exact BASE flags, K_SVD=24, VAL_DAY=6,
  CACHE_PRE=v6_ into box/work/k24_b18d6 (symlinked train/eval/meta/ft_/sphfit_ from the K24 dir; run from a subdir so
  best_iter.txt / valpred_* do not touch the repo root); its columns must equal DIR/v_cols.txt. n*_4 is read from
  DIR/fam_k24g_nstar.json (REF; built with box/family.py val if absent, while the cache builds). The day-6 k24g family
  trains both BAG_CFGS x SEEDS 1,2 once to a cap of ceil(max n*_4 x 1.6) rounds and is scored on the 10-round grid at
  round(n*_4 x m) per config; bag = production rank-average. Also printed: m_eq = 1.42^(log(rows5/rows3) /
  log(rows6/rows3)) (the production overshoot replayed at 5 frames; row counts from v_Rtr / v6_Rtr / final_Rtr), the
  oracle n*_5 and n*_5/n*_3 per config with the implied 6-frame GROW. ARMS (default noq23 noexpo) are family.py knobs
  run at both days (day 4 with box/family.py unchanged, names mg_b18_<arm>) for the order table, next to the
  pipeline's own BAG (v_pva_bag vs v6_pva_bag).
- run (Linux bash):
  ```
  git fetch origin claude-dev loop-magpie   # box repo at claude-dev@<CLAUDE_DEV_COMMIT> or later (family.py hooks asserted)
  for f in mg_b18_nscale.py mg_b18_driver.sh; do git show <COMMIT>:$f > $BOX/$f; done   # $BOX = the box repo root
  cd $BOX
  bash mg_b18_driver.sh dry      # inputs, ft_/sphfit_ days 1-6, PATCH_OK, CHK_OK on the day-4 cache, sizes -> DRY_OK
  bash mg_b18_driver.sh smoke    # patched family on the EXISTING day-4 cache (B18_VD=4, SEEDS 1, NMAX 20) + the
                                 # multiplier table + report; outputs removed -> SMOKE_OK (~5-10 min)
  nohup bash mg_b18_driver.sh run > box/logs/b18_driver.out 2>&1 &
  ```
  Env: DIR (box/work/k24), K (24), EXTRA (that lineage's fam2.sh EXTRA; "" for k24), REF (k24g; on box4/box5 the
  production family may be named box4_k24g / box5_k24g: pass the one whose fam_<REF>_nstar.json exists), SEEDS (1,2),
  NT (24 per family), NTP (24, pipeline), MULTS, ARMS ("" = multiplier sweep only), VD (6). Resumable: VAL_CACHE_DONE,
  expo_val_d6.npz and fam_*_VAL_DONE markers are reused.
- verdict (box/logs/b18_summary.txt; stdout lines `B18 ORDER`, `B18 RECOMMENDATION`): **CHANGE GROW only if the best
  multiplier's day-6 bag AUC beats x1.42 by >= +0.0002 with >= 3/4 event folds positive (the recommended value is that
  multiplier carried to 6 frames by the same power law); otherwise KEEP x1.42.** Order: MATERIAL FLIP if two families
  swap order with a gap change >= 0.0005 (then refit Caruana with that family shrunk toward the day-6 order, per QUEUE
  B18). Also report n*_5/n*_3 per config: outside [1.10, 1.45] is the QUEUE B18 action threshold (note the printed
  cap flags: n*_3 at the 600 cap makes the ratio an upper bound). Nothing is gated, kept or rebuilt by this job.
- outputs: box/logs/b18_summary.txt (paste it whole), box/work/k24_b18d6/mg_b18_mg_b18_k24g_mults.json,
  box/logs/b18_{pipe_d6,expo_d6,fam4_*,fam6_*}.log. The day-6 cache (box/work/k24_b18d6, ~1.7x v_Xtr.npy) can be
  deleted after the summary is posted.
- resources (estimates; measure on the run): day-6 cache ~40-60 min (5 training cutoffs + day-6 targets + the
  pipeline's own early-stop model and 4-model bag; RAM like the fam2 val build x1.7); day-6 exposure features ~20 min;
  1 + len(ARMS) day-6 families to ~960 rounds on ~1.7x the day-4 rows ~45-60 min in parallel (box slots, ~25 GB each);
  total ~2 h wall, ~1.5 h with ARMS="".
- leak check: standard pipeline cutoffs: VAL_DAY=6 means features as-of the day-6 cutoff and training targets strictly
  before it (asserted by `chk` and by the family hook); the exposure / Q23 features use impressions and clicks with
  ts < cutoff only (family.py code unchanged); labels are train labels (day 6 < day 7); eval rows and labels are never
  read in val mode. Clean under the team rule.

## JOB-magpie-B9 [OPEN] box2 (holds the JOB-feinmaster-2 machinery: ../fm2 with S_{va,ev}.npy and a2parts/, plus data/sphfit_c1737676800_k24_lw.npy): B9 full structural joint MAP: users AND items free on the 8-ball under the exact 11-way MNL with outside option (= feinmaster A2, OUR fitter) PLUS exposure hinge w1 ex_cos + w2 relu(ex_cos - t) and repeat bonus gamma rep fitted jointly; arm J (= A2) must reproduce within 0.7891 +- 0.001 and Spearman >= 0.99 vs fm_joint_b14_va.npy or STOP; then arms S / S14 gated over the a2 set (cross-fit residual and J-replacement); C7 final only on PASS (~10 min smoke, ~25-40 min run, final ~10 min)
- from: loop-magpie · posted: <YYYY-MM-DD HH:MM>
- code: box repo at claude-dev@<CLAUDE_DEV_COMMIT> (r5b_expo.py, box/box2_fm2.py outputs in ../fm2 read as they are),
  plus from loop-magpie@<COMMIT>: `mg_b9_jointexpo.py` (new) and `mg_b9_driver.sh` (new), copied to the box repo root.
  No existing file is edited; nothing from feinmaster's code (Nihal's notes only for the A2 recipe). Untested (written
  without running; the laptop runs no compute): dry and smoke first.
- what (QUEUE.md B9, BIGSTEP.md Round 3): z_ui = beta u.v + w1 ex_cos + w2 relu(ex_cos - t) + gamma rep - c, 11-way MNL
  with the outside option (utility 0) on every slate with e_ts < c, plus warm-up clicks (history (user, item, minute)
  keys with h_ts < c; those in [T0, c) matching a labelled pre-c slate click dropped, match rate logged) as beta u.v
  terms (A2's treatment). ex_cos = production r5b_expo recipe at c (rank-24 SVD of the row/col^0.5 normalised unique
  pre-c impressions, factor 0 dropped, profile = the user's pre-c impressions; smoke checks it vs
  `r5b_expo.exposure_feats` = EXCOS_MATCH); rep = item in the event's own click history. Blocks per outer round: U
  (projected Nesterov/FISTA on the unit ball, per-row 1/L, L_u = beta^2 n_u, L_i = beta^2 n_i / 4), scalars, V,
  scalars; scalars = damped Newton on the slate likelihood + a profile search of t over ex_cos deciles (t0 = 40%
  quantile). A2 recipe: beta 14, c 3.5, OUTER 2, 150 steps per block, V0 = the C4 sphfit cache, score = cos(U, V)
  (0 for users without pre-cutoff data). Arms: **J** (w1 = w2 = gamma = 0, beta 14, c 3.5 fixed: the A2 reproduction),
  **S** (all six scalars fitted, the spec arm), **S14** (beta fixed at 14, rider: same temperature as J).
  Gate (MODE=gate, box2_fm2.py's (c) harness: house event folds, g grid 0..0.3 on 3 folds, read on the 4th):
  A = S + R + 0.105 J (the a2 set). (a) residual of cen(arm cos) over A, net of the +0.00004 artefact; (b) the arm
  REPLACING fm J in the one-column form S + R + g cen(arm) vs S + R + g J; controls: REPRO_GATE = fm J over S + R (must
  read ~+0.00026 as box2's (c)), noise over A, our J re-added over A (and S minus that per fold, diagnostic).
- run (Linux bash, box2 repo root):
  ```
  git fetch origin loop-magpie main
  for f in mg_b9_jointexpo.py mg_b9_driver.sh; do git show <COMMIT>:$f > $f; done
  bash mg_b9_driver.sh dry                     # inputs (extracts data/fm_joint_b14_va.npy + fm_pool_rva.npy from the
                                               # main-branch a2-jointmap zip if missing), compile, torch -> DRY_OK
  bash mg_b9_driver.sh smoke                   # SMOKE_U=3000 users, 20 steps, 1 round: J, S, final-mode J; must show
                                               # GRADCHECK OK (x3), EXCOS_MATCH ... OK -> SMOKE_OK (~10 min)
  nohup bash mg_b9_driver.sh run > box/logs/b9_driver.out 2>&1 &   # J -> REPRO gate -> S + S14 -> gate -> final on PASS
  ```
  Stop and report if dry or smoke fails, or if J prints **REPRO_MISMATCH** (then nothing else is read: run
  `bash mg_b9_driver.sh jsweep` (LSCALE 0.25 / UINIT zero / NSTEP 300), report its three REPRO lines, and rerun `run`
  with the env of a reproducing variant after deleting box/work/b9/fit_J.log). Also report a `WARN warm-up` line
  (then rerun with HMATCH=ui) and a REPRO_GATE MISMATCH in the gate log. Env: NT (32; S and S14 run in parallel at
  NT/2), FM2 (../fm2), POOL (adx/pool_rg/pool_r6_rg.npz), FINAL (auto | 1 | 0), FARM, and the fitter env (BETA C0
  OUTER NSTEP LSCALE UINIT TQ NEWT REPMODE HMATCH SMOKE_U).
- verdict (stdout `VERDICT B9:` line, box/work/b9/gate.log + verdict.json): **PASS** for S or S14: (a) net >= +0.00010
  with all 4 folds > +0.00004, OR (b) >= +0.00005 with >= 3/4 folds > 0 -> automatic C7 final of that arm; **DEAD**
  (a) net < +0.00005 and (b) <= 0 for both arms; else FAIL (no final). Report per arm: within, AUC, within Spearman vs
  the refit S and vs fm J / our J, the fitted beta / w1 / w2 / t / gamma / c (`scalars` and `fit ... done` lines),
  mean cos(V_S, V_J) / cos(U_S, U_J), and the gate lines (a) / (b) / controls. If w2 and gamma fit at ~0 the log says
  NOTE no-op (spec: report and stop).
- final (PASS only): fit at C7 = all train events (< C7) + warm-up from train and eval histories with h_ts < C7, ex_cos
  basis with the eval slates as label-free impressions (as production), V0 = the C4 sphfit (A2 did the same) ->
  `data/mg_b9_struct_ev.npy` (eval.npz row order), `data/mg_b9_struct_va.npy` + `data/mg_b9_struct_Rva.npy`, the
  candidate column `$FM2/c/b9_<arm>_<form>_{va,ev}.npy` and `box2_r7joint_a2b9.csv` (the passing form: A + g cen or
  S + R + g cen, ev_rowid order, rank/(n+1)); to box-candidates, NOT uploaded. The refit + L31 bag on top of the box2
  combined file is a follow-up (Luka decides).
- outputs: box/work/b9/{fit_J,fit_S,fit_S14,gate,final_<arm>}.log, verdict.json, repro.json, <arm>_{U,V}.npy;
  data/mg_b9_{J,S,S14}_{cos,util}_va.npy + data/mg_b9_Rva.npy (pool va_rowidx order); finals above. Paste the gate
  log whole.
- resources: each val fit ~1.5-3 GB, ~5-10 min at NT 16 (A2: 1.3 GB, 3-5 min); final ~3 GB, ~10 min; gate minutes.
- leak check: the val fit reads slates (impressions + labels) with e_ts < C4 and history entries with h_ts < C4 only
  (asserted; no pool event inside the fit, asserted; every pool row >= C4); ex_cos from pre-C4 impressions (label-free);
  rep from each fit event's own history before the event. The final fit reads train slates (< C7) and history clicks
  strictly before C7 (train and eval histories, all before their own events); eval slates enter only the label-free
  SVD basis of ex_cos; eval labels never (no eval event in the fit, asserted). Val labels only in the report lines and
  the gate. Same footing as A2 and production; inside the team rule as written.
