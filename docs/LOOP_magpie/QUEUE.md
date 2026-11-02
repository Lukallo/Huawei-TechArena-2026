# loop-magpie Track B queue: lineage designs

Format: `## L<n> [OPEN|RUNNING|DONE|DEAD: reason] title`, then mechanism, why it decorrelates, expected standalone,
cheap prototype test, build spec, leak note. The discoverer appends; the gate executor sets status.

<!-- magpie-discoverer round 1 (1 Nov 2026, late). Diagnostics: docs/LOOP_magpie/diag/mg_d1_estimators.py (SGD estimators,
     team raw columns) and mg_d2_signed_als.py (closed-form signed ALS); logs/outputs in
     C:/Users/luka/AppData/Local/Temp/claude/mg_d1/ (run1.log, run2.log, d2_k16_sw24*.log, a/, b/). All < 1 GB, < 7 min each.
     Reference numbers on the 479,090 pool rows (VAL_DAY=4): r6_rg blend 0.81747 (within-AUC 0.805); rglgb 0.81152, within
     Spearman 0.945 vs the blend (which contains it at 16/48). Team RAW columns: svd_uv 0.701 (Spearman vs blend 0.59),
     ft_full 0.756 (0.77), sph_full 0.788 (0.92), post10 0.794 (0.92), postJ_pclick 0.803 (0.925), i_ctr 0.527.
     Negative result: free-embedding MF trained by Adam from random init at this sparsity (735k click pairs, 3.6M skip pairs,
     ~15 clicks/item) learns nothing: logistic MF 0.539, within-slate MNL MF 0.566, even with L2 0.03 (loss 0.43 vs 0.45
     constant). This is the Q45 failure mechanism: the optimiser, not the model class. Every lineage below is closed-form
     or warm-started. -->

## L1 [HANDED TO BOX 1 Nov 23:35: prototype passed (0.79526, Spearman 0.852); gate + bag as JOB-magpie-1 in agent-exchange/BOX_JOBS.md] Signed observed-only ALS lineage: clicks +1 / skips -a on OBSERVED cells, no implicit zeros, own head
- **Mechanism.** Explicit-feedback ridge ALS on the (user x item) matrix of observed pre-cutoff cells only: target +1 for
  every click (train clicks + pre-cutoff history-log entries), -a for every skipped impression (a about 0.3, skip weight w_s),
  ridge lambda, rank K, free user vectors solved by ridge (closed form, 16-30 sweeps). Unobserved cells carry no information.
  Then a LightGBM (and an 11-way MNL net) head on columns derived ONLY from this fit and raw counts: p.q, cos, |p|, |q|,
  item/user ridge biases, ridge posterior variance q_i' G_u^-1 q_i (G_u is the user's normal matrix, free), history-mean-of-q
  dot incl. the user's own post-cutoff history (fold-in = one more ridge solve for the scored user with its own history
  clicks added), last-click dot, max/mean history cos, counts (u_clk, u_skip, i_clk, i_imp, i_ctr), slate-relative
  versions (dmax, rank, event mean/max/lse) in the style of rglgb's event aggregates.
- **Why it decorrelates.** rglgb's WALS puts a confidence-weighted ZERO on every unobserved cell (50k x 54k), so its item
  vectors are pulled by 2.7 billion phantom negatives and skips enter only as confidences; the team's recipe has NO free
  user parameters (user = history mean of fine-tuned item vectors, 10-way softmax, then 8-sphere + vMF). L1 has free users,
  explicit skips, squared loss, no sphere projection, no popularity-normalised SVD stage: a third error structure on
  the thin items (median item has about 5 pre-cutoff train clicks) and on light users.
- **Diagnostic (mg_d2, K16, a 0.3, lambda 3, random init, 24 sweeps, no fold-in, no head):** w_s 0.25 -> raw 0.7645 (cos 0.7681),
  within-AUC 0.767, within Spearman 0.786 vs blend / 0.801 vs rglgb; w_s 1.0 -> 0.7253 (skips must be down-weighted).
  Compare the team's own raw ft_full 0.756 at Spearman 0.77 and sph_full 0.788 at 0.92. So the raw stage is already at
  the team's raw-column strength while sitting far from the blend; the head decides.
- **Expected standalone.** Raw after tuning (K 32, w_s 0.1-0.25, lambda grid, fold-in of own history) 0.775-0.785; head
  +0.015 to +0.025 -> **0.795-0.805**. Within Spearman after the head 0.90-0.94 (heads pull toward the blend). If
  0.805 / <= 0.95: binormal +0.0003 to +0.0005. P(prototype pass) about 0.4, P(kept, >= +0.00015) about 0.2.
- **Cheap prototype (< 1.5 GB, < 20 min).** (1) `mg_d2_signed_als.py` grid at the VAL cutoff: K in {16, 32} x w_s in {0.1, 0.25}
  x lambda in {1, 3}, SW 20 (K16 about 17 s/sweep; at K32 set the chunk to 100k rows, about 1.3 GB). Keep the best raw within-AUC.
  (2) Fold-in: re-solve p_u for the 47,909 val users with their own history clicks (all h_ts < event) added as +1 rows;
  report raw again. (3) Head: fit the same ALS at cutoff 1737590400 (day 3), build the column set on day-3 rows
  (features as of day 3, targets 23 Jan, about 980k rows), LightGBM 300 rounds, score the val rows with the day-4 fit's
  columns; print standalone, within Spearman vs blend/rglgb. Pass: standalone >= 0.795 and Spearman <= 0.96, then
  `tools/loop/mg_gate.py L1:data/mg_l1_va.npy:data/s4_Rva.npy`. Write caches as `data/mg_l1_*`.
- **Build spec.** Fits at cutoffs day 1..3 (train frames, targets to the next cutoff) + day 4 (val scores) and the 27 Jan
  cutoff (eval). Bag 4 seeds x 2 K (16, 32). Heads: LightGBM bag + one 11-way MNL net on the same columns. RAM about 3 GB per
  job (K32 normal equations chunked), about 25 min per cutoff; through `tools/loop/mg_ramgate.sh`. Scores for every pool row
  (`data/s4_Rva.npy` order) and `data/l1/mg_sals_ev.npy` in eval.npz row order.
- **Leak note.** Factors at cutoff c use only impressions/labels with e_ts < c and history entries with h_ts < c (the
  latter are pre-cutoff clicks of any user, which the team's click log already uses). The scored user's post-cutoff history
  enters only its own fold-in (the row's own history column). Head training rows at cutoff c' use the c' fit. Final mode
  adds eval.npz history entries with h_ts < 27 Jan to the click log (own pre-cutoff clicks) and the full own history to the
  fold-in. No other user's later slates, no eval labels.

## L2 [CODED] Exact-likelihood refinement of L1: 11-way slate MNL with free users, warm-started, Laplace variance
- **Mechanism.** Take L1's (P, Q) as the warm start (the diagnostic shows cold SGD cannot find the signal) and refine them
  under the generator's likelihood: 11-way softmax over the 10 slate items plus a per-user no-click utility c_u on every
  pre-cutoff slate (clicked AND no-click events), plus a sampled softmax (9 random negatives) for the history-log clicks.
  Adam, lr 0.003, 4-6 epochs, L2 tied to the warm start (|theta - theta_0|^2). Laplace diagonal posterior variance per user
  and item -> expected-probability and variance columns; same head family as L1.
- **Why it decorrelates.** Loss differs from WALS (squared, implicit) and from the team's FT (10-way, no free user, item-mean
  user); the no-click slates (37% of events) enter as evidence about c_u and about every shown item, which L1's squared
  loss treats only as weak negatives.
- **Expected.** Raw +0.01 to +0.02 over L1's raw (the team's FT adds about +0.055 over svd_uv; here the warm start is
  already strong); if the refinement moves within Spearman vs L1 below 0.9 it becomes its own family, otherwise its
  columns join L1's head. Standalone with head 0.800-0.810. P about 0.3 of being a separate kept family.
- **Cheap prototype.** `mg_l2_mnl.py`: torch CPU, batches of 16k slates, <= 10 min, < 1.5 GB; report raw AUC/within/Spearman vs
  blend, rglgb and L1 after each epoch; pass if raw >= L1 raw + 0.008 or Spearman vs L1 <= 0.90.
- **Leak note.** Same data rule as L1; the user's own post-cutoff history is used only through its own fold-in (a few Adam
  steps on that user's vector with items frozen).

## L3 [CODED: mg_l3_clickals.py, box job draft in JOBS_DRAFT.md; Q49 cleared by Adarsh (his Q49 = Russ-YANG factor code only)] Click-only lineage: BM25-weighted implicit ALS with NO skip information anywhere
- **Mechanism.** The two strong lineages both read the 3.6M skip rows (rglgb as WALS confidences, the team as probability-
  weighted Rocchio skips and the softmax contrast); the skip-induced estimation noise is therefore SHARED. A lineage that
  never sees a skip (factors from the click log only, head columns from clicks and exposure counts only, no i_ctr) is
  orthogonal to that noise component. v4 -> v5 on the board (fine-tuned taste without / with skips, 0.8140 / 0.8161) says
  skips are worth about 0.002, so parity is within reach.
- **Why it is not Q49.** Q49 keeps rglgb's inputs (skip confidences, its 204 columns) and swaps the factor estimator
  (BPMF / reseeded WALS). L3 changes the INPUTS (no skips) and the head; the factor estimator (uniform-confidence iALS
  on the BM25 click matrix, or simply the SVD stage the team already has at K 24) is incidental. If Adarsh objects, drop.
- **Expected.** Raw 0.72-0.75 (the team's svd_full_cos class), head 0.795-0.805, within Spearman vs blend 0.93-0.96.
  P(pass) about 0.3, gain if passed +0.0002 to +0.0004.
- **Cheap prototype.** iALS (own 30-line numpy ALS, alpha 20, lambda 1, K 32, 15 sweeps, < 1 GB, < 8 min) at day 3 and day 4
  cutoffs; head as in L1 step 3 but with the click-only column set; pass bar as L1.
- **Leak note.** As L1 (click log < c, own history in the fold-in only).

## L4 [OPEN, low; run only if L1-L3 die] User-free signed item-item embedding (SGNS on co-clicks + within-slate loser pairs)
- **Mechanism.** Item geometry from item-item evidence only: positive pairs = two items clicked by the same user before c;
  negative pairs = (clicked j, skipped i) from the same slate (direct "j beat i for this user" evidence, which plain SGNS
  (Q14, 0.746) never saw). GloVe/SGNS with the negatives as explicit -1 targets, K 32, torch, 8 epochs, warm-started from
  the co-click SVD basis. User = history mean (+ own post-cutoff history for free). Head as L1.
- **Why it decorrelates.** No user parameters, no user-item matrix at all; the information path (item-item) is one both
  lineages use only as side columns (cf_cos_*, cooc).
- **Expected.** 0.77-0.79 standalone: below the bar; weak families got zero weight (Q45). It is here as the decorrelation
  floor and because it is cheap (< 10 min, < 1 GB). P(kept) about 0.1.
- **Leak note.** Pairs from events with e_ts < c and history entries with h_ts < c only.

<!-- magpie-discoverer round 2 (2 Nov 2026, early). No compute on the laptop; everything below is sized for Luka's box
     (~64 cores, ~400 GB, < ~10 h per job) and posted through agent-exchange/BOX_JOBS.md by the coordinator. Status seen:
     L1 handed to the box (JOB-magpie-1/2: K16/K32 heads + 8-config grid + finals, gate pending). Box claims (box/QUEUE.md,
     box/RESULTS.md on claude-dev): A1/A2/A4 fine-tune losses all rho >= 0.94 vs the production geometry ("the SVD init
     carries the geometry; random inits never learn"), D raw-ID choice net 0.54 (parked), B feature drops, C populations,
     E K14 SVD_ROW/COL rotations. Adarsh: rglgb rinse, Q49 BPMF/WALS on rglgb's inputs, Q50 LightGCN. wasabi Q35/W6 dead.
     Two facts drive this round: (i) every strong family's errors are pinned by the geometry it was INITIALISED in, not by
     its loss or learner (box A grid; team GBDT vs MNL net rho 0.977; rglgb's WALS 0.906); (ii) L1 is the only geometry we
     own at rho 0.85 (raw cos 0.774 vs the team's sph_full 0.788). So: carry strength INTO L1's geometry (L5), remove its
     estimator variance (L6, L7), and add sibling estimators on the same observed-only matrix (L8, L9). L2 (exact-likelihood
     refinement from the L1 warm start) stays the best theory lever; run it on the box at full data (all 7 cutoffs, 16
     threads, EP 6, 3 GAM values) as soon as JOB-magpie-1's gate is in, rather than as a laptop prototype.
     Gate for all items: box/gate.py (house rule), outputs as mg_l1_sals.py: data/<OUTN>_va.npy in the pool's va_rowidx
     order (+ data/mg_l1_Rva.npy) and data/l1/<OUTN>_ev.npy in eval.npz row order (+ mg_l1_Rev.npy = arange). -->

## L5 [CODED: mg_l5_l1init.py + mg_l5_build_ft.py + mg_l5_driver.sh, box job draft JOB-magpie-L5 in JOBS_DRAFT.md; arms K16 x FT_EPOCHS 16/4/0; head = box/family.py LightGBM exposure family (no MNL nets)] Production recipe on L1's geometry: item fine-tune warm-started from the signed-ALS Q, then sphere-8 / vMF / exposure / LightGBM + MNL (the whole team head), in its own data folder
- **Mechanism.** The team's strongest machinery is downstream of the item vectors: 10-way softmax fine-tune (`pipeline.get_ft`),
  centre + top-8 PCs + normalise (`sphfit.py`), vMF posterior users, probability-weighted skips, exposure columns, LightGBM
  bag with backbone + Q28 rounds + 11-way MNL nets (`box/family.py` / `box/xfam.py`). All of it takes ONE input: the init
  matrix `Vn` of `build_ft.py` (today the popularity-normalised SVD, `svds(X)` with SVD_ROW 0.4 / SVD_COL 0.35). L5 replaces
  that init with L1's item factors Q (signed observed-only ALS, K16 or K24, row-normalised) and runs the production recipe
  unchanged on top. Arms: FT_EPOCHS in {0 (= L1's Q straight into sphfit), 4, 16}; K in {16, 24}.
- **Why it decorrelates.** The box's A grid shows the fine-tune never leaves its init's basin (every loss variant rho 0.97;
  a merely ROTATED SVD init, r0.5c0.5, already drops to 0.953). L1's Q is a different basin (raw within-Spearman 0.838 vs the
  blend, 0.855 vs rglgb): different loss (squared, explicit skips, no implicit zeros), free users, no popularity damping.
  The production head will pull the family toward the blend (the heads always do: L1's own head went 0.838 -> 0.852), but it
  starts 0.11 further away than any production sibling, so rho 0.92-0.96 is the plausible range.
- **Expected.** The production recipe adds about +0.03 over its raw sph_full (0.788 -> 0.8146 for lsfx24g). On L1's raw cos
  0.774 (FT may lift it to 0.78-0.79, as FT adds +0.055 over svd_uv in the team's own chain) that gives **0.800-0.812**.
  P(standalone >= 0.805 and rho <= 0.95) about 0.35; if it lands at 0.81 / 0.94 the binormal table says +0.0004 to +0.0007
  held-out, the largest single prize on this list. Failure mode: FT drags the geometry to the team's (rho > 0.96); the
  FT_EPOCHS=0 and 4 arms are the insurance (they trade a little strength for staying put).
- **Implementation sketch (coder).** (1) `mg_l1_sals.py MODE=raw`: add env `CUT` (cutoff, default C4) and write
  `data_l5/mg_l1_PQ_<TAG>_c<CUT>.npz` (P, Q) for c = day 1..7 (`1737331200 + d*86400`), K=16 and K=24, INIT=svd WS=0.1 LAM=3
  SW=20 (the JOB-magpie-1 config). 7 x 2 fits, each about 3-5 GB, 5-10 min on 16 threads; all in parallel.
  (2) `build_ft.py`: if env `FT_INIT_DIR` is set, replace the `svds` block with
  `Q = np.load(f"{FT_INIT_DIR}/mg_l1_PQ_K{P.K_SVD}_..._c{c}.npz")["Q"]; Vn = Q / (||Q|| + 1e-9)` (K_SVD must equal L1's K;
  assert shape (50000, K_SVD)). Everything after (`P.get_ft(c, Vn)` -> `ft_c{c}_k{K}_r0.4_c0.35_e{E}_lw0.3.npz`) is unchanged.
  FT_EPOCHS=0: save `V=Vn, b=0` under the same file name (no fine-tune).
  (3) Own data folder so no team cache is touched: `mkdir data_l5 && ln -s data/{train,eval,meta}.npz data_l5/`, then
  `KS=16 DAYS="1 2 3 4 5 6 7" DATA_DIR=data_l5 FT_INIT_DIR=data_l5 FT_EPOCHS=16 P=7 bash box/drivers/prep.sh` (prep.sh
  passes env through; the sphfit file name has no init tag, hence the separate folder per arm: data_l5_e16, data_l5_e4,
  data_l5_e0, and data_l5k24_*). (4) `K=16 DATA_DIR=data_l5_e16 TAG=l5e16 bash box/drivers/caches.sh`, then the reference
  xfam/family config with exposure (the `xb24`-style line of `box/jobs_k24.txt`, K16 names), VAL_DAY=4 val run -> gate ->
  final. Report per arm: standalone, within rho vs blend / rglgb / L1 head, gate folds. (5) If the FT_EPOCHS=16 arm is the
  strongest but rho > 0.96 and e4 is <= 0.95 at >= 0.805, keep e4; if two arms pass, keep the better and re-gate the other
  against pool + kept.
- **Resources.** Per arm: prep 7 x (FT 10 min + sphfit 20 min, 4 threads, 3-5 GB); caches about 1 h, 7-10 GB; family fit +
  nets about 1 h, 16 threads. Six arms (3 epochs x 2 K) about 3 h wall on 48 cores, < 60 GB total.
- **Leak note.** L1's fit at cutoff c reads only impressions/labels with e_ts < c and history entries with h_ts < c (as L1).
  `build_ft` / `sphfit` / caches are the production code with the leak-free sphfit fix (companion rates before c only).
  Pool rows and eval rows carry no post-cutoff history (first post-cutoff event per user). No eval labels exist.

## L6 [CODED: mg_l6_bag.py, box job draft JOB-magpie-L6 in JOBS_DRAFT.md] L1 variance bag: 8 random-init x 3 K signed-ALS fits per cutoff, columns averaged across fits, bigger LightGBM bag + an 11-way MNL head on the same columns
- **Mechanism.** Round 1 measured the L1 raw stage at two inits: random K16 cos 0.7645 at rho 0.786, SVD-init 0.7744 at rho
  0.838. The SVD init buys +0.010 raw at the price of +0.05 rho, i.e. it borrows the team's geometry to cut estimator
  variance. The box can cut that variance instead by averaging: M = 8 random-init fits (seeds 0-7) x K in {16, 24, 32} at
  every cutoff, with the dot/cos/posterior-variance/history columns computed per fit and AVERAGED (cos columns directly; dot
  columns after per-fit standardisation), plus the 8 per-fit `cosf` columns kept as separate inputs so the GBDT can weight
  them. Head: LightGBM 4 seeds x 900 rounds (lr 0.03, leaves 63, min_data 300) on frames days 1-3 (val) / 1-6 (final), and
  a second head, an 11-way MNL net (2 x 128 MLP on the standardised columns, slate softmax over the 10 rows + a learned
  no-click logit from the event-level columns, 6 epochs, Adam 1e-3), written as its own family `mg_l6mnl`.
- **Why it decorrelates.** Nothing from the team's chain enters (no popularity-normalised SVD, no FT, no sphere). Averaging
  random local optima removes the part of L1's error that is estimator noise and keeps its systematic difference (squared
  loss on observed cells, free users). Team evidence for both halves: 4-seed FT averaging +0.0009 val cos; GBDT vs MNL net
  on identical columns rho 0.977 and both earn blend weight.
- **Expected.** Raw averaged cos 0.780-0.788 (random-init bag should pass the single SVD-init fit); heads **0.800-0.806**
  at rho 0.86-0.90 (GBDT) and about 0.80 for the MNL head (rho 0.97 with the GBDT head, 0.88 with the blend). P(held-out
  >= +0.00005, 3/4) about 0.45 for the pair; expected gain +0.0002 to +0.0005 over pool + whatever L1 config the box keeps.
  This is the "make L1 stronger while keeping it decorrelated" route.
- **Implementation sketch.** `mg_l1_sals.py` -> `mg_l6_bag.py`: env `SEEDS=0,1,...,7`, `KS=16,24,32`, INIT=rand, A=0.3,
  WS in {0.1, 0.25} (one per K: 0.25 for K16, 0.1 for K24/32, from the round-1 grid), LAM=3, SW=24. For each cutoff run
  `fit()` for all (seed, K) in a process pool (24 fits x ~2-6 min on 4 threads each), store each fit's P, Q, G, b as
  float32 npz in `data_l6/`. `event_features` per fit with `raw_only`-plus (dotf, cosf, pvar, hmean_cos, hmax_cos, last_cos,
  qnorm, pnorm) then: mean and std across fits for each (16 columns), the 24 `cosf` per-fit columns, the counts/e_tb/e_dt
  once, the slate-relative set (dmax/dmean/rk/sm/lse) on the averaged dotf/cosf/pvar. About 110 columns. Frames: day d
  events (features from the cutoff-d fits) -> LightGBM; val = pool rows from the day-4 fits; final = eval rows from the
  27 Jan fits (MODE=final construction of mg_l1_sals.py, eval events appended). MNL head in torch CPU on the same matrices
  (rows grouped by event = `ev_rows`), writes `mg_l6mnl_va.npy` / `_ev.npy`. Outputs as L1 (pool va_rowidx order, eval row
  order); gate both; keep the better, re-gate the other against pool + kept.
- **Resources.** 7 cutoffs x 24 fits = 168 fits, about 4 min each on 4 threads -> about 45 min on 64 cores; features
  7 frames x 24 fits x ~3 min -> about 1.5 h on 32 processes (6 GB each); LightGBM 4 x 900 rounds on 3.4M x 110 (val) /
  6.4M (final) about 40 min on 32 threads, 12 GB; MNL net about 30 min. Total about 4 h wall, peak < 150 GB summed.
- **Leak note.** As L1: each fit at cutoff c uses e_ts < c impressions/labels and h_ts < c history only; a row's own history
  enters only its own columns; frame rows at cutoff c are events in [c, c + 1 day) scored with the c fits; eval dummy labels
  are never read.

## L7 [CODED: mg_l7_bpmf.py, box job draft JOB-magpie-L7 in JOBS_DRAFT.md] Bayesian signed observed-only MF (Gibbs BPMF on L1's matrix): posterior-mean and exact posterior-variance columns, initialised at L1's ALS solution
- **Mechanism.** Same observed-cell data as L1 (clicks +1, skips -0.3 at weight 0.1, nothing on unobserved cells), but
  instead of one ridge point estimate, a Gibbs sampler: p_u ~ N(mu_P, Lam_P^-1), q_i ~ N(mu_Q, Lam_Q^-1) with Normal-Wishart
  hyperpriors (Salakhutdinov-Mnih BPMF), observation noise sigma^2 fixed at 0.25 (arm: sampled). The per-user conditional is
  Gaussian with precision Lam_P + sigma^-2 * sum_i w_ui q_i q_i^T: exactly L1's normal matrix `G` with LAM replaced by the
  sampled Lam_P, plus a Cholesky draw; same for items. 400 sweeps (100 burn-in) starting from L1's ALS (P, Q), so the chain
  starts in L1's basin. Columns: posterior mean E[p_u.q_i], posterior sd, E[cos], P(p.q > slate max) (Monte-Carlo within-slate
  win probability, the quantity the AUC is about), plus L1's history/count/slate-relative set computed from the posterior-mean
  Q-bar; same head as L1.
- **Why it decorrelates.** It is L1's error structure with the thin-item variance integrated out rather than shrunk by a
  single ridge: the systematic part (loss, observed-only, free users) stays, so rho vs the blend stays about 0.85-0.9, and
  it is the natural "strong L1". Why it is not Q49: Q49 is BPMF/WALS on rglgb's inputs (implicit zeros, skip confidences,
  the 204 Russ-YANG columns); Adarsh's claim line explicitly leaves the signed observed-only matrix to magpie.
- **Expected.** BPMF over ALS/ridge is worth a few percent of error on sparse explicit data; here raw +0.005 to +0.012 over
  L1's 0.774, head **0.800-0.810**, rho 0.86-0.90. P(pass) about 0.3. Combined with L6 (an L7 posterior-mean column set
  inside the L6 head) it is the cheapest route to 0.81 in L1's basin.
- **Implementation sketch.** `mg_l7_bpmf.py` from `mg_l1_sals.py`: reuse `fit()` to build Wu/WTu/Wi/WTi and the ALS init;
  loop sweeps: (a) sample Lam_P, mu_P from the Normal-Wishart posterior given P (K x K, trivial), same for Q; (b) user step:
  `G = Wu @ Z(Q) * sigma^-2 + Lam_P`, `b = WTu @ Q * sigma^-2 + Lam_P mu_P`, mean = solve(G, b), draw = mean + solve(L^T, z)
  with L = cholesky(G) (numpy batched over 54,456 users, chunked 10k); (c) item step likewise. After burn-in accumulate, for
  the frame rows of this cutoff (events in [c, c+1 day) for train frames, pool rows for day 4, eval rows for 27 Jan: about
  1M rows, known in advance), running sums of p.q, (p.q)^2, cos, and the within-slate win indicator; also running means of P
  and Q. Write `data_l7/mg_l7_c<c>.npz` (sums, P-bar, Q-bar). Then the L1 `event_features` with Q-bar / P-bar for the history
  columns + the 4 posterior columns + their slate-relative versions; LightGBM as L1 (NR 800, 3 seeds). Outputs as L1.
  Arms: sigma^2 in {0.25, sampled}, K in {16, 32}.
- **Resources.** One sweep about an ALS sweep + batched Cholesky: 5-15 s at K16 on 16 threads, about 30 s at K32; 400
  sweeps = 1-3.5 h per cutoff; 7 cutoffs x 2 K in parallel on 14 x 8 threads, 5-8 GB each. Features + head as L1 (~1 h).
  Total about 5 h wall.
- **Leak note.** Identical data rule to L1 (e_ts < c, h_ts < c); the accumulated frame rows are scored, never fitted; eval
  dummy labels never read. Hyperparameters (Lam, mu) are learnt from pre-cutoff cells only.

## L8 [CODED: mg_l8_pairfac.py, box job draft JOB-magpie-L8 in JOBS_DRAFT.md] Pairwise-difference factorisation: squared loss on p_u.(q_click - q_skip) = 1 for every within-slate (click, skip) pair; no absolute targets, user effects cancel
- **Mechanism.** The AUC lives within slates. For every pre-cutoff clicked slate (about 250k at day 4) form the 9 rows
  d = q_j - q_i (j clicked, i skipped) with target p_u.d = 1 (a Bradley-Terry / RankSVM-style factorisation under squared
  loss). History-log clicks (735k pairs, mostly warm-up, no slate) enter as absolute rows p_u.q = 1 at weight w_h = 0.5 so
  that block is not lost; no-click slates enter either not at all (arm 0) or as p_u.q_i = -0.1 at weight 0.05 (arm 1).
  User step: closed form, G_u = sum d d^T + w_h sum q q^T + lam I. Item step: Jacobi with damping 0.5, each item a closed
  ridge solve with targets residualised on its partner (winner rows: 1 + p.q_loser; loser rows: p.q_winner - 1). 25 sweeps,
  init from L1's Q (random-init arm too). Head and columns as L1 (plus the per-row "expected margin" p.(q_i - mean_slate q)).
- **Why it decorrelates.** No absolute targets anywhere: the per-user no-click level c_u and the slate-level noise that L1,
  WALS and the team's binary labels all absorb into item/user norms are differenced away. rglgb's WALS (implicit zeros) and
  the team's FT (10-way softmax, no free users) do not use pairwise differences; the box's A4 (within-slate pairwise logistic
  fine-tune) stayed at rho 0.984 because it was the team's init without free users: here both change. Expected rho vs
  blend 0.83-0.88, vs L1 raw about 0.9.
- **Expected.** Raw 0.76-0.78, head **0.795-0.805**, P(pass) 0.25 alone; its best use may be as a column set inside the
  L6/L9 head (adds the one view the others lack).
- **Implementation sketch.** `mg_l8_pairs.py` from `mg_l1_sals.py`: build pair arrays from `ev_rows` of pre-cutoff clicked
  events (winner item, loser item, user); the user normal matrix is `sp.csr((1,(u,pair))) @ [vec(d d^T)]` with d from the
  current Q, so the same `Wm @ Z` trick as L1 works on the pair list (2.25M pairs x K^2 floats = 2.3 GB at K32 in float32,
  chunk by 500k pairs). Item step: scatter rows by item (winner and loser lists), `G_i = sum p p^T + lam`, `b_i = sum p * t`
  with t residualised on the current Q; `np.linalg.solve` batched. 25 sweeps; report raw cos/dot/margin at each 5 sweeps on
  the pool rows (within-AUC, rho vs blend / rglgb / L1 raw). Then `event_features` with (P, Q) and the L1 head. Outputs as L1.
- **Resources.** About 2x an L1 fit per sweep (two item lists): 5-10 min per cutoff at K16 on 16 threads; 7 cutoffs x 2 arms
  in parallel, 4-6 GB each; head as L1. Total < 2 h wall.
- **Leak note.** Pairs come from slates with e_ts < c only (their own labels are pre-cutoff); history rows h_ts < c; the
  scored slate contributes only its 10 items as columns, never a pair (no label). Eval dummy labels never read.

## L9 [CODED 2 Nov: mg_l9_adapters.py (mg_head adapters l2 l3 l7 l8 l12 l14 + pack merge) + mg_l9_driver.sh, job draft JOB-magpie-L9 in JOBS_DRAFT.md; run after JOB-magpie-15; L7 optional (L7_CACHE_DIR); soft-impute not built; untested, smoke first] Estimator-diverse column pack ("L1x"): one head over L1 (ridge), L7 (posterior), L8 (pairwise), L3 (click-only iALS, mg_l3_clickals.py), L2 (exact-likelihood refinement) and a soft-impute convex fit of the same signed matrix
- **Mechanism.** rglgb's strength over our raw-column heads comes from feeding THREE factorisations (WALS, ALS, SVD) and
  generative choice features to one LightGBM (204 columns). L9 does the same inside L1's basin: for each cutoff, the raw
  dot/cos/variance/history columns of every observed-only estimator we have, plus a sixth, soft-impute (nuclear-norm
  regularised completion of the signed observed matrix: iterate Z = SVD_lambda(W*T + (1-W)*Z) with randomized rank-64 SVD,
  60 iterations; the convex estimator shrinks singular values instead of rows, a different bias from every ALS), each
  estimator at 1-2 K values; all slate-relative versions; one LightGBM bag (4 seeds, 1200 rounds, lr 0.03) and one MNL net.
- **Why it decorrelates.** Every input is an observed-only / click-only estimator with free users or no users (L3), none
  from the team's SVD-FT-sphere chain or from WALS-with-zeros. The GBDT weights the estimators per row (thin items vs heavy
  users), which is where the single-estimator heads lose to rglgb.
- **Expected.** +0.003 to +0.008 over the best single L-head -> **0.805-0.812**, rho rising to 0.88-0.92 (a head over more
  views converges a little toward the blend). P(pass) 0.35 given L6/L7 land at >= 0.80. Gain if kept +0.0003 to +0.0006.
- **Implementation sketch.** `mg_l9_pack.py`: load the saved (P, Q[, G, b]) npz of each estimator per cutoff (L6 bag means,
  L7 P-bar/Q-bar + posterior columns, L8, L3's `fit()` output, L2's refined factors, soft-impute `mg_l9_si_c<c>.npz`),
  run the shared `event_features(raw_only=False)` per estimator with a column prefix, hstack, drop exact duplicates of the
  count columns, write per-frame float32 matrices to `data_l9/` (about 1M rows x ~350 cols = 1.4 GB per frame). Soft-impute:
  `scipy.sparse.linalg.svds` or `sklearn.utils.extmath.randomized_svd` rank 64 on the dense-free form (W*T sparse +
  low-rank Z kept as factors; the product with a test matrix is sparse @ dense + U(V^T X)), lambda in {2, 5}. Heads and
  outputs as L6. Gate against pool + whatever L-families were kept by then; also gate the pack as a REPLACEMENT for them.
- **Resources.** Soft-impute 60 x randomized SVD of a 54k x 50k implicit matrix: about 10 s each -> 10 min per cutoff, 6 GB.
  Features about 2 h on 16 processes (the per-estimator loops), LightGBM 1200 rounds on 3.4M x 350: about 1 h on 32
  threads, 25 GB; final frames (6.4M rows) about 2 h, 45 GB. Total about 6 h wall.
- **Leak note.** Inherits each estimator's rule (all pre-cutoff impressions/labels/history only); the pack adds no new data
  path. Head frames at cutoff c score events in [c, c+1 day) with the c fits; eval dummy labels never read.

<!-- magpie-discoverer round 3 (2 Nov 2026, early). No compute on the laptop; read-only review of origin/main
     agent-exchange/BOX_JOBS.md (JOB-magpie-1..6 posted; magpie-1/2 RUNNING; JOB-adarsh-r7-1 rgch choice head; JOB-wasabi-1/2),
     docs/LOOP_CLAIMS.md, origin/claude-dev box/RESULTS.md + box/QUEUE.md (A1/A2/A4 rho >= 0.94 dead, D parked, J1-J4 production
     grids K24/K16/r05) and research_notes/2026-11-02_literature_scan.md (the box session's own list: EASE+skips with
     box/easetest.py, graph-filter CF, choice-set IPW, CDM, ExpoMF, P(any) x share, generator checks). Not proposed below
     because someone else holds them: EASE / RP3beta / graph filters / ExpoMF / IPW / CDM (box scan), P(any) x share (box
     scan + feinmaster F4 dead + Q41 dead), rglgb rinses and the rgch head (Adarsh), populations and feature drops (box B/C),
     cold cohorts (feinmaster F1/F3/F5), VAL_DAY=6 exposure and TARGET_END (wasabi).
     Two facts drive this round. (i) About 30 magpie candidate score files will land on the box within a day (L1 K16/K32 +
     8-config grid, L2 a/b/c/k32, L3 x8, L6 x6, L8 x8): at the house gate's noise (hd.mean over 4 half-evaluations; a null
     candidate scatters about +-0.00005..0.0001) the best of 30 nulls clears the +0.00005 bar by chance. The box makes an
     honest (nested, many-rep, joint) selection cheap: L10. (ii) Fable's round-2 notes (claude-dev research_notes/2026-11-01)
     measured that within-event disagreement between families is a USER-evidence phenomenon (msd of in-slate rank 1.4 at
     u_imp 0 vs 0.7 at u_imp 30+; thin items matter less), and L1's own numbers agree: random-init items rho 0.786 vs SVD-init
     items rho 0.838, i.e. the free ridge user, not the item basin, buys most of L1's distance from the blend. L13 tests that
     directly and decides whether L5 (3 h) is worth running; L11 is the cheapest way to turn L1's distance into blend gain
     (as a column block, the route rglgb itself took to 0.8115); L12 is the one estimator class nobody holds (observed-only
     non-negative Poisson rate factorisation). All four are < 1 h of coding and < 4 h of box time. -->

## L10 [CODED, rank 1: tools/loop/mg_gate_nested.py, job draft JOB-magpie-L10] Honest selection over the magpie sibling pool: nested many-rep house gate + one joint Caruana over all L-candidates (wraps box/gate.py; minutes on the box)
- **Mechanism.** Three additions to `box/gate.py`'s house rule (Caruana 48 steps refit on random event halves, 2 reps x 2
  halves, cand vs base), each a few lines: (a) `--reps R` (default 20): more random event halves, parallel over reps
  (`multiprocessing`, one rep per process); report mean, SE across the 2R half-evaluations and the fraction > 0, so a +0.00005
  verdict comes with an SE instead of a 3/4 count. (b) `nested`: outer loop over R event halves; on the TRAIN half run the
  ordinary one-at-a-time gate for every candidate in a list file (`--cands cands.txt`, lines `name path rows`) using inner
  halves drawn inside the train half; select the best passing candidate (or, mode `greedy`, add candidates one by one while
  the inner delta stays >= +0.00005); then refit Caruana on the train half for base and base+selected and score the TEST half.
  Report the outer delta (honest) next to the inner delta (optimistic) and their difference = the selection optimism for this
  candidate set. (c) `joint`: Caruana over pool + ALL candidates at once vs pool, on the same outer halves; report each
  candidate's mean step count (which L-variants the greedy actually uses when it may take any) and the joint delta. The
  48-step Caruana is itself a regulariser, so the joint number is the realistic value of keeping several siblings.
- **Why it matters for the goal.** The qualification gap is +0.0006 and the team's gains per family are now +0.0001-0.0002,
  the size of the gate's noise. With ~30 siblings, the one-at-a-time "keep the best passing, re-gate the next against pool +
  kept" procedure (JOB-magpie-2's instruction) has an expected false-keep of about one SE (+0.0001) and carries nothing to
  the board; the joint Caruana can also show that two L-variants (e.g. an L1 head and an L8 head at rho 0.9 with each other)
  are worth more together than the best alone, which the sequential rule under-weights. This item does not add a family; it
  decides which of L1-L9's outputs go into the CSV and with what weight, and it gives every other magpie item an SE.
- **Expected.** Selection optimism for 30 candidates about +0.00008 to +0.00015 (max of ~30 draws at SE 0.00005-0.0001);
  the honest delta of the best L-family 0.5-0.7x the optimistic one. P(it changes which file is kept or its weight) about 0.6;
  P(the joint set beats the best single by >= +0.00005) about 0.3.
- **Implementation sketch (coder, < 1 h).** New file `box/gate_nested.py` importing the data-loading part of `box/gate.py`
  (pool `Z`, `W`, `kept`, `y`, `ev_of`, `load_va`, `caruana`) or copying it; inputs: the pool npz (`va_<fam>`, `y_va`,
  `va_rowidx`), `box/kept.json`, and a cands file listing `data/<OUTN>_va.npy` + `data/mg_l1_Rva.npy` (all magpie outputs
  share that row file; L3/L6/L8 write their own `_Rva.npy` with identical content). Halves = `np.repeat(rng.random(n_ev) <
  0.5, 10)` as in gate.py (rows are in events of 10). Run the inner gate on `tr` rows only (inner halves from `rng` seeded
  by rep). Output a table: candidate, alone AUC, rho_within vs pool, inner delta (mean, SE), outer delta (mean, SE), joint
  step share. Append to `box/gate_log.tsv` with verdict `NESTED`. Cost: one Caruana = 48 x (n_fam) AUCs on ~240k rows
  (~20-40 s single-thread); nested with 30 candidates and R=20: 20 x (30 x 4 + 4) Caruanas ~ 2,500 x 30 s = 20 CPU-h, i.e.
  about 25 min on 48 cores; `reps` and `joint` are minutes. Use `rankdata`-based AUC (`sklearn.roc_auc_score` is fine) and
  float32 matrices; RAM < 4 GB per process.
- **Resources.** 48 processes x 2-4 GB, 30-45 min wall for the nested run over 30 candidates; re-run after each new batch
  of outputs lands (L2, L3, L6, L8). No new data, no finals needed (val files only; the keep step still uses the ev files).
- **Optional step (needs coordination, not magpie's code):** a second-opinion gate at VAL_DAY=5 or 6 needs the whole r6_rg
  pool rebuilt at that cutoff, which means Adarsh's families and the rglgb pipeline (Russ-YANG code: already approved for
  Adarsh's rebuild, but a new use of it needs Luka's say-so). Only worth it if L10 shows the day-4 verdicts are within 1 SE.
- **Leak note.** Val labels only, in event halves, as the house rule already does; no eval labels exist; the nested
  procedure removes the selection leak (choosing a candidate on the same halves it is scored on). Outputs are verdicts and
  weights, not scores.

## L11 [CODED 2 Nov: mg_l11_cols.py + mg_l11_family.py + mg_l11_driver.sh, job draft JOB-magpie-L11 in JOBS_DRAFT.md; untested, smoke first] L1's signed-ALS column block INSIDE the production exposure GBDT (box/xfam.py `--extra`): the rglgb route, turning L1's rho-0.85 distance into a stronger production sibling
- **Mechanism.** rglgb beat our raw-column heads by feeding one LightGBM three factorisations (WALS, ALS, SVD) at once; the
  team's production GBDT sees one basin (SVD -> FT -> sphere -> vMF). L11 appends L1's per-row columns (dot0, cosf, pvar,
  hmean_cos, hmax_cos, last_cos, qnorm, pnorm and their slate-relative dmax/dmean/rk/sm/lse versions, about 20 columns, from
  `mg_l1_sals.py event_features(raw_only=False)` minus the counts the cache already has) to the production cache columns
  and trains the standard xfam/Q28 exposure bag (`xb24` reference line of `box/jobs_k24.txt`) with them. Arms: K16 single
  fit (JOB-magpie-1's config) and, once L6 lands, the L6 bag-mean columns; `--no-backbone` as a second arm because the
  backbone init (logit postU_pclick) ties the fit to the production geometry.
- **Why it decorrelates (and why it is not a rinse).** Q34 (4-seed averaged taste column, +0.00004) added a column at rho
  0.99 with what the GBDT had; L1's columns are at rho 0.84 with the blend (raw cos) and 0.85 after a head, the same distance
  rglgb's WALS columns have from ours. The GBDT can learn where to trust them (thin histories, where families disagree most),
  which a rank blend of two finished families cannot. The result stays a production sibling (rho 0.97-0.98 with lsfx24g),
  so the gain comes as a REPLACEMENT of lsfx24g/tsfx24g in the pool or as an extra family, both gated by L10.
- **Expected.** Standalone +0.0005 to +0.0015 over the xb24 reference (0.8146 -> 0.815-0.816); held-out over the r6_rg pool
  +0.00005 to +0.0002. P(>= +0.0001 held-out, 3/4) about 0.35. Cheapest +0.0001 on this list: every input exists on the box
  (J2 caches `data/s4b24_*` + `data_fb24/final_*`, L1 fits from JOB-magpie-1/2).
- **Implementation sketch (coder, < 1 h).** (1) `mg_l1_sals.py`: env `SAVE_COLS=dir`: in MODE=head, after `event_features`
  for each TRDAYS frame d, save `dir/mg_l1cols_c<d>.npz` with `rows` (train-row indices of the frame, the `Xrows` already
  built), `X` (float32, the non-count columns), `names`; for the val rows save `mg_l1cols_va.npz` keyed by `ri` (pool
  va_rowidx); in MODE=final save `mg_l1cols_ev.npz` keyed by eval row index (arange). Day-d frame rows are events in
  [c_d, c_d + 1 day) scored with the c_d fit, which is exactly xfam's block d (`blk` from the cache's `Rtr` time order:
  `assert (ets >= T0 + blk*DAY).all()`), so the join is by train-row index. (2) `box/xfam.py --extra dir`: for each block
  d, `np.load(f"{dir}/mg_l1cols_c{d}.npz")`, `pos = searchsorted(rows_sorted, Rtr[blk == d])`, assert found (every cache
  training row is a day-d event; if the L1 frame used TARGETS=all it covers them), hstack onto `Xtr[:, keep]`; same for
  Xva (join on `Rva` = pool va_rowidx; the cache's own Rva order differs from the pool's, so join by index, never by
  position) and for `final_Xev` (join on `final_Rev`). Column names appended to `cols` so `--drop` regexes still work.
  (3) Run: `python box/xfam.py --name xb24_l1 --mode val --data data --pre s4b24_ --extra data_l11` then the same with
  `--no-backbone`, then `box/gate.py gate` (and L10). Final with `--mode final --extra data_l11` only on a pass. Sanity:
  the LightGBM gain table must show L1 columns in the top 30 (if they rank below 60th the join is wrong or the columns
  are redundant; stop).
- **Resources.** L1 frames days 1-6 + val + eval with SAVE_COLS: one MODE=head run (TRDAYS=1,2,3, ~5 GB, 25 min) plus one
  MODE=final run (TRDAYS=1..6, ~10 GB, 1.5 h), both already scheduled in JOB-magpie-1/2 (re-run with the env set, or add
  the env to those jobs). xfam val bag ~7 GB, 16 threads, 40 min; final ~10 GB, 1 h. Total < 3 h wall.
- **Leak note.** The L1 columns for a row at block d come from the cutoff-d fit (e_ts < c_d impressions/labels, h_ts < c_d
  history) plus the row's own history and slate; identical to the cache's rule. Val columns from the day-4 fit, eval from the
  27 Jan fit; no eval labels read; the production exposure columns keep their own rule (impressions < c plus the scored slate).
- **As coded (2 Nov, coder L11; differs from the sketch).** No existing file edited: no SAVE_COLS in mg_l1_sals.py and no
  `--extra` in box/xfam.py. `mg_l11_cols.py` imports mg_l1_sals.py unchanged as a library (MODE=lib) and, one process per
  cutoff, scores EXACTLY the cache rows of that cutoff's block. The sketch's premise was wrong: the cache's training block d
  is `pipeline.train_events(c_d)` with TARGETS=all = all events in [c_d, c_d+1 day) PLUS each user's first event in
  [c_d+1 day, end), so L1's own head frames do not cover it; the new script scores the block's own events with the c_d fit.
  Blocks are recovered as xfam/family do and asserted (3 val / 6 final, c_d <= e_ts < end, whole 10-row events, every row
  joined). Trainer = `mg_l11_family.py`, a copy of claude-dev box/family.py (the production Q28 recipe the box runs on its
  fam2.sh lineages: Q11 + Q23 exposure, backbone, n* grid, x1.42 final) plus the L1 block (41 `l1_*` columns: dotf, cosf,
  pvar, dot_ucb, norms, history cosines, their slate-relative dmax/dmean/rk/sm/lse; counts/context and no-op fold-in
  duplicates dropped) joined by row index, a gain-rank SANITY line, outputs in the job's own dir. Arms l11_bb / l11_nobb /
  l11_ref (no L1 block, same run = the reference). Val columns use train data only (as mg_l1_sals head); final appends eval
  as mg_l1_sals final. The L6 bag-mean arm is not coded.

## L13 [CODED, rank 3, decision item for L5] Where does L1's decorrelation live: production sphere-8 items with L1's signed-ridge USERS (and the dual: L1's items with the Rocchio user). Two closed-form fits, no learning, decides whether L5 (3 h) runs
- **Mechanism.** Arm U (users): take the production item vectors at each cutoff (`data/sphfit_c<c>_k24_prod.npy`, 50,000 x 8
  unit vectors, built by box J1/prep.sh) as a FIXED Q and run only L1's user step once: p_u = (sum_i w_ui q_i q_i^T + lam I)^-1
  sum_i w_ui t_ui q_i with t = +1 for pre-cutoff clicks (train rows + history log), t = -0.3 at weight 0.1 for skips, lam 3;
  fold-in of the row's own history as in L1. Then L1's `event_features` and LightGBM head unchanged (K=8). Arm I (items):
  L1's SVD-init K16 Q with the team's user rule (mean of clicked q minus 0.8 x shrunk mean of skipped q, Rocchio), raw cos
  only. Report for both: raw within-AUC, within rho vs the blend / rglgb / L1 raw; for arm U also the head's standalone and rho.
- **Why.** L1 differs from the team in two places at once (item basin, user estimator). Round-1 numbers (random items 0.786
  vs SVD-init items 0.838 rho) and Fable's finding that family disagreement is user-evidence-driven both say the ridge user
  does most of the work. If arm U lands at rho <= 0.92 with standalone >= 0.80, the ridge user on the production geometry
  is itself a lineage at production-grade items (expected to beat L1's 0.795 because the items are the team's best), and
  L5 (production FT/sphere on L1's items) is pointless; if arm U is at rho >= 0.95 and arm I at <= 0.90, the basin matters
  and L5 goes to the top. The Rocchio mean ignores redundancy among a user's items (five near-identical clicks count five
  times); ridge discounts it through G_u, so the two user rules differ most for repetitive heavy users and for users with
  mixed click/skip evidence, a different axis from the item-side one.
- **Expected.** Arm U raw within 0.78-0.80 (production items are 0.79 raw), rho 0.90-0.95; head 0.800-0.812 at rho 0.92-0.96.
  P(arm U passes the prototype bar as a family) about 0.25; P(the pair of numbers changes the L5 decision) about 0.7.
- **Implementation sketch (coder, < 1 h).** `mg_l1_sals.py`: env `QFIX=path_template` (e.g. `data/sphfit_c{c}_k24_prod.npy`);
  in `fit(cut)`, if set: `Q = np.load(QFIX.format(c=cut)).astype(float32)`; assert shape (50000, 8); set K = 8; skip the SVD
  init and run the user solve once (the existing `solve(Wu, WTu, Q, NU)`), no item sweeps; return the same (P, Q, G, b) tuple
  so `event_features`, MODE=head and MODE=final work unchanged. Env `UROC=1` (arm I): after the normal L1 fit, replace P by
  the Rocchio rule computed from the same click/skip lists (`Wu @ Q` with +1 / -0.8-shrunk weights, row-normalised) and
  print the raw report only. Keep the sphfit day numbering in mind: cutoff c = T0 + d*86400, the file name uses c (check
  `box/drivers/prep.sh`). Outputs as L1: `data/mg_l13u_va.npy` (pool va_rowidx order) + `data/mg_l1_Rva.npy`, final
  `data/l1/mg_l13u_ev.npy` (eval row order).
- **Resources.** User solve at K=8: one chunked batched 8x8 solve over 54,456 users, seconds; features + head as L1 (~5 GB,
  30 min val, 1.5 h final). Needs the sphfit files for days 1-7 (box J1 output; if only K16 exists use `_k16_prod`).
- **Leak note.** As L1 (e_ts < c, h_ts < c); the production sphfit at cutoff c is the leak-fixed one (companion rates before
  c only); the row's own history enters only its own fold-in column. No eval labels.
- **Coded (2 Nov, magpie-coder-L13):** `mg_l13_qfix.py` (new file, copy of mg_l1_sals.py; job block JOB-magpie-L13 in
  JOBS_DRAFT.md). The real J1 file name is `data/sphfit_c<c>_k24_lw.npy` (not `_prod`), c = 1737331200 + d*86400.
  MODE=raw runs both arms and the full 2x2 (prod/L1 items x ridge/Rocchio user) in one process; MODE=head/final = arm U.
  The script refuses to start unless every needed file exists AND has a prep log (`<BOX>/box/logs/prep_data_k24_d<d>.log`)
  recording sphfit saving it, with `<BOX>/sphfit.py` carrying the leak fix: prep.sh skips existing files, so pre-fix
  copies (the laptop's 28 Oct `sphfit_*_lw.npy`) would otherwise slip through.

## L12 [CODED, rank 4: mg_l12_hpf.py, box job draft JOB-magpie-L12 in JOBS_DRAFT.md] Observed-only non-negative Poisson RATE factorisation (HPF with an impression offset): clicks_ui ~ Poisson(n_ui * theta_u . beta_i), closed-form CAVI, own head
- **Mechanism.** Gamma-Poisson factorisation (Gopalan, Hofman, Blei 2015) with the exposure count as an offset: for every
  observed pre-cutoff (user, item) cell, y_ui = number of clicks, n_ui = number of impressions (+ history-log clicks counted
  as one shown-and-clicked exposure each), rate theta_u . beta_i with theta_uk ~ Gamma(a, xi_u) (xi_u a per-user activity
  scale) and beta_ik ~ Gamma(c, eta_i) (eta_i a per-item popularity scale). Cells with n_ui = 0 contribute nothing (observed-
  only, like L1), skips are exact zero counts at known exposure (not a -0.3 target), and all factors are non-negative, so
  the geometry is a cone of "interest topics", not a sphere or a signed Euclidean space. Coordinate-ascent updates are closed
  form over the nonzero cells only (phi_uik proportional to exp(E log theta_uk + E log beta_ik); Gamma shape/rate updates
  with the offset sum n_ui E[beta_i] in the rate), 60 iterations, K in {24, 48}, no SGD (the Q45/box-D optimiser failure does
  not apply). Columns: E[theta_u . beta_i] (expected CTR), its posterior sd (Gamma variance propagated), log-rate, E[cos] of
  the normalised factors, history-mean/max cos, the L1 count set and slate-relative versions; head as L1.
- **Why it decorrelates.** No family uses a count/rate likelihood or non-negativity: WALS/ALS/SVD/L1/L8 are squared-loss
  signed or implicit; FT/L2/MNL nets are softmax; L7 is Gaussian-Bayesian. Popularity enters as a separate scalar (eta_i),
  not as a damped singular value, so thin items are shrunk toward their own CTR rather than toward the popular basis; light
  users are shrunk by xi_u toward the prior, a different shrinkage path from the vMF posterior. Adjacent to the box scan's
  item 5 (ExpoMF: Gaussian MF with a latent Bernoulli exposure; a deconfounder via Poisson factorisation of the IMPRESSION
  matrix): L12 instead models the click RATE given known exposure. If the box takes ExpoMF, L12 should still run (different
  likelihood), but tell them.
- **Expected.** Raw 0.73-0.76 (the iALS/svd_uv class; Fable's 6-sweep iALS K10 was 0.68-0.70 within, and the team's SVD 0.70),
  head 0.790-0.802, rho 0.84-0.90. P(prototype pass) about 0.2; its likelier use is as a column set in L9/L11.
- **Implementation sketch (coder, < 1 h).** `mg_l12_hpf.py` from the `mg_l1_sals.py` skeleton (same data load, `ev_rows`,
  `event_features`, head, MODE=head/final, outputs): build per cutoff the cell lists from `r_user/r_item/r_click` with
  `e_ts[r_ev] < c` (aggregate duplicates by `np.unique` on `u*NI+i`: y = clicks, n = impressions) plus history pairs
  (`h_ts < c`: y += 1, n += 1). CAVI in numpy: for the nonzero-y cells compute `phi` (cells x K, 735k x 48 float32 = 140 MB);
  Gamma params: `shp_theta[u,k] = a + sum_i y_ui phi_uik`, `rte_theta[u,k] = E[xi_u] + sum_i n_ui E[beta_ik]` (the offset
  sum is a sparse matmul `Ncsr @ Ebeta`), symmetric for items, xi/eta updates as in HPF; 60 iterations, print raw within-AUC
  and rho on the pool rows every 10. Hyperparameters a = c = 0.3, a' = c' = 0.3 (HPF defaults). Return (P = E[theta],
  Q = E[beta], plus the Gamma shapes/rates for the sd column) in L1's tuple shape so `event_features` works with a flag that
  swaps p.q for the rate columns. Outputs `data/mg_l12_va.npy` + `data/mg_l1_Rva.npy`, `data/l1/mg_l12_ev.npy`.
- **Resources.** Per cutoff: 60 iterations x (sparse matmuls on 4.4M cells + 735k x K phi) ~ 1-2 min at K48, < 4 GB;
  7 cutoffs in parallel; features + head as L1 (~5 GB, 30 min val, 1.5 h final). Total < 2.5 h wall.
- **Leak note.** Cells from impressions/labels with e_ts < c and history entries with h_ts < c only; the row's own history
  enters only its own fold-in (one user update with items fixed); eval dummy labels never read.

<!-- magpie-discoverer round 4 (2 Nov 2026, morning). Read-only: origin/main agent-exchange/BOX_JOBS.md (JOB-magpie-1/2
     RUNNING, 3-12 OPEN, adarsh-r7-1, wasabi-1/2), docs/LOOP_CLAIMS.md, origin/claude-dev box/RESULTS.md + box/QUEUE.md
     (J6 = public pipelines ATU / Riaz / Ife-Ojo / H1di as lineages, approved by Luka; EASE/RP3beta DEAD 0.54-0.55),
     research_notes/2026-11-02_fable_round3.md (box session's own list: ALS-population grid through the production recipe,
     rglgb rinse, MNL-net seed bags, 'oo' vectors, per-item scale) and the 2026-11-02 agent-exchange notes.
     First box number: L1 K16 head 0.79559 standalone, within 0.7862, rho 0.854 vs blend -> house gate +0.00006 (4/4).
     Reading: at rho 0.85 a family at 0.796 is worth +0.00006; rglgb at 0.8115 / rho 0.906 was worth +0.0014. The blend-gain
     curve is steep in between, so the job is +0.010 to +0.015 standalone INSIDE L1's basin, not more decorrelation. L1
     loses to production in two measurable places: within-event 0.7862 vs 0.8025 (-0.016: item geometry, 16 noisy dims
     against a generator that lives on the 8-sphere) and the head's inputs (no exposure block, frames without the
     eval-like later-first events, 2 seeds). L14 and L15 take those two; L16 is the implicit-zero population (the one that
     produced the bomb) through our own code and head; L17 prices the bar so the coordinator can stop early.
     Not proposed because someone holds it: exposure columns inside rglgb (Adarsh R2), sphere-projected WALS factors
     (Fable H3: needs Russ-YANG factors -> Adarsh/Luka), ALS grid taste pre-test and MNL seed bags (box list), public
     repos (box J6), W6 k^0.5 duplicate weighting (wasabi), day-6 gates (wasabi Q17 / L10 optional step). -->

## L14 [CODED, rank 1; mg_l14_sph.py, job block JOB-magpie-L14 in JOBS_DRAFT.md] L1-sphere: 8-dim sphere denoising of the signed-ALS items, ridge users re-solved on the sphere items (arms: PCA-8 after the sweeps vs spherical ALS every sweep), plus an item-posterior-variance column and a weak-zero (eALS) prior arm
- **Mechanism.** The simulator's items are unit vectors in exactly 8 dimensions (README "What we learned"); centring the
  fine-tuned vectors, keeping the top-8 PCs and normalising was the team's biggest single gain (v10, +0.0033 board on a
  K12 LightGBM; +0.015 within on FT vectors). L1's Q is a K16 ridge solution: 8 of its dimensions and all of its norms
  are fitted click noise (the norm encodes CTR, which the head already has as i_ctr). L14 applies the same denoiser to
  L1's own geometry and then runs L1's OWN user estimator on it: `Qc = Q - Q.mean(0); Q8 = Qc @ Vt[:8].T; Q8 /= ||Q8||`,
  then one more ridge user solve `P, G, b = solve(Wu, WTu, Q8, NU)` at K=8 (fold-in, pvar, history columns and the head
  unchanged). Arm B (spherical ALS): run the whole fit at K=8 from the SVD init's top 8 and re-project Q to the unit
  sphere after every item sweep (a projected ALS, the constraint the generator obeys). Riders, each a few lines:
  (i) item posterior variance `ivar = p' Gi^-1 p` from the item normal matrices (thin items, median 5 clicks, are where
  the within-AUC is lost: 79 % of rows, row AUC 0.805 vs 0.84), `dot_lcb = dotf - sqrt(pvar + ivar)`, slate-relative
  versions; (ii) weak-zero prior `W0`: `G_u += W0 * Q'Q`, `G_i += W0 * P'P` (eALS; every unobserved cell a zero at weight
  W0, closed form through one shared K x K Gram), a continuum between L1 (W0 = 0) and rglgb's WALS population;
  (iii) split skips: skips from no-click slates get their own target/weight (`ANC`, `WSNC`) since under the generator
  they are c_u evidence as much as taste evidence (L2 handles this by likelihood; this is the 3-line closed-form version).
- **Why it should reach the bar and stay decorrelated.** cosf (already norm-free) is L1's top column, so the norm half of
  the sphere gain is in; the dimension cut (16 -> 8) and re-solving users against denoised items is what is missing:
  expected raw within 0.7806 -> 0.786-0.795. L13's premise (the free ridge user carries most of L1's distance from the
  blend: random items rho 0.786 vs SVD-init items 0.838) says the projection moves the ITEM side toward the shared
  8-dim taste subspace and leaves the user estimator alone, so rho rises but stays well under 0.95.
- **Expected.** Head standalone **0.800-0.808** (with L15's head pack 0.803-0.812), within rho 0.87-0.92 vs the blend.
  P(standalone >= 0.805 and rho <= 0.95) about 0.3; P(held-out >= +0.00015 alone) 0.25, with L15 about 0.4. Relation to
  L5 e0 (JOB-magpie-7): L5 e0 puts the same projected Q through the PRODUCTION user rule (Rocchio / vMF) and head; L14
  keeps L1's ridge user and head. Run both; L13 says which half of L1 carries the decorrelation and therefore which to
  keep if both pass (re-gate the other against pool + kept).
- **Coder sketch (< 1 h; `mg_l14_sph.py` = copy of `mg_l1_sals.py`).** New env: `SPH` (0 / 8), `SPH_MODE` (`end` /
  `every`), `W0` (default 0), `ANC` / `WSNC` (default = A / WS). In `fit()`: (a) `SPH_MODE=end`: after the sweeps, centre
  + SVD of Q (`np.linalg.svd(Qc, full_matrices=False)`), `Q8` as above, keep `qnorm0 = ||Q||` and `qres = ||Qc - Q8_unnorm||`
  per item in `cnt` (two extra columns `i_qnorm0`, `i_qres` in `event_features`), set the module global `K = 8`, final
  user solve against Q8 -> G is 8 x 8 and everything downstream works. (b) `SPH_MODE=every` with `K=8`: after each item
  solve, `Q = Qc / ||Qc||` (centre + normalise; no SVD needed at K=8). (c) `W0`: inside `solve`, `G += W0 * (F.T @ F)` (F
  = the fixed factor; target 0 adds nothing to b). (d) `ANC/WSNC`: `ev_clk = np.bincount(r_ev, r_click, NE) > 0`; the skip
  rows with `~ev_clk[r_ev[pre_row]]` get target `-ANC` and weight `WSNC`; aggregate duplicates by `np.unique(key,
  return_inverse=True)` + `bincount` (sum of weights, weight-averaged target) instead of the current plain `np.unique`.
  (e) ivar: `_, Gi, _ = solve(Wi, WTi, P, NI)` once after the sweeps, `F["Gi_inv"] = np.linalg.inv(Gi)` (50,000 x 8 x 8);
  in `event_features`: `c["ivar"] = einsum("rk,rkl,rl->r", pf[er], Gi_inv[it], pf[er])`, `c["dot_lcb"] = dotf -
  sqrt(pvar + ivar)`, `c["tvar"] = pvar + ivar`, and add `"dot_lcb", "ivar"` to the slate-relative list. Keys read:
  train.npz `r_ev r_user r_item r_click e_user e_ts e_tb e_dt h_off h_item h_ts`; eval.npz the same in MODE=final (as
  mg_l1_sals). Outputs exactly as mg_l1_sals: `data/mg_l14_<arm>_va.npy` in pool va_rowidx order + `data/mg_l1_Rva.npy`;
  `data/l1/mg_l14_<arm>_ev.npy` in eval.npz row order + `mg_l1_Rev.npy`. Arms (val, all in parallel): `a` K16 SPH=8
  end; `b` K24 SPH=8 end; `c` K8 SPH every; each with W0 in {0, 0.003}; `d` = best of a-c with ANC=0.1 WSNC=0.05. Print
  raw within-AUC / rho vs blend, rglgb, L1 for every arm before the head (a 2-minute read on whether the projection
  helped). Finals only for arms that pass the house gate.
- **Box resources.** As L1: 3-5 GB and 15-25 min per val arm at 8 threads (7 arms in parallel: 30 min wall), finals
  8-12 GB and 1-2 h each. Gate with `box/gate.py gate --val-rows <job>/data/mg_l1_Rva.npy`, then L10.
- **Leak note.** Identical to L1: the fit at cutoff c reads impressions/labels with e_ts < c and history entries with
  h_ts < c; the projection and Gi are functions of that fit only; a row's own history enters only its own fold-in
  columns; the no-click flag of a skip row comes from its own pre-cutoff event; eval dummy labels are never read.

## L15 [CODED: mg_head.py + mg_l15_driver.sh, box job draft JOB-magpie-L15 in JOBS_DRAFT.md; plugged in: L1 only (adapter class `L1` in mg_head.ADAPTERS; L2/L3/L6/L8/L12/L14 need a ModuleAdapter subclass each); arms l15_l1 + control l15_l1_nox; waits for the box K24 caches] L-head upgrade pack for every magpie head (L1, L6, L7, L8, L12, L14): production exposure block joined from the box's K24 caches, TARGETS=all training frames, a bigger LightGBM bag and an 11-way MNL head, as one shared helper
- **Mechanism.** The production GBDT reaches 0.8146 from raw taste columns at 0.788-0.803; L1's head reaches 0.7956 from
  0.774. Part of that gap is the head's inputs, not the geometry: (a) the exposure block (Q11: +0.00175 val on a GBDT that
  already had everything else; L1's columns carry NO exposure information, so the gain should be at least as large and
  orthogonal to taste, i.e. it adds strength without adding rho); (b) frames: L1 trains on events in [c_d, c_d + 1 day)
  only, production on `pipeline.train_events` TARGETS=all = those PLUS each user's first event later than c_d + 1 day,
  the rows that look like eval rows (delay up to 168 h, stale features; round 14: first-event-only -0.0003, the mixed
  population is right) and about 1.3-1.7x more rows; (c) bag: 4 seeds x 900 rounds lr 0.03 leaves 63 min_data 300
  instead of 2 x 600 (production's n* grid found about 440 rounds at lr 0.05 with backbone; the heads here have no
  backbone); (d) an 11-way MNL net (2 x 128 MLP on the standardised columns, slate softmax over the 10 rows + a learned
  no-click logit from the event-level columns, 6 epochs Adam 1e-3) rank-averaged with the GBDT (team evidence: GBDT vs
  MNL on identical columns rho 0.977, both earn weight; the pair is worth about +0.0003).
- **Why it matters.** Every L-family is 0.01-0.015 below the bar; (a)-(d) are the cheapest +0.003 to +0.006 available to
  all of them at once, and (a) comes with no rho cost. Nobody holds "exposure block into a non-production head"
  (Adarsh's R2 is exposure into rglgb; the box's B grid drops it from production).
- **Expected.** +0.003 to +0.006 standalone per head (exposure +0.002 to +0.003, frames +0.0005 to +0.001, bag +0.0005,
  MNL rank-average +0.0003), rho +0.01 to +0.02. L1 0.7956 -> 0.799-0.801 alone; L14 + L15 0.803-0.812. P(some L-head
  reaches >= 0.805 with it) about 0.4; P(it turns an L-family's gate from +0.0001 into >= +0.00015) about 0.4.
- **Coder sketch (< 1 h; new file `mg_head.py`, imported by the L scripts with 3-line edits in MODE=head/final).**
  (1) `frame_events(c, end)`: `np.where((e_ts >= c) & (e_ts < c + DAY))[0]` union each user's first event in
  `[c + DAY, end)` (copy `pipeline.first_events`: `np.unique(e_user[m], return_index=True)`; do not import pipeline, its
  globals load caches); `end = C4` in val mode (no event at or after the val cutoff is ever a training target), `end =
  C7` (27 Jan) in final mode. (2) `extra_cols(rows, which)`: the production K24 cache on the box (J2: `data/s4b24_Xtr.npy`
  + `s4b24_Rtr.npy`, `s4b24_Xva.npy` + `s4b24_Rva.npy`, `s4b24_cols.txt`; final `data_fb24/final_Xev.npy` +
  `final_Rev.npy`; or the fam2.sh layout `box/work/k24/{v_*,final_*}`, both handled as in `mg_l11_cols.py`); select
  columns by regex env `XCOLS` (default `^(ex_|ui_imp|u_exp_|i_imp$|u_imp$|u_since_last_imp)`; read the real names from
  the cols file and print the list); join by train-row index (`searchsorted` on the sorted cache R, assert every frame row
  is found: with (1) the frame IS the cache's block, so the join must be exact; val rows = pool rows, a subset of the
  cache's Rva; eval rows = all of final_Rev). Return float32 X and names; `np.hstack` after `event_features`. (3)
  `lgb_bag(...)` with the bigger config and (4) `mnl_head(Xtr, ytr, evtr, Xva, evva)` in torch CPU (rows grouped by event
  via `ev_rows`), writing `<OUTN>m_va.npy`; `<OUTN>x_va.npy` = GBDT, `<OUTN>xm_va.npy` = rank average (probit ranks,
  equal weights). Outputs as mg_l1_sals (pool va_rowidx order + `mg_l1_Rva.npy`; eval row order + `mg_l1_Rev.npy`).
  Sanity: the gain table must show exposure columns in the top 20 (else the join is wrong). Apply first to mg_l1b (the
  kept config) as the control for the pack itself, then to L14's best arm, then to L6/L7/L8/L12 as their fits land.
- **Box resources.** Frames 1.3-1.7x L1's: val 6-8 GB and about 40 min at 16 threads, final 12-15 GB and about 2 h; MNL
  head 20-30 min. Needs the box's own J2 K24 caches (present: J2 RUNNING/DONE in box/QUEUE.md) and the L-family fits.
- **Leak note.** Exposure columns are the production cache's (impressions before each row's cutoff plus the row's own
  slate; leak-fixed sphfit not involved); later-first frame events have e_ts < the val cutoff in val mode and < 27 Jan in
  final mode, scored with the c_d fit (features as of c_d, labels at the event); no eval labels; the MNL head reads the
  same frames.

## L16 [OPEN, rank 3; coordinator: confirm ownership before posting] Implicit-zero population through OUR code and OUR head: own-code WALS / eALS fits of the full user x item matrix (every unobserved cell a confident zero, skips at extra confidence, no-click slates in or out) as `FT_INIT_DIR` arms of the L5 pipeline (JOB-magpie-7)
- **Mechanism.** The only bomb of this phase came from an item geometry fitted on a DIFFERENT DATA POPULATION: WALS over
  all 2.7 billion cells with skip confidences (rglgb raw rho 0.906 at 0.8115). Our production chain never sees an
  unobserved cell; L1 never sees one either (observed-only), which is why L1 and rglgb are themselves at rho 0.871. L16
  fits Hu-Koren-Volinsky WALS with our own 40 lines (closed form: `G_u = Q'Q + Q'(C_u - I)Q + lam I` over the user's
  observed items only, `b_u = Q' C_u p_u`; preference 1 for clicks (train + history log), 0 for skips and unobserved;
  confidence 1 + alpha for clicks, 1 + beta for skips, 1 for unobserved; random init, 15 sweeps; arms alpha in {40, 200},
  beta in {0, 20}, K in {8, 16}, no-click-slate skips at beta or at 0) and hands Q to the L5 pipeline unchanged
  (`mg_l5_build_ft.py` rotates onto Q's singular axes, row-normalises, fine-tunes FT_EPOCHS in {0, 4, 16}, sphfit, caches,
  `box/family.py` exposure family, gate, final). Pre-test before any production arm (2 minutes per cell): raw within-AUC
  and within rho of cos(history-mean q, q_i) on the pool rows vs blend / rglgb / L1; only cells with within >= 0.775 and
  rho <= 0.90 go on.
- **Why it should reach the bar.** rglgb's Russ-YANG LightGBM (204 columns, no exposure, no sphere) reaches 0.8115 on
  WALS factors; our production head adds exposure (+0.0017), the sphere-8 denoiser (+0.015 within on FT vectors) and the
  Q28 recipe, so WALS geometry + our head should land at 0.808-0.815. rho: the box's A grid says the fine-tune stays in
  its init's basin (0.97 to its init), and WALS's basin is 0.906 from the blend, so 0.91-0.95 after the head is the
  plausible range; FT_EPOCHS 0 / 4 arms are the insurance.
- **Expected.** Standalone **0.805-0.814**, rho 0.90-0.95; held-out +0.0003 to +0.0007 if kept; P(pass) about 0.35.
  Independent of L14/L15 (different basin), so it is the item to run if L13 says the item basin matters (arm I at rho
  <= 0.90) and L5-from-L1 lands under 0.805.
- **Ownership.** Own code, our head: it is not Adarsh's Q49 (Russ-YANG factor variants into the Russ-YANG LightGBM) and
  uses no competitor code, so no approval is needed for the code; but it is adjacent to Q49 and to the box session's
  round-3 list item 1 (ALS-population grid through the production recipe, not yet in box/QUEUE.md). The coordinator
  should confirm with Adarsh and the box session before posting; if the box has started its ALS grid, L16 reduces to the
  L5-pipeline hook for its passing cells (one env variable).
- **Coder sketch (< 1 h; `mg_l16_wals.py`).** Reuse `mg_l5_l1init.py`'s data load and output format: write
  `data_l16q/<arm>/mg_l1_PQ_K{K}_c{c}.npz` with the keys `mg_l5_build_ft.py` asserts (`Q`, `P`, `cut`, and the config
  strings `A LAM WS SW INIT SEED`, filled with the WALS values) for c = T0 + d*DAY, d = 1..7. Fit: per sweep, `QtQ = Q.T @ Q`
  once; for users in chunks of 10k, the observed-cell correction `Q'(C_u - I)Q` is the same sparse-times-outer-product
  trick as L1's `solve` with weights `C - 1` (`G = QtQ + (Wm @ Z) + lam I`, `b = Wm_cp @ Q` with weights `C * p`),
  batched `np.linalg.solve`; items symmetric. Then `mg_l5_driver.sh` with `FT_INIT_DIR=data_l16q/<arm>` and its own
  DATA_DIR per arm (`box/work/l16<arm>e<E>`); arms `K:FT_EPOCHS` = `16:0`, `16:4`, `8:0` on the two best pre-test cells.
  Keys: train.npz `r_ev r_user r_item r_click e_ts h_off h_item h_ts`, eval.npz histories for the 27 Jan fit (as L5).
  Outputs: the L5 pipeline's (`fam_X_pva_bag.npy` + `fam_X_Rva.npy`, `l1/fam_X_ev.npy` + `final_Rev.npy`).
- **Box resources.** WALS fits 3-5 GB, 5-10 min each at 4 threads (7 cutoffs x 6 cells in parallel: 15 min); per
  production arm as L5 (prep 7 x 30 min at 4 threads, caches 1 h, family 1 h): 3 arms with ARM_P=2 about 4 h wall, < 60 GB.
- **Leak note.** Fits at cutoff c use train impressions/labels with e_ts < c and click-log entries with h_ts < c; the
  zeros are the absence of such data, not later data; downstream is the L5 pipeline's leak-fixed production code.

## L17 [CODED, rank 4: tools/loop/mg_price_bar.py, job block JOB-magpie-L17 in JOBS_DRAFT.md; untested, smoke first; minutes on the box, decides how long to keep pushing L14/L15] Price the bar for the magpie basin: held-out house-gate delta as a function of (standalone, within rho) for synthetic candidates built in L1's direction, next to the binormal prediction
- **Mechanism.** We know two points: 0.796 at rho 0.85 -> +0.00006 and 0.8115 at rho 0.906 -> +0.0014 (and the round-15
  binormal model, calibrated on rglgb at 0.93 of actual). The allocation question for the last 48 h is what standalone an
  L-family needs at rho 0.87-0.92 for +0.0003, and whether two siblings at rho 0.90 with each other beat the best one.
  Build synthetic candidates `z = z_blend + beta * z_L1 + gamma * z_noise` (probit ranks of the r6_rg blend from
  `box/kept.json` weights, the mg_l1b head, white noise; within-event, not global, since within rho is the gate's
  currency), tune (beta, gamma) to hit standalone in {0.796, 0.800, 0.804, 0.808, 0.812} x within rho in {0.85, 0.88,
  0.91, 0.94}, and run the house gate on each (Caruana refit on event halves, as `box/gate.py`; `tools/loop/mg_gate_nested.py
  --reps 10` for an SE). Second table: pairs of siblings sharing z_L1 with independent noise at rho 0.90 with each other,
  jointly vs the better alone. Print the binormal prediction (formula in `docs/R5_LOOP/diag/r15_binorm.py`) beside each
  cell as the check that the synthetic errors are not too kind.
- **Why.** If the table says +0.0003 at rho 0.88 needs >= 0.812, L14 + L15 cannot get there in time and the box should
  spend on L16 / L5 / L6 instead (and the coordinator can say so with a number); if it says <= 0.806, L14 + L15 are the
  right spend. It also gives L10 the expected size of a "two weak siblings" gain. P(it changes the allocation) about 0.6.
- **Coder sketch (30 min; `tools/loop/mg_bar.py`).** Inputs: pool npz (`va_<fam>`, `y_va`, `va_rowidx`), `box/kept.json`,
  `data/mg_l1b_va.npy` + `mg_l1_Rva.npy` (same row order as the pool). Within-event probit ranks: `rankdata` per 10-row
  event (rows are grouped by event in va_rowidx order; assert `r_ev[va_rowidx].reshape(-1, 10)` is constant per row).
  Solve (beta, gamma) by a 2-D grid (AUC and rho are monotone in them); for each cell call the gate's Caruana function on
  pool + candidate vs pool on R event halves. Output `logs_magpie/mg_bar.txt`: two tables (mean delta, SE, binormal).
  Caveat printed in the header: synthetic errors are a mix of blend + L1 + white noise, not a real family's structured
  errors; the binormal column and the two real points are the calibration.
- **Box resources.** Val files only; 20 cells x 10 reps x one Caruana (20-40 s) on 48 cores: about 10 min, < 4 GB per
  process. No finals, no new data.
- **Leak note.** Val labels only, in event halves, as the house gate already does; produces verdicts, not scores.

<!-- magpie-discoverer round 5 (2 Nov 2026, midday). Read-only: origin/main agent-exchange/BOX_JOBS.md (JOB-magpie-1 DONE,
     2 RUNNING, 3-16 OPEN; adarsh-r7-1; wasabi-1/2), docs/LOOP_CLAIMS.md, origin/claude-dev box/RESULTS.md, box/kept.json
     (mg_l1b w=2; k20r5lw6g passed +0.00008 and will be autokept), box/gate_log.tsv, box/drivers/autokeep.sh, the 2 Nov
     agent-exchange notes (wasabi fresh-eyes 1, cookie, box inbox). Angle this round: not another lineage (L14/L15/L5/L6/L9
     already raise strength in L1's basin) but the last-two-days questions: what the private board (70% of eval rows,
     random row split, INSTRUCTIONS.md) will see of what we keep, and which cheap blend-level moves nobody owns.
     Checked and NOT proposed: eval-covariate re-weighting of the gate (Adarsh Q42: eval-mix-weighted delta = plain; the
     VAL_DAY=4 split is first-event-per-user over days 4-6, repeat rows 2.5% vs eval 3.3%, Q5), per-cohort weights
     (feinmaster F8 dead, Q48 dead), blend-space changes (Q46/Q29 dead), P(any) x share (F4/Q41 dead), eval-slate item
     appeal (Q44 dead), delay handling (Q43 dead), day-6 second-opinion gates (wasabi Q17 / L10 optional). The two facts
     behind L18-L20: (i) the house gate's bar (+0.00005, >= 3/4 of 4 half-evaluations) sits at about one SE of a null
     candidate, and by 4 Nov the box will have gated 40-60 families (J3/J4 production knobs, J6, 30 magpie siblings),
     autokeeping every PASS one at a time; (ii) a public-board reading is paired: two files that share 99% of their
     ranking differ on the public 30% with an SE far below the +-0.00012 of an absolute score, so the board CAN confirm
     the kept set as a whole, but only if we know that paired SE. -->

## L18 [CODED: tools/loop/mg_l18_kept_honest.py (+ --bag-weights flag in mg_gate_nested.py), job block JOB-magpie-L18 in JOBS_DRAFT.md; untested, smoke first; run now + before the last upload] Honest value of the box's WHOLE kept set before the final pick: nested gate over kept.json + every PASS line, drop-one table, an SE rule for autokeep, and bagged Caruana weights for the box CSV
- **Mechanism.** `box/drivers/autokeep.sh` keeps every family whose re-gate passes the house rule (mean of 4 half-evaluations
  >= +0.00005, >= 3/4 > 0) and writes `box_auto_<n>.csv` once the kept gain reaches +0.00015. The 4 half-evaluations have an
  SE of about 0.00004-0.00006 for a null candidate (L10 analysis; mg_l1b's own folds span -3e-5..+9e-5), so the bar is about
  1 SE: roughly one null in six passes. With 40-60 families gated by 4 Nov, 5-10 null keeps are expected, each adding about
  +0.00006 of optimistic val and nothing private, while each extra column spreads the 48 Caruana steps thinner. L10 asks
  this question for the magpie siblings only; L18 asks it for everything the box keeps, with the pieces L10 already has:
  (a) `tools/loop/mg_gate_nested.py --no-kept --cands kept_all.txt --reps 20 --nested-mode greedy --greedy-max 12`: base =
  the r6_rg pool alone, candidates = every kept.json family plus every `PASS` line of `box/gate_log.tsv` not yet kept; the
  nested-greedy outer delta is the honest value of "autokeep as a procedure", next to the sum of the one-at-a-time deltas
  (optimistic) and the joint Caruana over all of them. (b) Drop-one: for each kept family f, `--kept kept_minus_f.json
  --cand f=VA@ROWS --no-joint --reps 20` gives f's marginal value against the OTHER kept families with an SE (the autokeep
  re-gate did this on 4 halves, in arrival order, so later siblings were judged against earlier ones but not the reverse).
  (c) The rule: a family stays only if its drop-one mean >= +0.00005 AND >= 2 SE (reps=20 gives SE ~0.00002); report the
  kept set under the current rule and under this one, and the full-val AUC and 4-fold numbers of both CSVs. (d) Rider,
  optional: bagged Caruana weights for `box/gate.py write`: average the per-fold step counts (`steps_of` already exists) over
  the 20 train halves instead of one full-val fit; compare on the outer test halves (fit-on-train vs bag-of-inner-halves),
  since the full-val weights cannot be scored in-sample. Caruana's own paper used bagged selection for exactly this variance.
- **Expected effect.** Honest value of the kept set = 0.5-0.8x the sum of the autokeep deltas (if the kept set says +0.0003
  on val, expect +0.00015-0.00025 honest); 1-3 kept families with a drop-one value inside +-1 SE. P(the rule changes the
  kept set or a weight) 0.6; P(the honest CSV beats the autokeep CSV on the outer halves by >= +0.00003) 0.35; the bagged
  weights: +-0.00002 expected, variance item (P(measurable) 0.3). The deliverable is the number Luka compares with the board.
- **Coder sketch (30 min, shell + 20 lines of Python; no new estimator).** `tools/loop/mg_l18_kept_audit.sh` in the box repo
  root: 1. a Python here-doc reads `box/kept.json` and `box/gate_log.tsv` (PASS rows; val path in column 3, rows file =
  same dir `fam_<N>_Rva.npy` for box families, `mg_l1_Rva.npy` for magpie files), writes `box/work/l18/kept_all.txt`
  (`name va rows`) and one `kept_minus_<f>.json` per kept family. 2. nested-greedy run (a). 3. loop over (b). 4. a Python
  tail that parses `box/gate_nested*.tsv` into one table: family, alone, rho, autokeep delta (from gate_log), drop-one mean
  +- SE, joint steps/48, verdict under rule (c); writes `box/l18_kept_audit.md`. 5. `box/gate.py write --out
  box_l18_honest.csv` after writing `box/kept_l18.json` (a copy of kept.json without the dropped families; do NOT overwrite
  kept.json: autokeep owns it; Luka decides which file to upload). (d) is a `--bag-weights` flag in mg_gate_nested.py:
  in `run`, for each outer rep also compute weights as the mean step count over 8 inner halves and score the test half.
- **Box resources.** Val files only. Nested-greedy with ~15 candidates, 20 reps: 20 x (15 x 4 + 12) Caruanas of 15-30 s =
  ~12 CPU-h, 15-20 min on 48 cores; drop-one 15 x 20 x 2 Caruanas = ~5 CPU-h. < 2 GB per worker. Re-run once on 3 Nov
  evening with the final kept set (the magpie siblings and J3/J4 finals land by then) and once more before the last upload.
- **Leak note.** Val labels only, in event halves, as the house gate; selection is made inside the outer train half and
  scored on its test half, so the optimism this measures is the selection leak itself. Outputs: verdicts, weights and one
  CSV from already-kept finals; no eval labels exist. Uses only box code (claude-dev, Luka's) and Adarsh's exported pool.

## L19 [CODED: tools/loop/mg_l19_pick.py, job block JOB-magpie-L19 in JOBS_DRAFT.md; --norg rider = Luka decision file only; untested, smoke first] Final-pick protocol for the 70% private board: the PAIRED public-board SE from a 30%-row bootstrap of val, P(public confirms a true delta) table, and a written rule for the last uploads (incl. an rglgb-free fallback file)
- **Mechanism.** INSTRUCTIONS.md: eval rows are split at random into public (30%, 158,817 rows) and private (70%); the
  final rank is the private AUC. Public and private are disjoint draws of the same distribution, so the public delta of a
  file over the incumbent is an unbiased, independent estimate of its private delta, and the question is only its noise.
  The absolute public SE is ~0.00012 (Q42), but the DIFFERENCE between two files is paired: both are scored on the same rows
  and labels, and only the pairs whose order flips contribute noise. For two files at within-event Spearman 0.99+ that SE
  should be several times smaller than 0.00012; val can measure it exactly. Draw B=400 random 30% row subsets of the
  479,090 pool rows (rows, not events: the split is by row), compute AUC_sub(file A) - AUC_sub(file B) for the pairs that
  matter (r6_rg pool vs pool + mg_l1b; pool vs pool + all kept; the autokeep CSV vs the L18 honest CSV; two L1 siblings),
  and report the SD = the paired public SE, the private SE (70% subsets, ~0.65x), and for true deltas d in {0.00005,
  0.0001, 0.0002, 0.0003, 0.0006}: P(public difference > 0) and P(the public ORDER of two files of equal true value
  flips). Also the winner's-curse column: expected public gain of the best of n equal files (n = 2, 3, 5, 10) = SE_paired
  x E[max of n normals], i.e. how much public "gain" picking the best upload fabricates. Second part, from the files Luka
  already has: val delta vs board delta for every paired upload since v94 (v94/v96h/v97 order, v100 +0.00052 on +0.00061
  val, v101 -0.00016 on a val-rejected add, r6 steps) as a carry table with its scatter, to state the val-to-private carry
  with an error bar instead of "about 1:1".
- **Expected effect.** Paired public SE about 0.00003-0.00005 for files sharing 95%+ of their rows' ranking (vs 0.00012
  absolute), so a kept-set gain of +0.0002 IS confirmable by one paired upload at 4-6 SE, while +0.00005 single-family
  keeps are not (1-2 SE), and the best of 5 equal uploads fabricates about +0.00005 of public score. P(the protocol
  changes which file is designated final vs "best public number") 0.5. Written rule to propose to Luka (coordinator
  decides; Adarsh's team greedy makes the file, this only picks among files): designate by honest val (L18) unless the
  paired public reading disagrees by > 2 SE_paired; never pick among > 2 near-equal files by public score alone; keep one
  upload slot on 4 Nov for the final file's paired check against the incumbent. Rider (Luka's decision, not a job): write
  `box_norg.csv` = Caruana over the pool WITHOUT rglgb + kept (`box/gate.py write` with a `--drop rglgb` flag, 3 lines) and
  report its val, because Russ-YANG/hw_comp has no licence and the Terms require declared, licensed third-party code at the
  5-6 Nov reproducibility check (memory note 1 Nov); the team should know what the licence-safe file scores before 4 Nov.
- **Coder sketch (30 min; `tools/loop/mg_pick_se.py`, box repo root).** Inputs: pool npz + json, `box/kept.json`, optional
  extra val files (`--cand NAME=VA@ROWS`). Build the rank-blend columns as `box/gate.py pool("va")/blend()` does, for the
  file list `--files` (pairs given as `A,B`). `rng.random(n) < 0.3` row masks x B; AUC via `rankdata` on the subset (n ~144k,
  ~0.1 s each): 400 x 6 pairs x 2 files = minutes single-core; `--jobs`. Output `box/l19_pick_se.md`: per pair the full-val
  delta, SE_30, SE_70, P(sign agrees) at each d (normal approximation with the measured SE), the winner's-curse row, and the
  carry table typed in from the board history (a small dict in the script; Luka supplies any value not in README/memory).
- **Box resources.** Minutes, < 3 GB. Val files only. Re-run with the final CSV pair on 4 Nov (seconds).
- **Leak note.** No eval labels exist; the public board is read only through Luka's uploads (10/day). The row-subset SE is
  a property of the files' val rankings, not of eval; nothing here changes any score file.

## L20 [CODED: tools/loop/mg_l20_basin.py, job block JOB-magpie-L20 in JOBS_DRAFT.md; run after the sibling val files exist; untested, smoke first] Basin consolidation: the equal-weight rank average of all magpie siblings that pass the prototype bar as ONE candidate (`mg_basin`), gated against the best single sibling and L10's joint set; zero new fits
- **Mechanism.** By 3 Nov the box holds 20-30 magpie val/final pairs in L1's basin (mg_l1b K16, K24, K32, the JOB-magpie-2
  grid, L6 bag heads, L14 arms, L8/L2/L12 heads, L15's upgraded head), each at standalone 0.785-0.80 and rho 0.83-0.88 vs
  the blend but rho ~0.9-0.95 with EACH OTHER. The sequential autokeep gives the first one w=2 and judges the rest against
  it; most then fail at +0.00000-0.00004 (mg_l1k32 already did at +0.00004) although the basin as a whole carries more
  signal than its best member: averaging siblings with mutual rho 0.9 cuts their head/fit noise (L6's premise at the column
  level, here at the score level, for free). `mg_basin` = rank average over the pool rows of every magpie val file with
  standalone >= 0.785 and rho vs blend <= 0.90 (optionally weighted by (standalone - 0.78)); its eval twin = the same
  average of the `_ev.npy` files (box/gate.py keep already rank-averages comma-separated ev files). Gate `mg_basin` vs the
  pool (+ non-magpie kept), vs pool + mg_l1b (does the basin beat its best member), and read L10's joint-Caruana steps for
  the same files as the comparison. Also two sub-baskets as arms: K-average (L1 K16+K24+K32 only) and estimator-average
  (L1 + L8 + L12 + L14 best arms), to see whether K or estimator diversity is what the average buys.
- **Expected effect.** Standalone of the basin average +0.003-0.006 over the best member (seed/K averaging of heads is
  worth that much in the production recipe: +0.0003 global per Q34-type column, +0.003 cos for vector bagging); house delta
  of mg_basin vs pool +0.00008-0.00015 against mg_l1b's +0.00006; vs pool + mg_l1b +0.00002-0.00006. P(mg_basin beats the
  best single sibling by >= +0.00003 on the house gate) 0.5; P(it passes the keep bar in place of mg_l1b) 0.6. Worth doing
  only because it is free; if L17's table says the basin needs >= 0.81 to matter, this is still the cheapest way to +0.004.
- **Coder sketch (20 min; `tools/loop/mg_l20_basin.py`, box repo root).** Read `box/gate_log.tsv` for magpie rows
  (`mg_` prefix) with alone >= 0.785 and rho <= 0.90; for each, load VA via its row file (same resolution as
  mg_gate_nested.resolve_rows) and align to va_rowidx; `rankdata` each, average, write `data/mg_basin_va.npy` +
  `data/mg_basin_Rva.npy` (= va_rowidx) and, where the `_ev.npy` twin exists in `data/l1/` of the job worktree, the
  rank-averaged `data/l1/mg_basin_ev.npy` in eval.npz row order (`mg_l1_Rev.npy`); print the member list and the alone /
  rho of the average. Then `box/gate.py gate --name mg_basin ...`, and `tools/loop/mg_gate_nested.py --cand
  mg_basin=... --cand mg_l1b=... --reps 20` for the SE and the joint. If it passes and beats mg_l1b: `box/gate.py keep
  --name mg_basin` with mg_l1b removed from kept.json (the box's call; L18's drop-one table shows whether both belong).
- **Box resources.** Seconds for the average, two gate runs (minutes). Members without finals are used in the val average
  only if their final is queued (JOB-magpie-2 rule: run the MODE=final line for any grid member that joins the basin).
- **Leak note.** A rank average of existing leak-free score files; each member's leak argument stands (fit at cutoff c reads
  e_ts < c, h_ts < c; eval scores from the 27 Jan cutoff). No labels used except in the gate.

<!-- magpie-discoverer round 6 (2 Nov 2026, ~06:00). Read-only: RESULTS.md, origin/main BOX_JOBS.md + LOOP_CLAIMS.md + the
     05:10 team note, origin/claude-dev box/RESULTS.md. No compute. Kept so far over r6_rg 0.81747: mg_l1b w2 (+0.00005),
     box k20r5lw6g w8 (+0.00007), mg_l14_b0 w4 (+0.00006) -> pool 0.81765, candidate box_mg_l14_b0.csv (+0.00018). Gap to
     15th still about +0.0004 on the board.
     The price of the bar, from five real points (house gate vs pool + kept): mg_l1b 0.7956 / rho 0.854 -> +0.00006;
     mg_l14_b0 0.8061 / 0.909 -> +0.00005; mg_l14_a0 (b0's sibling) 0.8059 / 0.909 -> +0.00004; L13 arm U (PRODUCTION
     items + L1 head) 0.8058 / 0.920 -> +0.00000; ATU exp13 (public competitor) 0.7985 / 0.893 -> +0.00000. Reading:
     (i) at 0.80-0.806 a family is worth <= +0.00006 whatever its rho; (ii) the same L1 head reaches 0.806 on L14's items
     and on the production items alike, so L14's items are now production-grade; what separates them is the item BASIN
     (L1 items rho 0.84-0.85 vs blend, production items 0.91-0.92; L13), and only the L1-basin version earns weight;
     (iii) the only lever left in this basin is the HEAD: the production recipe gets 0.8146 from production items where
     the L1 head gets 0.806 (+0.009). rglgb's profile (0.8115 / rho 0.906 -> +0.00139 on a pool that had no decorrelated
     member) is the target shape; with L1 + L14 already kept the marginal prize is smaller, +0.0001 to +0.0004.
     Pending, no numbers yet: JOB-magpie-15 (L15 head pack on L1), -14 (L17 price table), -5 (L6), -6 (L8), -8 (L7),
     -11 (L11), -12 (L12); JOB-magpie-7 (L5) SKIPPED by the box under the literal L13 rule; the 05:10 note asks for it.
     Not proposed: L7 on the sphere (same basin as L1, started from L1's ALS: rho ~0.95 with L14), L3 members (0.74, too
     far from truth to average in), more W0 / K8-every / split-skip arms (all failed), score-level sibling averages (L20,
     low: siblings 0.80-0.90 with mg_l1b added nothing). -->

## L21 [OPEN, rank 1 = JOB-magpie-7 un-skipped and trimmed] L14's items INSIDE the production head: L5 arms e0 + e4 (K16; K24 e0 if a slot is free). The production recipe on L1's sphere-projected items; the +0.009 head gap at the L1 basin's rho
- **Mechanism.** `mg_l5_build_ft.py` feeds L1's Q (row-normalised, rotated onto its singular axes) to `pipeline.get_ft`,
  then the production `sphfit.py` = centre + top-8 PCs + normalise. With FT_EPOCHS=0 that sphfit IS L14's `SPH_MODE=end`
  projection (same three operations on the same Q; L14's K16 and K24 arms were within 0.0003 of each other), so arm e0 is
  exactly "mg_l14_b0's item vectors with the production user rule and head" (vMF posterior, probability-weighted skips,
  Q11 + Q23 exposure, backbone, n* LightGBM bag, box/family.py). L13 says the user rule is irrelevant to the basin (ridge
  vs Rocchio 0.976), so the whole difference from mg_l14_b0 is the head: +0.009 on production items (0.806 -> 0.8146).
  Arm e4 (4 fine-tune epochs) is the insurance for strength; e16 is dropped (most likely to drift, and the box's A grid says
  FT stays within rho 0.97 of its init anyway, so e4 already tells us the direction).
- **Why it should pay where L13 arm U did not.** Arm U put PRODUCTION items through the L1 head: production-basin item
  errors, 0 weight. L21 puts L1-BASIN items through the production head: the head's columns (exposure, vMF shrinkage,
  i_ctr, counts) are shared with the blend and pull rho up, but the taste geometry, which is where families disagree
  (L13: U~I 0.843), stays L1's. Expected rho 0.92-0.95 vs blend, 0.93-0.96 vs mg_l14_b0 (the production head does to L14
  what L1's head did to L1 raw, 0.838 -> 0.854, and what sphfit did, 0.854 -> 0.909).
- **Expected.** Standalone e0 **0.811-0.815**, e4 0.812-0.816 (production head on production-grade items minus 0.001-0.003
  for the basin's thinner items); rho 0.92-0.95. Held-out vs pool + kept (incl. mg_l14_b0, which it will largely replace):
  **+0.0001 to +0.0004**; P(>= +0.00005, 3/4) 0.5; P(>= +0.00015) 0.3; P(rho > 0.96 and nothing) 0.25. Gate both arms vs
  pool + kept AND with mg_l14_b0 (and mg_l1b) dropped (L18 drop-one): if L21 earns weight the L14 head family is redundant
  and the CSV should carry L21 in its place, not both at half weight.
- **Coder sketch (0 h: already coded, box smoke untested).** `mg_l5_l1init.py` (K=16, days 1-7) -> `mg_l5_build_ft.py`
  (FT_INIT_DIR, FT_EPOCHS 0 / 4) -> `mg_l5_driver.sh` with `ARMS="16:0 16:4"` (the JOB-magpie-7 block, loop-magpie@b244555;
  arm `24:0` only if a third slot is free: needs K=24 in mg_l5_l1init and K_SVD=24 downstream). Report per arm, before the
  head: raw within-AUC and within rho of the sphfit cos column vs blend / rglgb / mg_l14_b0's rawcos file (a 2-minute read
  that the projection landed where L14's did: expected rho vs mg_l14_b0 raw >= 0.97), then the family's standalone, rho vs
  blend / rglgb / mg_l14_b0 / mg_l1b, gate lines, drop-one gate. Outputs: the L5 pipeline's (`fam_*_pva_bag.npy` +
  `fam_*_Rva.npy`, `l1/fam_*_ev.npy` + `final_Rev.npy`); gate with `box/gate.py gate --val-rows`.
- **Box resources.** Per arm: prep 7 x (FT 0-10 min + sphfit 20 min, 4 threads, 3-5 GB, all 7 in parallel), caches ~1 h
  7-10 GB, family + nets ~1 h 16 threads. Two arms in parallel: **~2.5-3 h wall, < 40 GB**. Final rides on the same
  pipeline (27 Jan cutoff, prep day 7 already in the loop).
- **Leak note.** L1's fit at c reads train impressions/labels with e_ts < c and click-log entries (train + eval users) with
  h_ts < c; get_ft reads clicked train events before c; sphfit is the leak-fixed copy (companion rates before c only); the
  caches / exposure block use impressions before each row's cutoff plus the row's own slate. No eval labels anywhere.

## L22 [CODED 2 Nov: mg_l15_driver.sh arms l15_l14 / l15_l14_nox / l15_l1l14 (L14CFG = b0, K=24 explicit; l1l14 = L1 + L14 column files merged by mg_l9_adapters pack; SMOKE_LIN), job draft JOB-magpie-L22 in JOBS_DRAFT.md, high priority (JOB-magpie-15: l15_l1xm 0.80160, PASS +0.00015 only with the exposure block); untested, smoke SMOKE_LIN=l1l14 first] L15 head pack on mg_l14_b0's columns: `LIN=l14 K=24` through mg_head.py (adapter exists in mg_l9_adapters.py); exposure block + TARGETS=all frames + 4 x 900 bag + MNL on the L1-basin columns
- **Mechanism.** The cheap half of L21: keep L14's own column set (dotf / cosf / pvar / ivar / history cosines and their
  slate-relative forms, the columns whose top-gain list the b0 head already shows) and give it the production head's
  INPUTS and SIZE, not its taste columns: (a) the production exposure block joined by row index (L1-basin columns carry no
  exposure information: orthogonal strength, no rho cost), (b) TARGETS=all frames (1.3-1.7x rows incl. each user's later
  first event, the eval-like rows), (c) 4 seeds x 900 rounds lr 0.03, (d) the 11-way MNL net rank-averaged with the GBDT.
  `mg_l9_adapters.L14` already wraps `mg_l14_sph` (fit at c_d + event_features, ev_clk rebuilt per call); its env defaults
  are the a0 arm (K16), so the b0 arm needs `K=24` set explicitly (ModuleAdapter uses setdefault, an explicit env wins).
- **Why it decorrelates (stays where L14 is).** No production taste column enters, so the taste geometry is L14's (rho
  0.909); the exposure columns are shared with the blend but describe exposure, not taste, so rho should move to 0.92-0.93
  only (L15's premise; JOB-magpie-15's `l15_l1` vs `l15_l1_nox` lines price it on L1 before this runs).
- **Expected.** Standalone **0.809-0.813** (exposure +0.002-0.003, frames +0.0005-0.001, bag +0.0005, MNL +0.0003 over
  0.80614), rho 0.92-0.93 vs blend, ~0.95 vs mg_l14_b0. Vs pool + kept (incl. b0): +0.00003 to +0.0001; as a REPLACEMENT
  of b0 (drop-one base): +0.00008 to +0.00015. P(keep-pass) 0.4; P(it beats b0 as the basin's representative) 0.6. Lower
  ceiling than L21 (the L1-style columns, not the vMF/Q28 set) but lower rho and ~1 h of box.
- **Coder sketch (0 h; job block = JOB-magpie-15's with three env changes).** `MG_ADAPTERS=mg_l9_adapters LIN=l14 K=24
  SPH=8 SPH_MODE=end W0=0 INIT=svd WS=0.1 LAM=3 SW=20 NAME=l15_l14b0 STEP=cols` per cutoff day (val days 1-3 + the day-4
  val block; final days 1-6 + eval), then `STEP=head` (and `NOEXPO=1` control `l15_l14b0_nox` only if the l15_l1 pair did
  not already price the block). Run only if JOB-magpie-15 shows `l15_l1` >= mg_l1b + 0.002 (0.7976+); else the pack is dead
  and L21 is the only head route. Sanity: exposure columns in the gain top 20; the l14_ prefix columns cosf_sm / dotf_sm in
  the top 10. Outputs as L15: `box/work/l15/l15_l14b0{x,m,xm}_va.npy` + `_Rva.npy` (cache Rva order), finals
  `l1/l15_l14b0{x,m,xm}_ev.npy` + `_Rev.npy`. Gate `xm` first, then x and m; gate vs pool + kept and with b0 dropped.
- **Box resources.** cols: 7 processes x ~25 min (K24 fit 3.3 GB each, as the L14 val arms); head val ~40 min 6-8 GB at 16
  threads, MNL 20-30 min; final ~2 h 12-15 GB. **~1.5 h wall val, < 3 h with the final.** Needs the box K24 caches (J2) and
  torch in .venv, as JOB-magpie-15.
- **Leak note.** As L14 + L15: the c_d fit reads e_ts < c_d and h_ts < c_d only (LEAKTEST=1 asserts it on the smoke); frame
  events have e_ts >= c_d and < C4 (val) / < 27 Jan (final); exposure columns are the production cache's (before the row's
  cutoff + own slate); eval labels never read.

## L23 [CODED: mg_l23_qavg.py + QLOAD hook in mg_l14_sph.py, JOB-magpie-L23 in JOBS_DRAFT.md; rank 3; ~1 h code, ~2 h box] Procrustes-averaged multi-estimator item basin on the 8-sphere: L14 (signed ALS), L8 (pairwise) and L12 (Poisson rate) item vectors each projected to the sphere, rotated onto L14's axes, averaged and renormalised; ridge users + L1 head on the average (and each projected member alone = the sphere rider for L8 / L12)
- **Mechanism.** L14 showed the sphere projection is what turns an observed-only item estimate into a near-truth one
  (0.796 -> 0.806) while leaving its basin (rho 0.909). L6 averages COLUMNS across same-estimator seeds and L20 averages
  SCORES across siblings; neither touches the item vectors, and the sibling gates say same-estimator siblings add nothing
  (their errors are shared). L23 averages the ITEM VECTORS across estimators with different error structure: signed ridge
  ALS (squared loss, explicit skips), pairwise-difference factorisation (within-slate click-minus-skip only, user effects
  cancel, no absolute targets) and HPF (non-negative Poisson rate with an impression offset, popularity in the rate not the
  direction). Per cutoff: project each member's Q to the sphere (mg_l14_sph's end projection: centre over observed items,
  top-8 PCs, normalise), align member m to the L14 anchor by orthogonal Procrustes over items observed in both
  (`U, _, Vt = svd(Qm[o].T @ Qa[o]); Qm_al = Qm @ (U @ Vt)`; reflections allowed), average with equal weights (arm w1) or
  weights (raw within-AUC - 0.75) (arm w2), renormalise; items unobserved in a member contribute nothing for it. Then ONE
  ridge user solve on the averaged Q8 (K = 8) and L1's head unchanged. Print per member and for the average, before any
  head: alignment cos (mean cos(Qm_al, Qa) over shared items: > 0.97 = redundant member, < 0.6 = noise member, drop it),
  raw within-AUC and within rho vs blend / rglgb / mg_l14_b0 raw. Only members with projected raw within >= 0.775 and
  alignment cos in [0.6, 0.97] enter the average: the same pre-test answers "which other item estimators are far from
  production yet near truth" and is the sphere rider for L8 / L12 standalone (their own heads run without it).
- **Why it decorrelates and should be stronger than its best member.** All members are observed-only estimators with free
  users (L8: cancelled users; L12: non-negative) and no SVD-FT-sphere or WALS-with-zeros input, so the average stays in the
  L1 basin (rho vs blend 0.91-0.93, vs mg_l14_b0 ~0.95); averaging three item estimates whose errors are only partly shared
  (alignment cos expected 0.85-0.92) shrinks item error the way seed-bagging the production taste vector did (+0.003 cos),
  but across estimators, where the shared part is the truth and the unshared part is each estimator's bias. Failure mode: L8
  / L12 items are too noisy on thin items (median 5 clicks) and drag the average below L14 alone; the pre-test and the
  (raw AUC - 0.75) weights are the guard, and the "average vs best member" raw line is read before the head is spent.
- **Expected.** Projected members alone: L8 head 0.800-0.806 (rho 0.88-0.91), L12 head 0.795-0.805 (rho 0.87-0.90).
  Average: raw within +0.005 to +0.01 over mg_l14_b0's 0.7925 -> head standalone **0.809-0.814**, rho 0.91-0.93.
  P(average beats b0 by >= 0.003 standalone) 0.45; P(keep-pass vs pool + kept) 0.35; as b0's replacement 0.45. Composable
  with L21: the averaged Q8 is a valid `FT_INIT_DIR` input (K_SVD=8, FT_EPOCHS=0) if it beats L14's items, a later arm.
- **Coder sketch (< 1 h; new `mg_l23_qavg.py` + a 6-line env hook in `mg_l14_sph.py`).** (1) `mg_l23_qavg.py` STEP=qsave,
  one process per cutoff c (days 1-7; MODE=head needs 1-4, final 1-7): import the members with `os.environ["MODE"]="lib"`
  exactly as `mg_l9_adapters.register` does (mg_l14_sph with K=24 SPH=8 SPH_MODE=end INIT=svd WS=0.1 LAM=3 SW=20 -> `fit(c)
  ["Q"]` is already on the sphere; mg_l8_pairfac with its JOB-magpie-6 defaults -> `fit(c)["Q"]`; mg_l12_hpf -> `fit((c,
  evs))[1]["ls"]`, or the `L12_CACHE_DIR` npz when JOB-magpie-12 left one, take `log(ls + eps)` before centring so the rate
  scale does not dominate the PCs), project the non-anchor members with a copy of the L14 end-projection block, align,
  weight, average, renormalise; write `data_l23q/mg_l23_Q8_<arm>_c{c}.npy` (50000 x 8 float32, zero rows for items no
  member observed) and `mg_l23_<m>_Q8_c{c}.npy` per member, plus the pre-test lines. (2) `mg_l14_sph.py`: env `QLOAD`
  (path template with `{c}`, default off): in `fit()` after the data build, `Q = np.load(QLOAD.format(c=cut)); assert
  Q.shape == (NI, K) and SPH == K` (set `K=8 SPH=8 KFIT=8`), skip the init and the sweeps and the end projection, keep
  `obs` from the data, `check_sphere(Q, obs)`, and continue at the final user solve (P, G, b, Gi_inv, counts, `cnt_x` =
  {}). The module-level `K` is already SPH when SPH is set, so event_features and the head run unchanged. (3) Heads:
  `MODE=head QLOAD=data_l23q/mg_l23_Q8_w1_c{c}.npy K=8 SPH=8 TRDAYS=1,2,3 NR=600 NSEED=2 OUTN=mg_l23_w1` (and w2; and
  `OUTN=mg_l23_l8` / `mg_l23_l12` with the member files = the sphere rider standalone lines). Outputs exactly as mg_l1_sals:
  `data/mg_l23_<arm>_va.npy` in pool va_rowidx order + `data/mg_l1_Rva.npy`; finals `data/l1/mg_l23_<arm>_ev.npy` +
  `mg_l1_Rev.npy` (MODE=final with `QLOAD` files for days 1-7 from a STEP=qsave run that appended eval histories as the
  members' final modes do). Gate as L14 (box/gate.py gate --val-rows), vs pool + kept and with b0 dropped.
- **Box resources.** qsave: 7 cutoffs x 3 member fits, FIT_NT=2, 3-3.5 GB each, 15-25 min (L12 CAVI possibly 30-40 min, or
  reused from JOB-magpie-12's cache); 8 at a time: **~1 h wall, < 30 GB**. Heads: 4 arms x (features + 2 x 600 rounds at
  K=8) ~20 min each, 3-5 GB, in parallel. Val total ~1.5-2 h; final for a passing arm 1-1.5 h, 6-8 GB.
- **Leak note.** Each member's fit at c reads impressions/labels with e_ts < c and history with h_ts < c (their own
  asserted rules); the projection, Procrustes rotation and average are functions of those fits only (no labels, no later
  slates); the user solve and head are L14's (a scored row adds only its own slate and its own pre-cutoff history, HCUT=1);
  eval dummy labels never enter a fit or a frame.

## L24 [CODED: tools/loop/mg_l24_joint.py, job block JOB-magpie-L24 in JOBS_DRAFT.md; rank 1; discoverer R7, 2 Nov; ~1.5 h code, < 1 h box] Cross-fitted JOINT head over the team pool: the pool families' probit ranks + the production exposure block + L1's columns in one small LightGBM (+ MNL) fitted on the val rows INSIDE the gate's own train halves; the "interaction over the rank blend" test, with the W0 artefact subtracted
- **Question it answers.** L15 says the only magpie gain above the noise floor is an INTERACTION (L1's decorrelated taste
  signal next to the exposure channel in one model). The team blend is a rank average with one weight per family: linear in
  probit ranks, no family x exposure or family x taste terms. Two team facts say exposure signal survives on top of the blend
  anyway: wasabi W14 (raw exposure columns over the r6_rg blend +0.00016) and feinmaster A1 `expo_resid` (a LINEAR two-column
  exposure residual on probit(blend): +0.00024 held-out 4/4, +0.00020 net of the W0 artefact). L24 asks whether a tree head
  over [family probits | exposure block | L1 columns] captures more than a linear residual: e.g. trust rglgb more where the
  user's exposure profile is thin (new user, own slate only), trust the production families where `ex_nimp` is large, trust
  L1 (`l1_cosf_sm`, `l1_pvar`) where the user has many observed cells and the exposure cosine disagrees with the taste
  cosine. The dead "learned L2 stackers (<= rank average)" were stackers over SCORES only; this one adds the two label-free
  column blocks that carry the interaction, which no score stacker had.
- **Mechanism (one small model, no refits).** Rows = the 479,090 pool rows (47,909 events). Features (~160): probit ranks of
  the 10 r6_rg families and the 4 kept box families (`box_pool.npz` on box-results / `box/kept.json`), their event mean and
  within-event centred versions (A1's `cen`: the between-event level stays in the model explicitly), the production exposure
  block for the pool rows (cache XCOLS 7 columns + `expo_val.npz` 38 Q11 columns, both row-aligned with the cache Rva, which
  covers every pool row: `mg_head.run_head` already does this join), and L1's ~75 columns from JOB-magpie-15's
  `data_l15/l1/mg_head_l1_val_c4.npz` (rows = Rva). Model: LightGBM binary, 31 leaves, min_data 500, lr 0.03, 300 rounds,
  feature_fraction 0.7, 2 seeds; MNL arm = `mg_head.mnl_head` on the same matrix (3 epochs); `xm` = probit-rank average.
  Fitted ONLY inside each gate train half (below), so no val label is ever used on the rows it scores.
- **Honest gate (the whole point; a plain `gate.py gate` on an out-of-fold file would leak).** The box house rule refits
  Caruana on random event halves (`box/gate.py`: rng seed 0, 2 reps x 2 halves) and its fixed-weight folds are the hash folds
  `(ev * 2654435761 % 2^32) % 4`. A stacker cross-fitted on the hash folds puts labels of test-half events into the model that
  scores other test-half events (through its parameters), so L24 reimplements the house loop: for each (rep, half): fit the
  stacker on the TRAIN half's events; its train-half predictions for the Caruana refit come from an inner 2-fold cross-fit
  inside the train half (so the weight is not fitted on in-sample stacker scores); predict the TEST half with the model fitted
  on the whole train half; Caruana (48 steps) base vs base + candidate on the train half, score the test half. Report mean
  delta, 4 folds, candidate steps/48; then the hash-fold fixed-weight line with the stacker cross-fitted over the 4 hash folds
  (clean for fixed w). Subtract the W0 artefact measured the same way (the fixed-weight r6_rg blend as a candidate gave
  +0.00004 in feinmaster's gate; print our own). Also gate the stacker with A1's two columns added to the base (if Nihal's
  `fm_exporesid_va.npy` is on the box) so the overlap with his family is known before the 3 Nov greedy. Keep bar +0.00010 net.
- **Expected.** Standalone 0.8178-0.8182 (the blend is 0.81773 with kept); within rho vs blend ~0.99 (it IS the blend plus a
  correction). Held-out vs pool + kept: **+0.00010 to +0.00030** before the artefact, +0.00006 to +0.00026 net; overlap with A1
  likely 50-70%, so vs pool + kept + A1: +0.00003 to +0.00015. **P(>= +0.00010 net vs pool + kept) 0.40**; P(>= +0.00010 with A1
  in the base) 0.2. Downside: a rank-0.99 candidate can take a large Caruana weight and shrink the others (as A1 did, 46/48):
  the eval mapping check (Spearman vs the blend's eval ranks > 0.99) and the fold table decide, not the full-val Caruana.
- **Coder sketch (new `tools/loop/mg_l24_stack.py`, ~250 lines, 1.5 h; runs from the box repo root like mg_gate_nested.py).**
  (1) Load the pool (`adx/pool_rg/pool_r6_rg.npz`) + `box/kept.json` families exactly as box/gate.py (`pool("va")`, `blend`),
  `y_va`, `va_rowidx`, `r_ev` of the pool rows; probit = `norm.ppf(rk)`; `cen` per event; event mean. (2) Join the exposure
  columns: `v_Rva.npy` / `v_Xva.npy` / `v_cols.txt` (XCOLS regex as mg_head) + `expo_val.npz["Ate"]` (rows = Rva) via
  `searchsorted` on Rva, assert every pool row found; L1 columns from the c4 col file the same way (names prefixed `l1_`;
  `LDROP` default `^l1_(e_tb|e_dt|u_clk|u_skip)$`, counts that the pool already encodes). (3) `house(rep, half)` as box/gate.py
  lines 107-114 but with `cand_train = inner_cv(train_half)`, `cand_test = fit(train_half).predict(test_half)`; LightGBM
  params above, `mnl_head` copied from mg_head (it is a module that runs at import; copy the 50 lines or guard with
  `if STEP ...`). (4) Lines: `L24 house: cand vs base +0.000xx folds [...] (k/4), steps n/48`, `L24 fixed w: ...`, `W0
  artefact: ...`, `net: ...`, standalone AUC, within rho vs blend / rglgb. (5) `--final`: fit on all pool rows (val labels are
  train labels for the 27 Jan model), features for eval rows = pool `ev_<fam>` probits (pool ev order -> eval.npz order via
  `ev_rowid`, as mg_gate.py) + `final_Rev`-aligned XCOLS from `final_Xev.npy` + `expo_final.npz["Ate"]` + L1
  `mg_head_l1_final_c7.npz`; write `box/work/l24/l24{x,m,xm}_va.npy` + `l24_Rva.npy` (pool va_rowidx order) and
  `l24{x,m,xm}_ev.npy` + `l24_Rev.npy`; `gate.py keep` only with the L24 house numbers quoted, never from a plain `gate` line.
  Smoke: `--smoke` = 1 rep, 50 rounds, no MNL.
- **Box resources.** Val: 4 house fits + 4 inner fits + 4 hash-fold fits of LightGBM on <= 240k rows x 160 columns: ~2 min each
  at 16 threads; MNL 3 epochs on 24k slates ~3 min each; whole run **< 1 h, < 6 GB**. Final < 10 min. Needs JOB-magpie-15's
  worktree (`../job_l15/data_l15/l1/mg_head_l1_{val_c4,final_c7}.npz`, `box/work/l15/expo_{val,final}.npz` or
  `box/work/k24/expo_*.npz`), the K24 caches, `box_pool.npz`/kept.json, torch.
- **Leak note.** Features are label-free (exposure block: impressions before each row's cutoff + own slate; L1 c4 columns:
  the C4 fit, e_ts < C4 / h_ts < C4) or the pool's own val predictions (models trained before C4). Val LABELS train the
  stacker only on events outside the half / fold being scored (asserted: no scored event id in the training set of the model
  that scores it); the full-val fit is used for EVAL rows only, where val labels are legitimate training data (all < 27 Jan).
  No eval labels anywhere. The gate artefact (W0 fitted on full val) is reported and subtracted, as feinmaster does.

## L25 [CODED (mg_head.py XPROD=1 xprod_cols, driver arm l15_l1xp, job draft JOB-magpie-L25), rank 2; discoverer R7, 2 Nov; ~0.5 h code, ~2 h box] Explicit cross-basis taste x exposure columns in the L15 head (head step only, no refits): products, differences and within-event forms of L1's taste columns with the production exposure columns, as `XPROD=1` in mg_head.run_head; arm `l15_l1xp` vs the kept `l15_l1xm`
- **Mechanism.** L15's gain needs the exposure block NEXT TO L1's columns (0.80160 with, 0.79703 without; gate +0.00016 vs
  -0.00000), so the GBDT is learning taste x exposure interactions with axis-aligned splits, which approximate products and
  differences of two columns badly (many leaves per interaction, min_data 300 starves them). Give the head the forms directly:
  for T in {`l1_cosf`, `l1_dotf`, `l1_cosf_sm`, `l1_hmean_cos`} and E in {`xp_ex_cos`, `xp_ex1_17`, `ex_cos` cache column
  if present, `ui_imp`}: `T*E`, `T-E` after per-column robust standardisation on the training frame (median/IQR, train rows
  only), and the within-event dmax / rank of `T*E` and `T-E`; plus `l1_cosf * log1p(xp_ex_nimp)` and `l1_pvar * xp_ex_nimp`
  (how much the exposure count should discount an uncertain taste estimate). ~40 columns. Nobody has tested explicit
  taste x exposure products in any head (Q16's learned bilinear metric was exposure x exposure, DEAD; Q35 was a residual
  taste COLUMN, not a product).
- **Why it may add and why it may not.** It adds if the interaction is a smooth function the trees undersell (then the
  product columns take gain from `xp_ex_cos` / `l1_cosf_sm` in the top-20 list and standalone rises). It does not add if the
  interaction is already saturated (0.80156 GBDT vs 0.80081 MNL, rho 0.962: the two heads agree, which suggests the function
  is mostly learned). Expected standalone **0.8020-0.8035** (+0.0005 to +0.002 over 0.80160), rho 0.88 unchanged; vs pool +
  kept (l15_l1xm in the base, so this is a REPLACEMENT test: also gate with l15_l1xm dropped): **+0.00000 to +0.00010**
  with it in, +0.00016 to +0.00026 with it out. **P(>= +0.00010 vs pool + kept) 0.20**; P(beats l15_l1xm as the basin's
  representative by >= +0.00005) 0.4.
- **Coder sketch (mg_head.py, ~40 lines, 0.5 h).** In `run_head` after `FN = lnames + xnames + enames`: if `XPROD`, select T
  by regex `XPROD_T` (default `^l1_(cosf|dotf|cosf_sm|hmean_cos)$`) and E by `XPROD_E` (default `^(xp_ex_cos|xp_ex1_17|
  xp_ex_nimp|ui_imp)$`), standardise each with train-frame median / IQR (NaN-safe), append `T*E`, `T-E`, and for each the
  `_dmax` and `_rk` over the 10 rows (`reshape(-1, 10)`, both train and test are whole events, asserted already); names
  `xx_<T>_<op>_<E>...`; add them to `EXPO_NAMES` so the SANITY line reports their best rank too. New arm in mg_l15_driver.sh
  `l15_l1xp) echo "LIN=l1 XPROD=1"` (reuses JOB-magpie-15's L1 column files and expo caches: `STEP=head` only). Gate `xm`
  and `x` vs pool + kept and with `l15_l1xm` dropped (scratch kept.json copy, as JOB-magpie-22 describes). Read first: top-30
  gain list (are `xx_*` columns in the top 20?), then standalone, then the gate.
- **Box resources.** Head val ~55 min 8 GB (as JOB-magpie-15), final ~55 min 16 GB; no col fits. **~2 h wall with the final.**
- **Leak note.** Products of columns that are each leak-free (L1 columns: fit at c_d with e_ts < c_d, h_ts < c_d; exposure:
  impressions before the row's cutoff + own slate); standardisation constants from training rows only; within-event forms
  use the row's own slate only. No labels in any feature.

## L26 [OPEN, rank 3; discoverer R7, 2 Nov; ~1 h code, ~2.5 h box] Exposure computed in L1's OWN item space, inside the L15 head: the user's impression-mean vector e_u (over observed cells, clicked or not) in the signed-ALS basis next to the signed user p_u; `(p_u - e_u).q_i` = taste beyond what the user is shown; the user's own shown-item z-score of the taste score
- **Mechanism.** The production exposure block lives in the SVD-of-impressions basis; L1's taste lives in the signed-ALS
  basis; the head can only relate them through splits. In ONE basis the comparison is exact: e_u = mean of Q over the
  user's pre-cutoff observed items (positives AND skips of the signed matrix, label-free as a set) plus the own slate; p_u is
  the signed ridge solution on the same cells. Columns per row: `ex_dot = e_u.q_i`, `ex_cos`, their `_dmax` / `_rk`,
  `gap = (p_u - e_u).q_i` (+ `_dmax`, `_sm`), `gap_cos`, `zshown = (p_u.q_i - mean_j p_u.q_j) / sd_j` over j in the user's
  observed items (how unusual this item's taste score is against what the recommender has been showing her), `n_obs`.
  In the simulator the recommender shows what IT believes the user likes (e_u = its belief in our basis); the click reveals
  the true utility; p_u - e_u is the direction the recommender under-serves, and its projection on the slate items is a
  within-event signal the exposure block cannot express (different basis) and the production family does not have.
- **Why it may fail (say it up front).** L13: the user rule barely matters (U~P 0.976), and wasabi Q35 (an exposure-aware
  residual taste column in the production sphere) died at taste-only within +0.00038. L26 differs in two ways: the columns
  sit next to the exposure block in the L15 head (the only place a magpie gain has appeared) and the gap is a per-item
  projection, not a user-level residual. Still the prior is weak: the SVD-impression exposure block already carries most of
  "what she is shown".
- **Expected.** Standalone **0.8020-0.8040** (+0.0005 to +0.0025 over 0.80160), rho 0.87-0.88 (slightly lower: the gap column
  is anti-correlated with exposure). Vs pool + kept with l15_l1xm in: +0.00000 to +0.00012; with it out: +0.00016 to
  +0.00028. **P(>= +0.00010 vs pool + kept) 0.20**; P(replaces l15_l1xm) 0.35. Run only if L25's `xx_*` columns reach the gain
  top 20 (evidence that explicit interaction forms are undersold) or if the box is idle.
- **Coder sketch (~1 h).** `mg_l1_sals.py`: env `EXL1=1` adds to `fit()` the per-user observed-item sets it already has
  (`pos`, `skp` as user*NI+item codes: `U_obs = np.r_[pos, skp] // NI`, `I_obs = ... % NI`), `Eu = bincount-mean of Q[I_obs]
  by U_obs` (zero for users with no cells), `mu_u, sd_u` of `(P[u] * Q[I_obs]).sum(1)` per user, `n_obs`; `event_features`
  adds the own slate to e_u ((n*Eu[u] + sum_slate Q) / (n + 10)), then the columns above with the `_dmax/_dmean/_rk/_sm`
  loop extended to `ex_dot`, `gap`. Adapter: `mg_head.L1.cfg()` must include EXL1 (one token) so the col files are not
  confused with JOB-magpie-15's. Driver arm `l15_l1ex) echo "LIN=l1ex"` with `lin_cfg l1ex = "$L1CFG EXL1=1"` and column
  dir `data_l15/l1ex` (col fits rerun: 4 val + 7 final). LEAKTEST covers it (the smoke randomises post-cutoff cells; e_u
  must not move). Gate as L25 (vs pool + kept and with l15_l1xm dropped).
- **Box resources.** Col fits 11 x ~25 min, 3 GB each, CP=7 -> ~1 h; head val 55 min 8 GB; final 55 min 16 GB. **~2.5 h.**
- **Leak note.** e_u, mu_u, sd_u use only cells of the c_d fit (e_ts < c_d) plus the row's own slate; no labels enter e_u
  (the observed SET is label-free; p_u uses pre-cutoff labels as L1 does); no user's later slates; eval dummy labels never
  read; later-first frame rows take the c_d fit as the cache does.

## L27 [OPEN, rank 4, NEEDS ADARSH'S OK before posting; discoverer R7, 2 Nov; ~0.5 h code once his factor files exist] rglgb's WALS user / item factors as a column block inside OUR L15 head (L1 columns + WALS columns + exposure block in one model), not inside rglgb
- **Mechanism and why it is priced LOW.** The second decorrelated signal the team has is rglgb's WALS-with-zeros factors
  (Spearman 0.906). The prompt-level idea "WALS x exposure in one head" is already Adarsh's R2 (`rgxe`: our exposure
  columns inside the Russ-YANG LightGBM, kept in r7_all). What R2 does not hold is WALS x L1 x exposure in one head. L13 /
  L17 price "more taste strength in a basin the pool already holds" at ~+0.00000, and a joint Caruana over all magpie
  siblings put weight only on the L1 x exposure signal (L10). So the expected marginal of adding WALS columns to the L15
  head is **+0.00000 to +0.00008** over pool + kept + rgxe; P(>= +0.00010) 0.10. The cheap proxy that needs no OK is in
  L24: rglgb's SCORE (and rgxe's, if its val file is on the box) as a stacker column next to exposure and L1 captures
  "rglgb x exposure x taste" on the val rows. Post L27 only if L24 shows rglgb's probit taking interaction gain (rglgb
  columns in the stacker's top 10 with exposure/L1 columns) and Adarsh agrees to export per-cutoff WALS P/Q files.
- **Coder sketch (if approved).** Adapter class `RG(ModuleAdapter)` in mg_l9_adapters.py reading his per-cutoff factor npz
  (days 1-3 + c4 for val, 1-6 + c7 for final; he owns the fits, we only read files) and emitting `rg_dot`, `rg_cos`, their
  `_dmax/_rk/_sm`, `rg_pnorm`; composite lineage `l1rg` through the existing pack (`lin_parts l1rg = "l1 rg"`). Head and
  gate as L22. **Box:** head only, ~2 h with the final, if the factor files exist.
- **Leak note.** His fits at c_d must use e_ts < c_d only (his R-series claims this; the smoke's LEAKTEST would assert it on
  our side only if the fit runs in-process, which it would not: state this limitation in the job).

<!-- magpie-discoverer round 8 (2 Nov 2026, ~09:40). Board 0.831295 (box_auto_2, +0.000417; held-out +0.00048, carry 0.87x);
     15th 0.831467 on 1 Nov; Adarsh's r7_all (rgxe + rggen, disjoint families) 0.831326, the box's own J8 rebuilds them for a
     joint file (~+0.0003..+0.0004 more: the largest single lever left, not ours). Phase One ends 4 Nov; final = private 70%.
     What the pool says about the questions asked this round (numbers from RESULTS.md / BOX_JOBS):
     (1) Head variance of l15_l14xm: x 0.81245 / m 0.81253 / xm 0.81336 with GBDT-vs-MNL within rho 0.962, so combining two head
         TYPES bought +0.0009 standalone; a same-type re-seed is the wasabi control's floor (+0.00006, 4/4). More GBDT seeds or a
         re-run is NOT a candidate; NSEED=6 MNL_SEEDS=3 ride along inside any rebuild (L28) where they are free.
     (2) Other basins in the upgraded head: L8 / L12 / L7 columns are already inside JOB-magpie-16 (L9 pack, running) with the
         exposure block, do not duplicate; L6 bag-mean raw 0.785 < b0 raw 0.7926 and sphere(bag) = seed-averaged L14 items
         (floor); L14 a0 (K16 end) is b0 at K16 (raw rho ~0.98: floor); L14 c0 (K8 spherical-every; rho 0.889 vs blend, 0.847
         vs L1) is the ONE realisation with a different geometry -> L29. L23's averaged items, if the PRETEST beats b0 raw, go
         through the same arm.
     (3) The gain site is exposure x L1-basin taste in one head; the exposure block itself has not been touched since Q11/Q23.
         Nihal's F1/A1 shows history items as exposure evidence is new information (+0.00020 net as a LINEAR rider on the
         blend); putting it at the interaction site is L28, rank 1.
     (4) Stop adding? Not yet: L28/L29 finish by this evening. But the private pick needs its protocol run NOW (L30): JOB-18
         (L19) is still OPEN and no kept final has had an eval-mapping audit. -->

## L28 [CODED (mg_l28_expoB.py + mg_head.py EXPO_EXTRA hook + driver arm l15_l14h; job draft JOB-magpie-L28), rank 1; discoverer R8, 2 Nov; ~1 h code, ~2.5 h box] Enriched exposure block inside the kept l15_l14 head: history items as exposure evidence (feinmaster F1 `ex_cos_B`), the B-minus-old gap and within-event centred forms, next to L14's taste columns; arm `l15_l14h` (zero new item fits; L14 b0 column files reused), with NSEED=6 MNL_SEEDS=3 riding along
- **Mechanism.** The only magpie gain above the floor is L1-basin taste x the production exposure block in one head
  (l15_l14xm +0.00035; without the block -0.00000). The block is the Q11/Q23 set: base impressions before the cutoff + own
  slate, in the SVD-of-impressions basis. feinmaster A1 (agent-exchange 2026-11-02_nihal-to-adarsh_a1-exporesid.md) found
  that each user's **history items** (h_ts < cutoff) are impressions nobody uses as exposure evidence: adding them to the
  SVD matrix and the profile (`ex_cos_B`) and using `0.03 cen(ex_cos_old) + 0.02 cen(ex_cos_B - ex_cos_old)` as a linear
  rider on probit(blend) gave +0.00024 held-out (4/4), +0.00020 net of the W0 artefact. A new user's exposure profile today
  comes from its 10 slate items only; with history it has 10 + |history| samples. L28 puts that information where our head
  learns interactions: columns `exB_cos`, `exB_dot`, `exB_nimp`, `exB_gap = exB_cos - ex_cos`, and within-event centred
  forms `cen(ex_cos)`, `cen(exB_cos)`, `cen(exB_gap)` (A1's `cen` = minus the event mean over the 10 rows, divided by the
  training-frame sd), appended to the expo npz the head already loads. Nothing else changes: same L14 b0 columns, same
  frames, same head, so the arm is a clean replacement test for l15_l14xm. Rider: `HEAD_ENV="NSEED=6 MNL_SEEDS=3"` (the
  MNL is a 1-seed head today; x/m rho 0.962 says head realisations are complementary, and here the extra seeds cost ~25 min
  and no extra job).
- **Why it should add and where it overlaps.** The information is new to the whole pool (no family and no exposure cache
  has history-as-exposure); in the blend it was worth +0.00020 as a two-coefficient linear term, inside a 63-leaf head next
  to L14's taste and `xp_ex_nimp` it can be used per (user, item) and interact with the taste cosine. Overlap: A1 itself will
  be in Adarsh's 3 Nov greedy (rho 0.992 vs blend, it is a blend rider), so gate L28 also with A1 in the base (Nihal's
  `fm_exporesid_va.npy` + `fm_pool_rva.npy` from the a1 payload zip on main, if the box unpacks them).
- **Expected.** Standalone **0.8140-0.8155** (+0.0005 to +0.002 over 0.81336), rho 0.93 unchanged. Vs pool + kept (val
  0.81795, l15_l14xm in the base): **+0.00005 to +0.00018**; with l15_l14xm dropped (its own value +0.00041): +0.00045 to
  +0.00060 as the basin's representative. **P(>= +0.00010 vs pool + kept) 0.35**; P(beats l15_l14xm as the representative by
  >= +0.00005) 0.5; P(>= +0.00010 with A1 also in the base) 0.25. If `exB_*` columns are absent from the gain top 30 the
  information is already absorbed by the block: report and stop.
- **Coder sketch (~1 h; touches the expo BUILDER and 3 driver lines, mg_head.py unchanged).** (1) Read Nihal's
  `fm_f1_histexpo.py` from `origin/loop-feinmaster` (team code, `git show`, read-only) for the exact change to
  `r5b_expo.exposure_feats` (history pairs appended to the impression set for the SVD and to the profile sum/count).
  (2) `mg_l11_family.py` EXPO_ONLY path (the builder JOB-magpie-15 used for `box/work/l15/expo_final.npz`): env `HISTEXPO=1`
  adds, per cutoff c_d, the pairs (h_user, h_item) with h_ts < c_d from train.npz (final mode: + eval.npz history, all
  h_ts < C7 per Nihal's check) as extra impressions, computes the B version of the Q11 columns next to the old ones, appends
  `exB_cos exB_dot exB_nimp exB_gap cen_ex_cos cen_exB_cos cen_exB_gap` to `names`, writes `expo_hist_{val,final}.npz`
  with the same `Ftr` / `Ate` row alignment (assert shapes against the cache Rtr / Rte as mg_head does; sd for `cen` from
  Ftr only). (3) `mg_l15_driver.sh`: `expo_path` honours `EXPO_TAG` (`expo_${EXPO_TAG}$1.npz`, default empty) and arm
  `l15_l14h) echo "LIN=l14"` run with `EXPO_TAG=hist_ EXPO_DIR=<job>/box/work/l15` and `ARMS=l15_l14h FINAL_ARMS=l15_l14h`;
  L14 columns linked from JOB-magpie-22's `data_l15/l14` (its b0 cfg string; `ln -s` as JOB-22 did for L1). (4) Gate `xm`
  then `x`: vs pool + kept; vs pool + kept minus l15_l14xm (scratch kept.json copy, as JOB-22's `_nob0` run); vs pool + kept
  + A1 if the A1 files are present. Read first: gain top 30 (`exB_*` / `cen_*` present?), then the standalone, then the gates.
  Smoke: `SMOKE_LIN=l14` with the hist expo file (LEAKTEST covers the L14 columns; the expo builder's own check is
  `exB_nimp >= ex_nimp` on every row and `exB_* == ex_*` for users with no pre-cutoff history).
- **Box resources.** Expo builder ~20-40 min per mode (as JOB-15's build, +history rows), < 6 GB; head val ~35 min 9.3 GB
  (+10 min for the MNL seeds), final ~65 min 18 GB. **~2.5 h wall with the final.** Needs JOB-22's L14 column files, the K24
  caches, torch in .venv.
- **Leak note.** History items used as exposure have h_ts < c_d for every row of block d (train frames) and h_ts < C4 / C7
  for val / eval rows (HCUT=1 rule; eval history is entirely < C7 per the A1 check, so no post-cutoff own history enters);
  the history SET is label-free; base impressions as the production block (before the row's cutoff + own slate); `cen` uses
  the row's own 10-row slate and training-frame constants; no labels in any feature; eval labels never read.

## L29 [CODED (driver arms l15_l14c0 / l15_l23 via L14CFG + CDR env, {mode} in QLOAD; job draft JOB-magpie-L28), rank 2; discoverer R8, 2 Nov; 0 h code, ~2 h box, parallel to L28] The upgraded head on the ONE other item-basin realisation with a different geometry: L14 c0 (K8 spherical ALS every sweep, rho 0.889 vs blend / 0.847 vs L1), arm `l15_l14c0`; and, if JOB-magpie-21's PRETEST beats b0 raw, the same arm on L23's averaged items (`l15_l23`). Not a0, not more seeds (re-seed floor)
- **Mechanism.** l15_l14xm lifted b0 from 0.80614 to 0.81336 (+0.0072) by adding the exposure block to its columns. c0 is
  the L14 arm whose ITEM geometry differs most from b0 (projection every sweep instead of at the end; raw rho vs L1 0.847 vs
  b0's 0.876; light head 0.80138 at rho 0.889, the lowest rho of any 0.80+ family we have). The same head should lift it by
  about the same +0.007 to ~0.808-0.810 at rho 0.915-0.925: a second realisation of the basin that the head can use, where
  L14 a0 (K16 end, light head 0.80587, rho 0.909, same geometry as b0) would only be the +0.00006 seed-averaging floor and
  is skipped. The L1 + L14 pack lesson (l15_l1l14xm +0.00030 alone, -0.00000 after l15_l14xm was kept) says the second
  realisation must sit as its OWN family in the greedy, not as extra columns in the l14 head: run it as a separate arm.
  Rider for JOB-magpie-21: the QLOAD hook in `mg_l14_sph.py` passes through the L14 adapter's env, so `l15_l23` =
  `LIN=l14` with `K=8 SPH=8 KFIT=8 QLOAD=<job_l23>/data_l23q/mg_l23_Q8_w1_c{c}.npy` (val days 1-4, final 1-7) is the same
  head on L23's Procrustes-averaged items; run it instead of (or after) c0 if the PRETEST says the average beats b0 raw.
- **Expected.** `l15_l14c0xm` standalone **0.808-0.811**, rho 0.915-0.925 vs blend, ~0.95 vs l15_l14xm. Vs pool + kept:
  **+0.00003 to +0.00014**; P(>= +0.00010) 0.25. `l15_l23xm` (if its items beat b0 raw by >= 0.003): 0.814-0.817, rho 0.93,
  vs pool + kept +0.00005 to +0.00020, P(>= +0.00010) 0.30 conditional on the PRETEST. If both c0 and L23 fail, the basin is
  exhausted at the head level and L30's freeze applies to magpie.
- **Coder sketch (0 h; driver env only).** JOB-magpie-22's job block with: `L14CFG="MG_ADAPTERS=mg_l9_adapters K=8 SPH=8
  SPH_MODE=every W0=0 ANC=0.3 WSNC=0.1 INIT=svd WS=0.1 LAM=3 SW=20 A=0.3 BIAS=0 IVAR=1 SKAGG=mean"` (c0's JOB-13 line; the
  adapter's cfg string carries K8/every so the col files cannot be confused with b0's: check the cols log), column dir
  `CDR=data_l15c0`, one new case line `l15_l14c0) echo "LIN=l14"` in `arm_env` with `ARMS=l15_l14c0 FINAL_ARMS=l15_l14c0`,
  so outputs are `box/work/l15/l15_l14c0{x,m,xm}_va.npy` + `l15_l14c0_Rva.npy`, finals `l1/l15_l14c0{x,m,xm}_ev.npy` +
  `_Rev.npy`. Col fits: 4 val + 7 final (K8 every, no end projection). Gate `xm` then `x` vs pool + kept and with l15_l14xm
  dropped (report both; the second says whether c0 should be the basin's representative instead). `l15_l23`: same, with
  `K=8 SPH=8 KFIT=8 QLOAD=...` in L14CFG and `CDR=data_l15l23` once `QAVG_OK` lines exist for days 1-7 in JOB-21's worktree.
- **Box resources.** Col fits 11 x ~15 min at K8 (2.5 GB each, CP=7 -> ~35 min); head val ~30 min 9 GB; final ~55 min 18 GB.
  **~2 h wall**, can share the box with L28 (both < 30 GB).
- **Leak note.** As JOB-magpie-22: the c0 fit at c_d reads e_ts < c_d slates and h_ts < c_d history only (LEAKTEST in the
  smoke asserts it on the L14 adapter); frame events have e_ts >= c_d; HCUT=1; exposure block = the production cache's; eval
  labels never read. L23 items are functions of member fits with the same rule (JOB-21's leak note).

## L30 [OPEN, rank 1 for the FINAL PICK (minutes of CPU, run NOW and again before each upload); discoverer R8, 2 Nov] Secure the private-board pick: run JOB-magpie-18 (L19) now, add an eval-mapping audit of every kept final, a freeze time, and a written upload order; stop adding candidates after the freeze unless >= +0.00015 (4/4) with the audit passing
- **Why now.** Private = 70% of eval; the public board moves by ~0.00012 SE, so a +0.0002 public move is 1.7 SE and cannot
  pick between two files. Our val held-out has carried 0.87-1.0x three times (r6_rg, v103, box_auto_2), so the pick must be
  made on val held-out + a correct eval mapping, not on public deltas. Two risks are open: (a) JOB-magpie-18 (L19, the
  paired public/private SE table and the written rule) is still OPEN; (b) no kept final has had an eval-mapping check: a
  final-mode defect in one family (wrong row index file, a fit that silently used a different cutoff, NaNs) costs far more
  on the private board than any candidate adds, and the val gate cannot see it. mg_l14_b0's ev rows are `arange(529390)`
  while the l15 families use `Rev` files: two conventions in one kept.json.
- **Mechanism (evaluation only, box CPU, < 30 min).** (1) Run JOB-magpie-18 as posted (`mg_l19_pick.py`) on the current
  kept set, with `--cand` = every candidate still gating (L24, L25, L28, L29, l15_l1l14xm) and again on `box_r7joint.csv`
  vs `box_auto_2.csv` when J8 lands. (2) **Eval-mapping audit** (new 80-line `tools/loop/mg_l30_evaudit.py`, or a section of
  mg_l18_kept_honest.py): for every kept family f, load its ev file through its ev-rows file into eval.npz order and
  compute: within-event Spearman of ev_f vs the pool's fixed eval blend, to be compared with f's VAL rho vs blend
  (l15_l14xm 0.931, l15_l1xm 0.873, mg_l14_b0 0.909, mg_l1b 0.854, k20r5lw6g 0.960): **|eval rho - val rho| > 0.02 = STOP,
  drop f**; the same vs rglgb's ev; fraction of non-finite / tied scores (must match val within 2x); per-event score sd ratio
  eval/val in [0.7, 1.4]; rank corr of the kept CSV vs submission_r6_rg.csv (box_auto_2 was 0.9990; a file whose corr drops
  below 0.995 is a defect, not a gain). Print one table; PASS/STOP per family. (3) **Freeze rule:** last keep into kept.json
  at **3 Nov 18:00 box time** (before Adarsh's 3 Nov greedy, leaving a 4 Nov upload slot); after that only a candidate with
  house >= +0.00015 (4/4), audit PASS and its own final already on disk may enter. (4) **Upload order (coordinator decides;
  this is the rule):** 1st `box_r7joint.csv` (J8: + rgxe + rggen, disjoint from ours) if its val held-out >= box_auto_2 +
  0.00015 (4/4) and the audit passes for rgxe/rggen too; else `box_auto_2` + A1 (`fm_exporesid_ev.npy`, house-gated net of the
  W0 artefact, >= +0.00010); `box_auto_2.csv` stays the fallback. Pick the FINAL file by val held-out, and treat a public
  move smaller than 2x L19's paired public SE as noise. (5) mg_l14_b0 (drop-one +0.00003) leaves kept.json only through
  L18's drop-one table (JOB-magpie-17, running): removing a family that adds nothing also removes its final-mode risk.
- **Expected.** +0.0000 on val by construction; it protects the +0.0004..+0.0008 we have against a one-family defect
  (P(a defect exists among 5 finals built by 4 different scripts) ~0.1-0.15, cost if hit -0.001 to -0.01 on private) and
  makes the last upload a rule rather than a guess. P(it changes the final file) ~0.2.
- **Box resources.** Val/eval files only, < 4 GB, < 30 min total (L19 ~10 min, audit ~5 min per run).
- **Leak note.** Reads val labels only inside L19's bootstrap and the house folds; eval files are compared with each other
  and with the r6_rg CSV (no eval labels exist); writes only under box/work/l19 and box/work/l30, never kept.json.

## L31 [CODED: tools/loop/mg_l31_blendbake.py (covers L33 too), box job draft JOB-magpie-L31 in JOBS_DRAFT.md; rank 1; discoverer R9, 2 Nov] Honest blend-method bake-off for the final file: bagged + shrunk Caruana (steps 48/96/192, rank vs probit, all-kept vs stability-selected columns), every arm scored on the SAME nested outer test halves, then one command writes `box_r7joint_bag.csv` with the winning recipe
- **Why now.** The refit alone carried +0.0002..+0.0005 on the board (box_r7joint_refit 0.831780). Where it came from is
  visible in the weights: fixed weights gave rglgb 16/80 and rgxe 4/80; the refit gave rgxe 8/48 and rglgb 0 (rgxe is
  rglgb + our exposure columns, so a strict superset). The gate's fixed weights can only ADD a family, never shrink an
  incumbent, so every superset family we keep leaves this gap on the table. The remaining question is how to fit the
  weights with the least variance: one Caruana-48 on full val quantises 17 columns to 1/48 and picks noise columns (L18:
  four kept families have drop-one +0.00000 but still receive steps). Caruana's own remedy was bagged selection; L18's
  rider already measured bag-of-inner minus FIXED +0.00010 SE 0.00002 (17/20) on the autokeep set, but never bag minus
  FIT-ON-TRAIN on the r7joint set, which is the number that decides. Adarsh's R8 claim covers probit-z and 96 steps in
  HIS team greedy: this item measures them on the box's set (Luka's file) and hands him the numbers; it does not make a
  team file.
- **Mechanism (weights only, no model fitting).** Base = pool + kept.json (17 columns, incl. rgxe/rggen). 20 reps x 2
  outer event halves (`mg_gate_nested` masks), `--inner-reps 4` (8 inner halves per outer train half). Record the Caruana
  PATH once per fold key at 192 steps (the chosen column per step; steps are nested, so the 48- and 96-step weights are
  prefixes: no extra fits). Arms, all scored on the outer test half vs the reference arm R = fit-on-train, 48 steps, rank
  columns, all 17: (a) steps 96 / 192; (b) bag = mean step counts over the 8 inner halves of THIS outer train half (never
  other reps: their train halves overlap this test half); (c) shrink w = (1-lam) w_fit + lam w_fixed, lam in {0.25, 0.5,
  0.75}, w_fixed = the pool/kept weights scaled to the same total; (d) probit: columns ndtri(rank/(n+1)) before Caruana
  (AUC of the blend is unchanged by a monotone map of the blend, not of the columns, so this is a real arm); (e) column
  set: all 17 / L18-honest + rgxe (pool + l15_l14xm + rggen + rgxe) / stability-selected = columns with >= 2 steps in
  >= 6 of the 8 inner fits of that outer fold (selected inside the fold, so honest), bagged weights over the survivors.
  Output: one table (arm, mean delta vs R, SE over reps, n > 0 / 40) + the same table vs FIXED so it ties to the
  refit_write number (+0.00021). Pick rule: the arm with the best mean whose SE-adjusted lower bound beats R; ties go to
  the lower-variance arm (bag > fit). Then `box/refit_write.py` gets `--steps S --bag H --shrink lam --probit --cols
  SET`: the winning recipe fit on FULL val (bag = mean step counts over H = 16 random event halves of val, scored
  nowhere: it is the write step) -> `box_r7joint_bag.csv`; print rank corr vs box_r7joint_refit.csv and run
  `mg_l19_pick.py --file bag=... --file refit=... --pair bag,refit` for the paired public/private SE. Same single command
  reruns when rgxe seeds 1+2 (j8_seeds) replace the rgxe column: the refit must be redone then anyway.
- **Expected held-out vs the current refit (fit-on-train, 48, rank, all).** bag +0.00003..+0.00008 (17 columns at rho
  >= 0.95 is exactly where Caruana reports bagging helps; P(>= +0.00005) 0.5); 96/192 steps +0.00000..+0.00003; shrink
  +0.00000..+0.00003 (lam 0.25 likely best; lam 0.75 negative); probit -0.00003..+0.00003 (report to Adarsh either way);
  stability set +-0.00003 (its value is private variance, which val cannot show). Combined best arm vs R: **+0.00005
  expected, P(>= +0.00010) 0.25, P(>= +0.00005) 0.5**; P(the bagged file scores higher than the single refit on the
  PRIVATE board) ~0.65 by the variance argument even when the outer halves cannot separate them. Board carry 1.0x
  (L19). If every arm is within +-0.00003 of R: write nothing new, report "single refit is enough", and the result still
  settles the method for every later candidate CSV.
- **Coder sketch (~1 h).** New `tools/loop/mg_l31_blendbake.py` (~180 lines) importing the loaders / masks / `caruana`
  from `mg_l18_kept_honest.py` and `mg_gate_nested.py`: 1. `caruana_path(X, y, 192)` returns the chosen-column list;
  weights for S steps = bincount(path[:S]). 2. fold keys as mg_gate_nested (outer (r, h), inner (r, h, i)); one process
  pool over keys x {rank, probit} (`--jobs`); cache paths to `box/work/l31/paths.npz`. 3. the arm table from cached paths
  (pure numpy, seconds), `box/l31_blendbake.md` + `.tsv`. 4. `box/refit_write.py`: add `--steps`, `--bag H`, `--shrink
  lam`, `--probit`, `--cols all|honest|stable|name,name` (~40 lines; default behaviour unchanged = the current refit).
  Smoke: `--smoke` = 2 reps, 48 steps, prints the table. No change to gate.py, kept.json or autokeep.
- **Box resources.** Val files only. Fits: 20 x 2 outer + 20 x 2 x 8 inner = 360 paths x 2 transforms at 192 steps
  (~4x a 48-step fit, 1-2 min each) = ~12-24 CPU-h -> 30-40 min on 24-48 processes, < 2 GB per worker; the write step
  16 full-val fits, ~5 min. If time is short: `--inner-reps 2`, no probit arm (halves it).
- **Leak note.** Val labels only, in event halves as the house gate; every weight is fit on an outer train half (or its
  inner halves) and scored on the test half; the full-val fit is used only to write the CSV from already-kept finals
  (eval columns blended, no eval labels exist). Nothing here touches kept.json; the CSV is a candidate for Luka's pick.

## L32 [CODED, rank 2; discoverer R9, 2 Nov; ~0.5 h code, ~30-45 min box; FILE FOR LUKA'S DECISION ONLY] Licence-safe fallback built the same way: pool minus Russ-YANG-derived columns (rglgb; tsfx24g if it embeds rg columns) + kept minus {rgxe, rggen}, refit with L31's winning recipe, PLUS a nested greedy over every magpie val file vs that base (the L1 basin replaces rglgb's decorrelation), with the licence cost measured against box_r7joint_refit
- **Why now.** Phase One ends in ~1.5 days and the licence question for rglgb / rgxe / rggen is open; the 5-6 Nov
  reproducibility check needs declared, licensed third-party code. If the answer goes against us on 4 Nov there is no
  time to build; the file must exist now. The cost is smaller than it looks: L19 measured `norg_fixed` (pool + 6 kept,
  rglgb out, fixed weights) at **0.81782 vs 0.81797 = -0.00015**, because the magpie L1-basin families (l15_l14xm,
  l15_l1xm, mg_l14_b0, mg_l1b) substitute for rglgb's decorrelation (L13: the ITEM basin is what decorrelates). Two
  things that fixed weights cannot do should shrink it further: (i) a refit gives the basin families the weight rglgb
  held (16/80), and (ii) magpie families that were ABSORBED with rglgb present (l11_bb 0.8156 standalone, l15_l1l14xm,
  l9_packxm 0.81370, l15_l1m, mg_l13u 0.8058) may re-enter against a base that no longer has rglgb. The deliverable is
  the number Luka compares with 15th place (0.831467) and one ready CSV.
- **Mechanism.** Two drop lists: strict = rglgb, tsfx24g (README: tsfx24g carries rglgb columns; w = 1/48, so it costs
  ~0), rgxe, rggen; lenient = rglgb, rgxe, rggen (coordinator confirms the list with Adarsh; k20r5lw6g and the l15 heads
  use OUR exposure block, not Russ-YANG code). For each: (1) fixed-weight val (renormalised) and the L31 recipe refit,
  held-out vs the full r7joint refit on the same outer halves = the honest licence cost; (2) `mg_gate_nested.py
  --nested-mode greedy --greedy-max 6 --reps 20` with base = norg set, candidates = every gate_log val file (PASS and
  FAIL, magpie siblings + box families; L10/L18 machinery, dedup by real path): the nested outer delta = honest value of
  re-admitting families vs the norg base; adopt the families the nested greedy picks in >= 15/20 outer reps; (3) refit
  (L31 recipe) over norg base + re-admitted families -> `box_norg_refit_LUKA_DECISION_ONLY.csv` (strict list; lenient
  as a second file only if the two differ by > +0.00005); (4) `mg_l19_pick.py --file norg=... --file refit=... --pair
  norg,refit --B 400`: paired public/private SE of the licence cost, so Luka knows whether the board can even see it.
  `mg_l19_pick.py --norg` already does (1) with a full-val Caruana and writes the CSV; check that `--norg-drop` also
  removes KEPT names (its help says pool column names; if not, 2 lines in the keep_idx filter), then (2)-(4) are new.
- **Expected.** norg fixed 0.81782 (measured, lenient-ish); norg refit **0.8179..0.8181** (+0.0001..+0.0003 from
  re-weighting toward the basin families); re-admission +0.00005..+0.00020 (P(nested greedy picks >= 1 family) 0.6;
  l11_bb and l15_l1l14xm are the likely ones); total **0.8180..0.8183 vs the r7joint refit's honest ~0.8182: licence
  cost -0.0003..0.0000**, board ~0.8314..0.8317, i.e. still at or near 15th. P(cost <= -0.0005, the file would lose
  the place) 0.15. P(this file becomes the final upload) = P(licence goes against us) ~0.3-0.4, which is why it ranks 2.
- **Coder sketch (~30 min).** `tools/loop/mg_l32_norg.sh` (box repo root): writes `box/work/l32/kept_norg.json` (kept.json
  minus the drop names; never touches kept.json) and a pool json with the dropped pool columns removed (`weights` keys
  only; mg_gate_nested takes `--pool-json`); runs mg_gate_nested nested-greedy vs that base over `--cands` built from
  gate_log.tsv as mg_l18_kept_honest does; a 30-line Python tail picks the stable families, calls refit_write with
  `--pool-json/--kept` overrides (add the two flags, ~10 lines) and L31's recipe flags, then mg_l19_pick for the pair.
  Smoke: `--smoke` sizes as mg_gate_nested. Label every output `LUKA_DECISION_ONLY`; nothing goes to box-candidates.
- **Box resources.** Val files only; nested greedy with ~30 candidates x 20 reps x (4 inner + 1 outer) ~ 20-30 CPU-h ->
  30-45 min on 48 processes (`--greedy-max 6`, `--nested-reps 10` halves it); refits minutes; L19 pair ~5 min. < 2 GB
  per worker.
- **Leak note.** Val labels only, event halves; re-admission is selected inside outer train halves and scored on test
  halves (the optimism is what the nested number subtracts); the CSV blends already-built eval columns of our own
  families (no eval labels, no Russ-YANG code or columns in the strict file). Decision file for Luka; never uploaded or
  kept by an agent.

## L33 [CODED: riders inside tools/loop/mg_l31_blendbake.py (same fold cache), job JOB-magpie-L31; rank 3; discoverer R9, 2 Nov] Private-board risk audit of the refit: optimism (in-sample 0.81830 vs nested held-out), decomposition into the rglgb->rgxe swap vs the rest, early/late temporal cross-fit of the weights, and the L19 paired SE of refit vs fixed; a written fall-back rule (single refit -> bagged/shrunk weights) if any check fails
- **Why now.** The refit's gain is the largest single step we have shipped on weights alone; the board confirmed it
  once (carry ~1.25x, inside one board SE). What is NOT known: how much of in-sample 0.81830 is selection optimism
  (fixed 0.81798 + held-out +0.00021 = ~0.81819 honest, so ~+0.00011 of the in-sample figure is air; this should be
  stated as a number next to the file), whether the gain is one structural swap (robust) or many small reweights
  (fragile), and whether weights fit on VAL_DAY=4 events are stable across the day (the eval cutoff is a different day;
  within-day drift is the only proxy we can measure).
- **Mechanism (weights only).** (1) Optimism: in-sample AUC of the fit-on-train weights on their own train half minus
  their AUC on the test half, over L31's 40 outer folds, next to the fixed blend's train-test gap (its weights were not
  fit here, so its gap is the pure half-to-half shift): optimism = refit gap minus fixed gap. (2) Swap arm: fixed weights
  with rglgb's 16 moved to rgxe (one parameter, no fitting) scored on the same test halves: if it carries >= 2/3 of the
  +0.00021, the refit's gain is structural and the private risk is the rgxe family's own eval mapping (L30's audit), not
  the weights. (3) Temporal: split val events by e_ts median (early / late half of day 4; `train.npz` e_ts through
  va_rowidx -> r_ev), fit Caruana-48 on early, score late (and the reverse), vs fixed on the same rows; report the
  cross-scored delta and the L1 distance between early and late weight vectors next to the same distance between two
  random halves: drift > 2x the random distance = weights are not stationary within a day -> prefer the bagged/shrunk
  recipe (L31). (4) `mg_l19_pick.py --file refit=... --file fixed=... --pair refit,fixed --B 400`: paired SE_public /
  SE_private of refit minus fixed and P(private < 0 | true d = +0.00021); the same for bag vs refit once L31 has a file.
  (5) Rule written into `box/l33_refit_risk.md`: ship the single refit if optimism <= 0.5 x held-out gain AND the
  early/late cross-fit is >= +0.00005 (both directions) AND P(private < 0) <= 0.05; otherwise ship L31's bagged/shrunk
  file; either way the in-sample 0.8183 is never quoted as the expected value, the held-out one is.
- **Expected.** Optimism +0.00008..+0.00015 (17 columns, 48 steps; consistent with 0.81830 - 0.81819); swap arm carries
  +0.00010..+0.00018 of the +0.00021 (P(>= 2/3) 0.6); early/late cross-fit +0.00008..+0.00018 both directions, weight
  drift ~1.0-1.5x random (P(fails) 0.15); paired SE_public ~0.00008, SE_private ~0.00005 -> P(private refit < fixed)
  < 0.01 at d = +0.00021. P(the audit changes which file is uploaded) ~0.15; the value is the number next to the file and
  a rule instead of a guess, with +0.0000 expected on val by construction.
- **Coder sketch (~30 min).** `tools/loop/mg_l33_refit_risk.py` (~120 lines) reusing L31's cached paths (`box/work/l31/
  paths.npz`) for (1); (2) is 10 lines on the fixed blend; (3) loads `data/train.npz` e_ts for the pool's va_rowidx and
  runs 2 Caruana-48 fits (+ 4 random-half controls); (4) is a `mg_l19_pick.py` call. Standalone fallback if L31 has not
  run: 10 reps of fit-on-train / test (10 min). Output `box/l33_refit_risk.md`.
- **Box resources.** Val files only, < 2 GB, ~10 min (2 + 4 Caruana fits, one L19 bootstrap); seconds if L31's cache
  exists.
- **Leak note.** Val labels only; the temporal split uses e_ts of val events (no eval labels); nothing is written to
  kept.json or any CSV; it reads the two existing candidate files' val blends only.

<!-- magpie-discoverer BIG-STEP round (2 Nov 2026 ~13:00). Full text, already-tried list and pre-test specs:
     docs/LOOP_magpie/BIGSTEP.md. No compute run here. Verdict: no single +0.003 change is visible in the data (all six of
     Luka's areas measured null; real = twin segment by segment; twin leaves 0.09 global of pure estimation variance). The
     two unmeasured places are B1 and B2; B3/B4 are small and only for idle box time. -->

## B1 [CODED, rank 1; BIGSTEP.md §2 B1; needs Luka's OK on the training-row leak line before any FINAL] Train/serve quality alignment: OOF full-window item vectors (5 event folds, fitted on all clicks before the split end) for the TRAINING frames; eval/val frame unchanged
- Mechanism: frames at c = day 1..6 use vectors fitted on 62k..370k clicks, eval uses 432k + histories; the GBDT learns
  taste trust at a lower SNR than it meets at eval. Expected +0.0003..+0.0015 val (P(>= +0.001) 0.2).
- Pre-test (< 30 min box after ~1.5 h code): VAL_DAY=4, `K_SVD=14 FT=1 SPH=1 KAPPA=1 POST=1 POST_ITEM=1 POST_FIT=1 PSKIP=1
  UCU=1 RATES=1 NOCAL=1 OE=1 EV=1 BAG=0`, control (as-of-c `ft_c{day1,2,3}` files) vs arm (`FT_OOF=mg_oof`: 5 files
  `mg_oof{f}_c1737676800_k14_...npz` from `build_ft.py 4` with fold f = r_ev % 5 removed from the click log and the slate
  examples; `pipeline.build` splits evs by fold and recomputes sphere/Rocchio/posterior per fold). Paired event
  bootstrap, 200 draws. PASS >= +0.0005 (SE ~0.0002); BOMB >= +0.0015; DEAD <= +0.0002.
- Build if PASS: 5 OOF fits at C7 (train labels + train/eval histories), frames days 1-6 per fold, eval frame all-data
  C7 vectors, sphfit per fold, box/family.py exposure recipe as new family `oofx24g`, gate vs pool + kept with a
  same-recipe control. Then a user-fold OOF arm to bound the repeat-asymmetry (if user-fold << event-fold: DEAD).
- Leak: training rows use labels after their own cutoff but before the split end (never the row's own event, never
  val/eval labels); competition-legal, crosses the team's self-imposed rule for training rows only; val stays honest.
- Coded (loop-magpie, mg_b1_*): `mg_b1_oof_ft.py` (OOF fits, hookcheck, sanity val frame), FT_OOF / FT_VALSWAP hook in
  `pipeline.py` (default off; final mode refuses FT_OOF without B1_LUKA_OK=1), `mg_b1_eval.py`, `mg_b1_driver.sh`
  dry/smoke/run. Job block JOB-magpie-B1 in JOBS_DRAFT.md (not posted).

## B2 [CODED (tools/loop/mg_b2_between.py; JOBS_DRAFT JOB-magpie-B2), rank 2, 10 min, val files only; BIGSTEP.md §2 B2] Between-event audit of the shipped refit blend (box_r7joint_refit) with a stop rule
- Rebuild s = refit blend on the 479,090 pool rows (box/refit_write.py weights). (a) global and within AUC; (b) 2-fold
  cross-fitted isotonic p, S_e = sum p per event, has-click event AUC of S_e (pool 0.6737); (c) lambda scan of
  log q + lambda log S_e, lambda in {0.6..1.5} chosen on one event half, scored on the other; (d) cohort calibration
  (mean S_e vs realised has-click rate) for u_imp = 0 / h_len = 0 / h 1-4 / delay >= 48 h / u_imp >= 300 / 0,1,2+
  in-history candidates / fold-in-scored rows; (e) pair-type decomposition.
- PASS (something to build): cross-fit lambda* gain >= +0.0003, or a cohort >= 2% of events with |mean S_e - rate| >=
  0.03, or S_e has-click AUC < 0.670. Expected: lambda* = 1.0 +- 0.1, |delta| < 0.015, AUC 0.675-0.680 -> write the
  number next to the file, stop between-event work (feinmaster's area is spent; the only outside c_u evidence, warm-up
  click density, was +0.00002 in R5 r14).
- Leak: val labels only, cross-fit by event; nothing written to kept.json or a CSV.

## B3 [CODED (mg_b3_oo_ft.py, mg_b3_driver.sh; JOBS_DRAFT JOB-magpie-B3, box1), rank 3, small, ~1 h box, idle time only; BIGSTEP.md §2 B3] No-click slates as negatives in the production fine-tune (box A1 `oo`: +0.0010 within, rho 0.972) as a BACKBONE SWAP inside one K24 exposure family, never gated this way
- `box/drivers/fam.sh` K24 with the `oo` fine-tune in place of `get_ft` (same SVD init/epochs, learned c0 as in
  box/embtest.py) -> box/family.py -> box/gate.py vs pool + kept, next to the same-recipe control (plain K24 rebuild
  gates at +0.00006 = noise floor). PASS: >= +0.00015 (4/4) net of the control. Expected +0.0000..+0.0004. Leak: clean.
- Coded (loop-magpie): `mg_b3_oo_ft.py` = embtest.py's `oo` fit_variant ported onto build_ft.py's exact SVD init and
  get_ft_log's inputs, returns V, b (+ c0), writes the production ft name `ft_c{c}_k24_r0.4_c0.35_e16_lw0.3.npz` +
  `.b3oo` marker per cutoff day 1-7 into `box/work/b3oo24`; fam2.sh then skips build_ft and runs the leak-fixed sphfit
  + val/final caches on them unchanged. Control `box/work/b3ctl24` = fam2.sh as is. Leak asserts: click log ts < c,
  slate e_ts / r_ts < c, impressions r_ts < c. `B3_CHECK=1` port check (oo off == production finetune_log, PORT_OK) in
  smoke. `mg_b3_driver.sh dry/smoke/run`: family.py val + gate.py (from $BOX) for both, paired net per house half
  (`mg_b3_oo_ft.py net`), finals only on PASS. Untested (laptop: py_compile + bash -n only).

## B4 [OPEN, rank 4, small, 10 min; confirm with Adarsh first (his Q7 is OPEN, not in the LOOP_CLAIMS owned list); BIGSTEP.md §2 B4] Heteroscedastic users in the item fit: each user's softmax examples weighted by clip(beta_u / mean, 0.5, 2)
- `splithalf.py` at the day-4 cutoff, K14, with vs without the weights (beta_u from events < c). PASS: c_AB +0.010,
  then within AUC on the 30,157 clicked day-4 first events >= +0.002 before any family. Expected +0.002..+0.005 c_AB
  (fail), P(pass) 0.2. Leak: clean.

## B5 [CODED: mg_b5_readmit.py, box job draft JOB-magpie-B5 in JOBS_DRAFT.md; rank 1; BIGSTEP.md Round 2; val files only, box1 (has every gate_log val file), ~40-60 min at --jobs 48] Selection power: ONE joint nested re-admission of every gate_log candidate (~65, PASS and FAIL) against the full r7joint base (pool + 8 kept)
- Mechanism (area b). box/gate_log.tsv holds ~12 FAIL lines at +0.00001..+0.00005 with 3-4/4 folds (k20lw6g, k20r5lw10g,
  k24g, B_fttaste/post/rates/hist/noinit, k14r5g, rgch, atu40_lgb, mg_l14_a0, fm_exporesid). The house gate's SE per
  candidate is ~0.00003-0.00005 (4 folds of ~24k events) = the size of what is left, so single gates cannot separate
  real +0.00005 families from re-seeds (ctl +0.00006). Never measured jointly vs the FULL base: L10 = 27 magpie siblings,
  L18 = PASS lines only, L32 (JOB-magpie-26, running) = the no-rg base.
- Pre-test = the item: `tools/loop/mg_gate_nested.py --cands <every gate_log val file, dedup by path, minus kept, raw,
  smoke, d64> --nested-mode greedy --greedy-max 8 --reps 20 --nested-reps 10 --inner-reps 2 --null --jobs 48` with
  base = adx/pool_rg + box/kept.json (8 kept, val 0.81802); loop-magpie >= bd69d86 (resolve_rows maps head suffixes
  x/m/xm to <N>_Rva.npy; the L32 smoke found 15 candidates skipped before that fix). Report: nested greedy OUTER delta
  +- SE (10 reps), re-admitted list (picked >= 7/10 outer folds), joint-all delta, null max.
- PASS: outer >= +0.00010 and null max <= +0.00003 -> build finals for the re-admitted FAIL families (family.py ran
  finals only on PASS; their lineage final caches exist in box/work/<lineage>, ~1 h each at 8 threads, parallel) and
  write a refit + L31 bag48 candidate (`box/refit_write.py`, `mg_l31_blendbake.py --fams`). BAND +0.00004..+0.00010:
  selection noise is binding -> B6. <= +0.00003: DEAD, and B6 is dead with it (selection is not the lever).
- Expected +0.00003..+0.00010; P(>= +0.00010) 0.25. Leak: val labels only, selection inside outer train halves; eval
  files are our own day-7 finals; nothing written to kept.json.

## B6 [OPEN, rank 3; BIGSTEP.md Round 2; CONDITIONAL on B5 landing in the +0.00004..+0.00010 band; build box2 + box4, ~6-8 h wall each] Pooled two-day validation (VAL_DAY=4 + VAL_DAY=5) for the gate and the final Caruana weights
- Mechanism (areas b + e). Doubles the selection sample (47,909 -> ~90k first events; day 5 = first events in [C5, C7),
  delays 0-48 h, still eval-like; day 6's 1-day window is less eval-like: val AUC 0.834 vs 0.813, use it only as a paired
  third rep if time). Gate SE falls 1.4x, the refit optimism (+0.00014 at 47.9k events, L33) halves, and the weights see
  a second information state (frames days 1-4, item clicks ~+30% vs day 4), which is a check that item-side-heavy heads
  (l15_l14xm) are not under-weighted at eval volume. W3 showed the exposure family's edge is flat day 4 -> 6; the basin
  heads were never measured at another day.
- Pre-test on box1 (10 min, val files): rerun B5's --null on a 50% and 25% event subsample of the same candidates
  (`--cands` unchanged, rows masked by event) and plot null max / SE vs events; PASS if SE scales ~1/sqrt(n) (then 2x
  events buys 1.4x) AND B5 is in the band. If B5 is DEAD, do not build.
- Build: every pool + kept family at VAL_DAY=5. box2: GBDT lineages via `box/drivers/fam2.sh` with a VD knob (line 35
  `VAL_DAY=4` -> `VAL_DAY=$VD`, caches `v5_*`) for K24 / K20 / K16 / w14 / k20r5lw6 + `box/family.py` on each, nets via
  `r5b_slatenet_expo.py` on the day-5 tsn cache. box4: rglgb / rgxe / rggen with `r7_expo_frames.py` and the rg4 frame
  builder at score = C5 (one constant: `score = 1737676800 if mode == "val"`), magpie heads with `mg_l14_sph.py` /
  `mg_head.py` C4 -> env VAL_CUT (both hard-code C4). Then the pooled gate: concatenate day-4 and day-5 rows (fold by
  USER so a user's two events never straddle halves), Caruana-48 on pooled halves, L31 bag48 (16 halves) -> weights
  applied to the existing day-7 eval files (unchanged). Candidate `box_pooled45_bag.csv`, L19 paired SE vs the shipped
  file before any upload.
- Expected +0.00005..+0.00020 on the private board (mostly less optimism, not new signal); P 0.4 given the band. Leak:
  VAL_DAY=5 is a proper cutoff (labels and impressions < C5 + own slate; val labels only in the weights).

## B7 [OPEN, rank 4; BIGSTEP.md Round 2; box2/box4 ONLY when idle; free pre-test on box1] Whole-stack independent re-seed bag of the heaviest-weight families (area d)
- Mechanism. Average k independent full-pipeline realisations per family (every stochastic stage re-seeded: SVD
  randomisation, FT SGD, sphfit, LightGBM bagging, MNL seeds) at val and final, probit-mean per family, re-gate as a
  REPLACEMENT. Measured so far: same-recipe rebuild of tsfx24g gates +0.00006 (the floor); rg 3-seed bag +0.00001
  ("seed noise is already averaged out by the blend", R7 R1); rgxe 1 -> 7 seeds +0.00003 in the refit; Q34 Procrustes
  seed average +0.00002 net; J10 (3 L14 fits + NSEED 12 head) +0.00000 as replacement. ~18 families already average it.
- Pre-test (10 min, val files on box1): L31 machinery (40 outer halves) on three bases: current; tsfx24g column :=
  probit-mean(tsfx24g, wasabi_tsfx24g_ctl) (`../jobs/wasabi-1/box_out/wasabi_job1/va_wasabi_tsfx24g_ctl.npy`, an
  independent full-stack realisation); rgxe1 vs rgxe7 (known +0.00003). Per-family gain x that family's Caruana weight
  share, summed over the re-seedable families = the projected total. PASS: >= +0.00015 -> rebuild the top-3 weight
  families x3 realisations on box2/box4 (l15_l14xm: L14 col seed + head seeds; k20r5lw6g; lsfx24g/tsfx24g), ~2-3 h each.
- Expected +0.00003..+0.00010; P(>= +0.00015) 0.15. Leak: clean (same recipes). Lowest priority of the three; never
  ahead of B3 or J12-J14.

## B20 [DEAD: covered by G6] Multi-level taste-code click share (scout idea 1, extends box3's G5/G6 group click share)
- **DEAD (B20 coder, 11-02).** box3 G6 (box/box3_g5.py g6_cols) already is multi-level: taste k-means K32/128/512 on L1 item vectors + exposure K10/20/40/80, user click share/lift/rank/dmax per level with a global-share prior; box3 batches 10-11 found the remaining B20 pieces (code-level item CTR, per-user CTR per taste/exposure code) add 0..+0.00002 over G6 (MESSAGES 16:51, 16:55).
- **Mechanism.** G5/G6 (box3, G5 +0.0002 4/4) add click-share columns for ONE grouping (~20 exposure groups). Build a
  coarse-to-fine hierarchy over the item vectors at each cutoff (hierarchical k-means on the L14 / production sphere
  items: e.g. 8 / 32 / 128 / 512 codes, or residual quantisation), and for every level the user-level and global
  click share / click-vs-shown rates of the candidate's code, computed only from labels and impressions before the
  cutoff (smoothed, empirical-Bayes), plus the candidate's share relative to its slate. GBDT gets the multi-scale
  backoff it cannot learn from raw 8-dim cosines at ~5 clicks/item.
- **Pre-test (< 30 min, box with K24 caches):** add the code-level columns (2 levels first) to the production exposure
  family next to G6 and gate vs pool + kept; PASS >= +0.00010 (4/4) net of the G6-only control.
- **Leak note:** codes fitted on item vectors at cutoff c (themselves fitted before c); rates from rows with e_ts < c.
- **Overlap:** check box3's G5/G6 definition (research_notes box3_*, box/box3_g5_extra.py) first; if G6 already is
  multi-level, this item is DEAD.

## B9 [CODED (mg_b9_jointexpo.py + mg_b9_driver.sh, job block JOB-magpie-B9 in JOBS_DRAFT.md, box2), rank 1; BIGSTEP.md Round 3; ~1.5 h code (own fitter, extend mg_l2's 11-way MNL), ~25 min box; Nihal out of credits, magpie goes ahead (Luka 18:44); our own fitter of the same DGP with two more terms, never his code] Full structural joint MAP: users AND items free on S^7 PLUS the exposure-typicality term and the repeat bonus inside one exact 11-way MNL likelihood with outside option
- Mechanism. The only above-noise gain of the afternoon was A2 = feinmaster FB2.3, the joint MAP of U and V on S^7 under
  the exact MNL with a constant outside option and warm-up clicks (beta 14, 2 outer rounds; within 0.7891, Spearman vs
  blend 0.878, one column net +0.00028 over the refit set, board +0.00023). Its likelihood has NO exposure term, yet the
  exposure channel is the stack's largest (l15 head +0.0067; hinge in utility, Q11/T20), and no repeat bonus (CTR 0.29
  on re-shown clicked items). U and V therefore absorb typicality and replay as noise. Q16/T20/T21 fitted the exposure
  term with taste FIXED; A2 fitted taste with exposure ABSENT; box3 batch 3 partialled exposure out of L1's squared loss
  as a fixed LS offset (+0.00057 within standalone, the predicted sign: raw cos falls, the combination rises). Nobody
  has fitted taste and exposure jointly in the exact likelihood on the sphere. FB3.2 (eps mixture) and FB3.3 (free
  radius) extended A2 and died; this is the third, mechanistically motivated extension.
- Model. z_ui = beta u.v + w1 ex_cos_ui + w2 relu(ex_cos_ui - t) + gamma rep_ui - c; 11-way MNL with the outside option;
  warm-up clicks as beta u.v terms exactly as A2; ex_cos = production r5b_expo at the cutoff (impressions < c + own slate,
  factor 0 dropped), rep_ui = in-history flag/count as of the event (both fixed inputs per cell); alternating blocks:
  U, V projected gradient on the unit ball (Nesterov, 1/L steps, as mg_l2 / A2), then (beta, w1, w2, t, gamma, c) by a
  few Newton steps on the full likelihood; init V from the C4 sphfit (`data/sphfit_c1737676800_k24_lw.npy`, as A2),
  2 outer rounds; t initialised at Q11's hinge location.
- Pre-test (box2 or box3, ~25 min; A2's fit took 3-5 min at 1.3 GB). Arm J = A2 reproduced with OUR fitter (w1 = w2 =
  gamma = 0): must reach within 0.7891 +- 0.001 and Spearman >= 0.99 vs `fm_joint_b14_va.npy` (agent-exchange
  2026-11-02_nihal-to-adarsh_a2-jointmap.zip, pool `va_rowidx` order) BEFORE anything else is read. Arm S = the full
  model. Report for S: within, AUC, Spearman vs the refit blend and vs J, fitted beta / w1 / w2 / t / gamma / c, and the
  change of U.V vs J (mean cos of V_S vs V_J). Then the house gate on box2 (JOB-feinmaster-2 machinery:
  `pool_box_r7joint_refit.zip` + A1 terms + 0.105 cen(J) = the a2 set): (a) cross-fit residual of cen(S) over the a2 set
  (g on the train half), (b) S REPLACING J in the one-column form (g refit, cross-fit), (c) control = the a2 set itself
  (+0.00004 artefact). **PASS: (a) >= +0.00010 (4/4) net of the artefact, OR (b) >= +0.00005 (3/4) on the same folds** ->
  final fit at C7 (all train events + warm-up from train and eval histories strictly before each eval event, ex_cos at C7
  with eval slates as impressions, as production) -> column `mg_b9_struct_{va,ev}.npy` -> refit + L31 bag candidate on
  top of the box2 combined file. **DEAD: (a) < +0.00005 and (b) <= 0.**
- Expected +0.0000..+0.00015; P(PASS) 0.25. If w2 fits at ~0 and gamma at ~0 the arm is a no-op (report and stop).
- Leak. Val fit: events, impressions and labels with ts < C4 plus history clicks h_ts < T0; every pool row is at/after C4;
  pool slates and labels never enter the fit. ex_cos uses impressions < c + the row's own slate (label-free, as
  production). Eval fit: train < C7 + eval histories strictly before each event; eval slates only as impressions in
  ex_cos; eval labels never. Inside the team rule as written. Val labels only in the gate.
- Coded (loop-magpie, untested, py_compile / bash -n only): `mg_b9_jointexpo.py` MODE=fit ARM=J|S|S14 (S14 = rider with
  beta fixed at 14), MODE=gate (box2_fm2.py (c) harness: (a) residual over A = S + R + 0.105 J net of +0.00004, (b) J
  replacement, REPRO_GATE / noise / our-J controls), MODE=final (C7, CSV only on PASS). Scalars by Newton on the SLATE
  likelihood only (the warm-up term has no normaliser and would push beta up), t by a decile profile search. Smoke has
  GRADCHECK (manual U / V / scalar gradients + Hessian vs autograd and finite differences) and EXCOS_MATCH.

## B8 [CODED (mg_b8_attskip.py + mg_b8_driver.sh, job block JOB-magpie-B8 in JOBS_DRAFT.md), rank 2; BIGSTEP.md Round 3; ~0.5 h code (per-cell weight hook in mg_l14_sph.py / mg_l1_sals.py, as box4's SKAGG), ~10 min box (box3/box4/box5, any K24 cache)] Attention-weighted skips in the signed-ALS item fit: a skip of an item the user is TYPICALLY shown is a strong negative, a skip of an atypical item is not (weight lift^+a; Fable R4's V3 tested only lift^-1 and lost 0.0064)
- Mechanism. Utility = beta u.v + hinge(typicality) (Q11/T20). A skip of a typical item (high ex_cos) means the user
  attended and did not click: real evidence that v is far from u. A skip of an atypical item is explained by the hinge
  alone and says little about u.v. L1/L14 weight every skip cell the same (WS 0.1, target -ANC 0.3), so 83% of the
  cells carry a confounded negative signal. Fable R4 V3 re-weighted cells by 1/lift (IPW, the OPPOSITE direction) and
  lost 0.0064 within at rho 0.895; V4 (c_u-weighted skips) was an L1 sibling at rho 0.976; box3 batch 3 partialled the
  MEAN shift out (offset) but kept uniform weights; box4 P6 scaled repeated skips (identical, repeats too rare). The
  information-weight version (skip weight increasing in typicality) has not been run.
- Pre-test (`mg_b8_attskip.py`, b0 config of mg_l14_sph.py: K24 SPH8 end, ANC 0.3, WSNC 0.1, WS 0.1, LAM 3, svd init,
  day-4 cutoff; the control must reproduce b0's raw line cosf AUC 0.79263 / within 0.7925 / rho blend 0.8981 exactly).
  Per-cell skip weight = WS * g_ui / mean(g): arms g = lift^a for a in {0.5, 1, 2}, lift = P(i shown to u)/P(i shown)
  from the rank-8 impression SVD clipped 0.2-5 (Fable R4 V3 recipe, quantiles 0.64/0.78/0.89/1.04/1.37); arm g =
  0.5 + 1.5 sigmoid(z(ex_cos_ui)) with the production r5b_expo ex_cos (K24, factor 0 dropped) standardised over cells;
  negative control a = -1 (must reproduce V3's ~-0.006 within or the harness is wrong); click cells unweighted. Score raw
  cosf on the 479,090 pool rows: within-event AUC on the 30,145 clicked events, AUC, paired event bootstrap (200 draws)
  vs the control, Spearman vs b0 cosf and vs the kept l15_l14hg columns. **PASS: within >= +0.0030 over the control
  (the size R3 1c says is needed for a taste-score gain to reach the GBDT) -> the l15_l14 head (mg_head, JOB-magpie-25
  recipe + G5) on the new columns, gated REPLACING l15_l14hg (>= +0.00010, 4/4). PARK: +0.0010..+0.0030 (rider for any
  family rebuilt anyway). DEAD: < +0.0010.**
- Expected within +0.000..+0.003; P(>= +0.003) 0.2; global if it passes +0.0001..+0.0003. Follow-up only on PASS: the
  same weight on the production softmax FT's negative terms (weighted softmax), one K24 family vs its control.
- Leak. Cells with e_ts < c; lift / ex_cos from impressions < c + own slate (label-free); final mode < C7 + eval
  slates as impressions (as production). Clean.

## B10 [CODED (tools/loop/mg_b10_evalmix.py; --weights in mg_gate_nested / mg_l18 / mg_l31 / mg_b5; JOBS_DRAFT JOB-magpie-B10, box1), rank 3; BIGSTEP.md Round 3; ~1 h code (row weights in the AUC, Caruana and gate), 30-60 min box1 (val files only); aims at the PRIVATE metric] Eval-item-mix weighted selection and refit: val is 2.2x as cold-item-heavy as eval (feinmaster F16), and every gate decision and every Caruana weight was fitted on that mix
- Mechanism (area b/e, item axis). F16 (agent-exchange 2026-11-02_nihal-to-adarsh_f16-cold-item-mix.md): val rows by
  the item's pre-cutoff clicks 0 / 1-4 / 5-19 / 20+ = 3.2 / 37.7 / 51.0 / 8.1% vs eval 0.7 / 18.4 / 58.9 / 22.0%;
  eval/val weights 0.219 / 0.485 / 1.157 / 2.718; the r6_rg blend re-weighted to eval's mix reads 0.82762 vs 0.81747
  (most of the +0.0134 val -> board offset). Families differ by bin (rglgb 0.718/0.769/0.817/0.836 vs sphere lineage
  0.727/0.771/0.821/0.844). Q10 and R12 weighted by USER cohorts (delay x h_len x u_imp): dead / same delta; F16 gated
  only an item-dependent family MIX over A1 (+0.00002, 2/4). Never run: the weighted house gate, the weighted drop-one,
  the weighted nested Caruana, and B5's re-admission on the weighted metric. The private board is 70% of eval rows,
  i.e. exactly the weighted metric; public SE 0.00012 cannot confirm it, so the pick must follow L19's nested rule.
- Pre-test = the item (box1, val files; weights label-free). (a) Row weights from `data/train.npz`: item clicks with
  e_ts < C4 for the 479,090 pool rows; eval bin shares from `data/eval.npz` items with all train clicks (< C7);
  w = eval share / val share per bin (expect ~F16). (b) Weighted AUC = weighted Mann-Whitney (pair weight w_pos w_neg via
  weighted rank sums; must equal the plain AUC at w = 1). (c) L31 machinery (`tools/loop/mg_l31_blendbake.py`, 40 nested
  outer halves) with weights in BOTH the Caruana fit and the scoring: recipes {unweighted fit, weighted fit} x metrics
  {unweighted, weighted}, base = the a2 set (refit set + A2 column; add J18 / J20 if kept by then). (d) Drop-one of the
  kept families on the weighted metric. (e) `mg_b5_readmit.py` on the weighted metric for the near-bar FAIL lines
  (k24g, k20lw6g, k20r5lw10g, B_*, k14r5g, rgch, atu40_lgb, mg_l14_a0, fm_exporesid, rgxl1, J13 rgx). **PASS: weighted
  fit >= +0.00010 over the unweighted fit on the WEIGHTED held-out metric (>= 32/40 halves) AND >= -0.00005 on the plain
  one -> `box_..._evw.csv` via `box/refit_write.py` with weights + L19 paired SE; or any re-admission >= +0.00010 (4/4) on
  the weighted metric -> its finals. DEAD: both < +0.00005.**
- Expected +0.0000..+0.00015 on the private board (weights are insensitive to user cohorts, Q10; item bins show larger
  family differences); P 0.3. Leak: weights use item click counts strictly before each cutoff (eval's from train < C7),
  no labels of the scored rows; val labels only in the gate/refit as now. Clean.
- Coded (loop-magpie, untested, py_compile only): `mg_b10_evalmix.py` builds the weights exactly as F16's
  fm_d4_evalmix.py (asserts val rows >= C4, bin weights within 3 % of F16), runs the 2x2 nested Caruana itself (same
  rng(0) halves as L31), L18 drop-one and B5 (near-bar `--b5-only` list) unweighted vs `--weights`, an L31 weighted
  rider, and writes `box_b10_evw.csv` only if the weighted recipe changes the blend. `--weights` (default off) added to
  mg_gate_nested / mg_l18_kept_honest / mg_l31_blendbake / mg_b5_readmit (shared `wauc_cols` = weighted Mann-Whitney,
  = sklearn sample_weight, = plain AUC at w = 1); mg_b5_readmit also got `--only-cands` and writes `cands_full.tsv`.

## B11 [CODED: mg_b11_slope.py + mg_b11_driver.sh, JOBS_DRAFT.md JOB-magpie-B11; rank 4, closes a door; BIGSTEP.md Round 3; ~0.5 h code, 15 min box3/box4] Per-user attention slope: user heterogeneity in the exposure-typicality channel (w_u on the CONTINUOUS hinge), EB-shrunk, as head columns
- Mechanism. G5/G6's success (user click share over discrete exposure groups, J20 kept-replacing +0.00012) says users
  differ in HOW they respond to what they are typically shown; the hinge in every head is global. beta_u (taste
  sharpness) is real (split-half +0.10) but was +0.00002 as a feature (Q26 heavy users +0.00000); the popularity lean
  (F19) is dead; per-user CTR per group adds 0 over G6 (box3 batch 11). A per-user SLOPE on the continuous typicality
  has not been estimated: it is the one-parameter parametric reading of G5 that does not need groups.
- Pre-test. Users with >= 30 pre-C4 rows: per user a 2-coefficient conditional logit over their pre-C4 clicked events
  (11-way, outside option at the population c) on x1 = production sphere-8 cos (C4 vectors) and x2 = production
  ex_cos, within-event centred; EB shrinkage of (b_u, w_u) toward the population (tau from between-user variance minus
  mean squared SE). Gate 0: split-half reliability of w_u (odd/even events): r >= 0.10 and z >= 3 vs a permuted null,
  else DEAD. Columns on the pool val rows: w_u, w_u x ex_cos_c, w_u x relu(ex_cos_c - t), b_u, b_u x cos_c, n_u;
  box3's resmine harness (shallow arm, calibrated base) over pool + kept INCLUDING `box2_l15_l14hgxm_va.npy` (G5).
  **PASS: >= +0.00015 (4/4) -> EXPO_EXTRA columns (box3_g5_extra layout) into the l15_l14hg head, replacement gate
  >= +0.00010 (4/4). DEAD otherwise.**
- Expected +0.0000..+0.0001; P 0.15. Leak: pre-cutoff labels/impressions + own slate; final mode pre-C7. Clean.

## Checked for Round 3 and NOT proposed (so nobody re-opens them)
- Eval-wide item show frequency / the sampler's current item weights: the exposure SVD at eval already holds all
  529,390 eval impressions (x_all, T21/T23, production), factor 0 (popularity) dropped from ex_cos; the GBDT's i_imp /
  i_clk / i_ctr count train rows before the cutoff only (pipeline.py 147-150); Q44 measured the all-target-slate count
  and the +-12 h local target-slate count: within 0.500, residual -0.00002; R14 raw f_i -0.00060; the sampler is static
  (box4 b1 #2, box3 b4); SLATE_EVIDENCE: eval slates carry no taste. An item's eval show count is its popularity x 1/7 of
  the train window. DEAD.
- Within-event row order / slot: clicked row position uniform 0.0993-0.1005 (R3 1d), wasabi audit, box3 b6 #1 (within-
  minute rank AUC 0.5005). DEAD.
- Click log as a sequence (inter-click times, sessions): SASRec 0.53 (SignalRank 0.515), Q14 item2vec near miss, wasabi
  session carry-over dead, T8/F15 gaps, box4 b1 #3; h_since_last_h / h_span_h / h_n_1d / u_since_last_imp_h are in
  production. DEAD.
- No-click utility as a function of slate quality: MNL outside option (P(any) = S/(S + e^c)) with IIA confirmed (Q25;
  T1 competitor coefficient real -0.175 vs twin -0.144, z ~2.4; box4 b2 crowding LR 17.8 = +0.0002 within), F17 event
  statistics dead, FB2.1 c is a constant (not a user trait), FB2.2 exact user MAP = click mean, B2 STOP. DEAD.
- Target encoding of (user, item-group): IS G5/G6 (J20 kept-replacing; J21 +0.00002 over J20); transpose G7 and
  profiles G8 saturated (box3 b10-11); B20 dead (covered by G6). LIVE, not duplicated; B9/B11 are its parametric readings.
- Already dead this afternoon elsewhere: eps accidental-click mixture (FB3.2), item scale / temperature (FB3.3, box3
  b5), drift (FB3.1, box4 b1), exact Bayes both sides (FB1), mixture / LDA / spectral exposure (box4 mixexpo), P4
  history-similarity columns, P6 repeat-skip weights, J19 learner swaps, J17 / box3 b8 more frames, J12-J14 cross-
  pollination, the scout leads (return-gap shift, P(any) x share, short-history router, Procrustes SVD, webinar
  features: SCOUT.md verdict).

## B12+ [OPEN] Panel items (docs/LOOP_magpie/PANEL.md, 2 Nov ~19:30): the NOT TRIED day-1 moves of ten disciplines
The panel checked the default playbooks of ad-tech CTR, choice econometrics, LTR/IR, Bayesian ML, causal/OPE,
simulator design, industrial/generative recsys, music rec, Kaggle and survival analysis against the record. Everything
else maps to DONE/DEAD or to B8-B11 (the specialist readings already queued). Three items are new; all small.
Shared harness: `box/box3_resmine.py` shallow arm (7 leaves, min 2000, R250/R500) over the calibrated kept blend incl.
J20 `box2_l15_l14hgxm_va.npy`, 4 event folds, pool rows (479,090; 47,909 first events, 30,145 clicked). Leak rule for
all three: labels and impressions < the row's cutoff + the row's own slate; eval slates only as label-free impressions.

### B12 [CODED: mg_b12_poisexpo.py + mg_b12_driver.sh, JOBS_DRAFT JOB-magpie-B12 (not posted); rank 1; PANEL §6/§4; ~1 h code, < 30 min box (torch CPU, any box)] Exposure sampler fitted by its own likelihood: Poisson / log-linear MF of the impression matrix as a replacement for the sqrt-normalised SVD in r5b_expo
- Mechanism. The exposure channel is the stack's largest (+0.00175 family, +0.0067 in the l15 head) and every family
  reads it through one estimator: `r5b_expo.exposure_feats` = svds(k 24) of the row/col^0.5-normalised impression
  counts, factor 0 dropped, cos(e_u, f_i). That is a Gaussian approximation to Poisson-sparse counts. The sampler form
  most simulators use is log-linear: n_ui ~ Poisson(exp(a_u + b_i + e_u.f_i)); its MLE separates user volume and
  popularity exactly and weights rare items' impressions correctly. Q16 (bilinear metric) and Q23 (groups) re-used the
  SVD basis; LDA / spectral (box4 mixexpo) are mixtures and lost 0.009-0.026 within. Nobody fitted the log-linear model.
  Twin ceiling Q22 (+0.0019 "reached") is for the twin's own sampler form.
- Pre-test (`mg_b12_expomle.py`). M = impressions with e_ts < C4 + each pool event's own slate (r5b_expo's matrix before
  normalisation). Poisson MF K 24 (and 16) with a_u, b_i offsets, full likelihood by Adam (per-user normaliser
  sum_i exp(b_i + e_u.f_i) = one 54k x 50k x 24 matmul per epoch, ~30 epochs), L2 1e-3, init from the SVD basis.
  Columns: exm_cos = cos(e_u, f_i), exm_dot, exm_rate = b_i + e_u.f_i, within-event rank/gap, |e_u|, log n_imp.
  Score alone with `box/box4_mixexpo.py` (same rows; ex_cos baseline 0.5696 within on clicked events), then the
  residual harness with the 7 columns. **PASS: within >= 0.5796 alone AND residual >= +0.00010 (4/4) -> swap ex_* for
  exm_* in one K24 family (box/family.py) + EXPO_EXTRA in the l15_l14hg head, replacement gates >= +0.00010 (4/4).
  PARK: residual +0.00005..+0.00010 (rider for any rebuild). DEAD: within < +0.003 over the SVD or residual < +0.00005.**
- Expected +0.0000..+0.0004 global; P(PASS) 0.25. Leak: identical inputs to r5b_expo (final mode < C7 + all eval slates
  as label-free impressions). Clean, inside the team rule as written.

### B13 [CODED (mg_b13_reclick.py + mg_b13_driver.sh; job block JOB-magpie-B13 in JOBS_DRAFT.md; pre-test = box3 resmine harness, shallow; build = box3_famx FEXTRA on one K24 family), rank 2; PANEL §8/§1; ~0.5 h code, 10 min box] Per-user re-click propensity (gamma_u) and its interaction with a repeat candidate, as head / J18 columns
- Mechanism. Events with an in-history candidate are 23 % of val events (has-click 0.716/0.789 vs 0.602); repeat rows
  CTR 0.299 vs 0.057. Production has the PAIR (`ui_imp`, `in_hist_cnt/rank/age`) and the SLATE (`n_rep`, `n_seen`)
  but not the USER's own tendency to re-click. Repeat work so far (RL §3 repeat forms, R5 Q5 specialist, box4 P6) never
  made it a user trait; box3 b1 shows weak multi-way interactions do not survive the residual when left to the trees.
- Pre-test (`mg_b13_urep.py`; data/train.npz + eval.npz). As-of-C4 per user: u_rep_shown, u_rep_clk, u_rep_ctr =
  (clk + 5 x 0.299)/(shown + 5), u_fresh_ctr likewise, u_rep_lift = logit difference, h_dup_frac = 1 - distinct/len of
  the row's own history (label-free, works for eval-only users); interactions u_rep_ctr x [in_hist_cnt > 0],
  u_rep_lift x n_rep, h_dup_frac x [in_hist_cnt > 0]. Residual harness (shallow). **PASS: >= +0.00010 (4/4) ->
  EXPO_EXTRA columns (box3_g5_extra layout) into the l15_l14hg head and the J18 single model, replacement gate
  >= +0.00010 (4/4). DEAD: < +0.00005.**
- Expected +0.0000..+0.0002; P 0.2. Leak: rows with e_ts < c, own history only. Clean.

### B14 [OPEN, rank 3, closes a door; PANEL §7; ~0.5 h code, 10 min on any K24 box] Frequency-scaled regularisation (iALS revisited, Rendle 2022) in the signed-ALS item fit
- Mechanism. lambda_i = lambda (n_i + alpha_0)^nu, nu ~ 1, changes how a 5-click item is shrunk relative to a 50-click
  one, i.e. the within-slate order of rare items (25 % of val candidates have <= 7 clicks). L1/L14 use a flat LAM 3
  (LAM >= 10 collapses the signed fit); Fable R4 varied loss and cell weights, never the regulariser's count dependence.
- Pre-test (hook in mg_l14_sph.py as box4's SKAGG). b0 config (K24 SPH8 end, ANC 0.3, WSNC 0.1, WS 0.1, LAM 3, svd
  init, day-4 cutoff); control must reproduce b0's raw line (cosf AUC 0.79263 / within 0.7925 / rho blend 0.8981). Arms
  nu in {0.5, 1} x alpha_0 in {1, 5}, LAM rescaled so the mean lambda stays 3, users and items separately. Raw cosf on
  the pool rows: within on the 30,145 clicked events, paired event bootstrap (200 draws) vs control, Spearman vs b0.
  **PASS: within >= +0.0030 (R3 1c bar, as B8) -> l15_l14hg head on the new columns, replacement gate >= +0.00010
  (4/4). PARK: +0.0010..+0.0030. DEAD: < +0.0010.**
- Expected within +0.000..+0.002; P(PASS) 0.15; global +0.0001 if it passes. Leak: cells with e_ts < c. Clean.

### Panel: considered and NOT queued (PANEL.md, last section)
FFM / GBDT-leaf LR (L24, DeepFM, J19 <= +0.00005); IDF-weighted history profiles (box3 b6 #3, T2); consideration-set
exact form (share-only T20); nested logit by item group (box4 b2); IPS anywhere (F4 V3); Hawkes / survival / drift /
seasonality; semantic-ID codes (G6, B20); sequence transformers; two-tower from random init; history-dropout
augmentation; adversarial reweighting (adv_val -0.0004); P(any) x share (B2 STOP); a single calibrated model as the
final file (AUC-neutral; J18 is that line).

## B15+ [OPEN] Single-model pipeline audit (docs/LOOP_magpie/AUDIT.md, 2 Nov ~21:00): the all-blocks model J18 ships an untuned head
The audit read pipeline.py, box/family.py, box/xfam.py, mg_head.py (J18's trainer) and the drivers end to end. Training
volume (lcurve +0.00014 per doubling), learner (J19), listwise objectives (r14) and the family round rule (Q28) are
measured saturated. What is NOT measured: J18 (our strongest single model, 0.81678, in the combo) runs `mg_head.lgb_bag`'s
L15-head defaults (63 leaves, min_data 300, feature_fraction 0.8, lambda_l2 1, lr 0.03, NO backbone init_score, NR=600
picked on a 300-step grid on the reported val rows, 4 seeds of one config) on a 318-column frame of which ~40 % are
`_dmax/_rk/_ev*` twins. Shared inputs for B15-B17: box2's J18 frame (`box/work/k24` caches, `data_l15/l1l14` column
files, `expo_val.npz`, `expoBg6_val.npz`, `box/drivers/box2_j18_head.sh`); control = J18 as run at NSEED=2; n* always
nested (chosen on event half A, scored on B, swapped). Leak rule: same rows, columns and labels as J18; nothing new is read.

### B15 [CODED: mg_b15_j18arms.py + mg_b15_driver.sh (shared with B16), JOBS_DRAFT JOB-magpie-B15 (not posted); rank 1; AUDIT F2/F3/F6; ~0.5 h code, ~45 min box2] J18 head re-spec: the validated production config pair + backbone init + nested n* on J18's own frame
- Mechanism. The production families (family.py:34-35, pipeline.py:907-910) use (31 leaves, min_data 1000, ff 0.4,
  lr 0.03) + (63, 500, 0.5, 0.02), lambda_l2 10, init_score = logit(postU_pclick) (family.py:166, 211); J18 never ran
  with them (mg_head.py:324-345, :24 "no backbone init"). The only sweep on record (r9_hp) was one-at-a-time on a 30 %-user
  141-column frame with +-0.00015 noise; hpo.py ran once on the stale v4loo cache and its half-split fix was never re-run.
- Pre-test. Add FF, L2, INIT=1 (init_score from the `postU_pclick` column already in the row), CH=50 AUC grid and FOLD
  (nested n*) knobs to `mg_head.lgb_bag`. Arms at NSEED=2: (a) control; (b) cfg0 31/1000/0.4/l2 10; (c) cfg1
  63/500/0.5/lr 0.02/l2 10; (d) = (b) + INIT=1; (e) rank bag of (b)+(c) with INIT=1. ~8-10 min per arm on 96 cores.
  Rider: J18's val file through `tools/loop/mg_b2_between.py` (lambda scan; expect lambda* = 1.0).
  **PASS: best arm >= control + 0.0005 at nested n* (paired event bootstrap 200 draws, CI > 0) -> final at n* x 1.42,
  gate REPLACING box2_j18n6x in the combo at >= +0.00010 (4/4). PARK: +0.0002..+0.0005 -> ship as the J18 twin in J22b's
  slot instead of a re-seed. DEAD: < +0.0002.**
- Expected +0.0001..+0.0004 single; P(PASS) 0.2. Leak: none.

### B16 [CODED: in mg_b15_j18arms.py b16 step, runs inside JOB-magpie-B15 after B15; rank 2; AUDIT F5; 0 h code, ~30 min box2, after B15] Redundant-column pruning on the J18 frame
- Mechanism. pipeline.py:561-579 writes `_dmax` + `_rk` twins for 21 columns and `_evmax/_evlse/_evmean` for 7 (68 of
  141 cache columns); the exposure block adds 6 x (`_dmax`, `_rk`) + 5 Q23 `_dmax`. `_rk` is a 10-level step function of
  `_dmax`'s ordering; the three `_ev*` are monotone summaries of one slate vector. With ff 0.8 every tree sees nearly all
  twins (less bag diversity, split search on duplicates); the production configs at ff 0.4-0.5 are immune (B ablations).
- Pre-test. LDROP/DROP regex arms on the B15 best config: (a) `_rk$` (27 cols); (b) (a) + `_(evmax|evmean)$` (14, keep
  `_evlse`); (c) (b) + `exd[0-9]+` (16 raw per-factor exposure products; Q16 metric <= +0.00007); each at ff 0.5 and
  0.8, NSEED 2, nested n*. **PASS: >= +0.0005 over the B15 best -> adopt. PARK: within +-0.0002 -> adopt the pruned frame
  (halves J18's 18 GB final RAM). DEAD: < -0.0002 (the twins carry signal; keep them).**
- Expected +-0.0001 (closes a door); P(PASS) 0.1. Leak: none.

### B17 [CODED: mg_b17_mnlobj.py + mg_b17_driver.sh, JOBS_DRAFT JOB-magpie-B17 on the production K24 exposure family frame, m 0.3/0.7/1 vs m=0; rank 3; AUDIT F4; ~1 h code, 30-40 min box2] Exact 11-way slate-MNL objective (with outside option) as a LightGBM custom objective on the J18 frame, mixed with binary logloss
- Mechanism. Listwise losses lost (xendcg -0.00093, lambdarank +0.00004, r14) because global AUC is 99.998 % cross-event
  pairs (F3 1a) and they drop the P(any) level. The DGP's own likelihood keeps it: p_j = exp(s_j) / (exp(c_e) + sum_k
  exp(s_k)), c_e = a constant fitted once (or the `u_noclick_util` column), grad_j = p_j - y_j, hess_j = p_j (1 - p_j),
  mixed (1 - lambda) binary + lambda MNL. The MNL nets on the same frame (mnlx_*, 0.8146) hold 11/48 of the Q28 team
  greedy next to the binary GBDT (24/48), so this objective decorrelates on this frame; a GBDT carrying it should beat the
  MLP (J19: GBDT > CatBoost > MLP on these columns). Never tried on a GBDT here.
- Pre-test. `objective` callable (LightGBM >= 4) on the J18 frame; rows are event-contiguous in the cache (pipeline.build
  groups by event; assert `ytr.reshape(-1, 10).sum(1) <= 1`); init_score 0 or logit(postU_pclick); nested n*; NSEED 2;
  arms lambda 1.0 and 0.5. Report standalone, within-event Spearman vs the pool, gate as an ADDITION to pool + kept + J18.
  **PASS: single >= B15 control + 0.0005, OR (standalone >= 0.8160 AND rho <= 0.95 AND gate >= +0.00010, 4/4) -> final at
  n* x 1.42, keep. DEAD: standalone < 0.8150 or gate < +0.00005.**
- Expected +0.0000..+0.0003 single, rho 0.93-0.96; P(pass either bar) 0.25. Leak: the outside option uses the row's own
  event only; same labels as J18.

### B18 [CODED: mg_b18_nscale.py + mg_b18_driver.sh, JOBS_DRAFT JOB-magpie-B18; was OPEN, rank 4, idle box only (~1.5 h, not < 60 min); AUDIT F8] Validate the 3-frame -> 6-frame jump: n* scaling and family order at VAL_DAY=6
- Mechanism. Every weight, gate and n* was fitted on 3-frame models (days 1-3, as-of-C4); the finals train on 6 frames
  as-of-C7 (2.1x rows). Round rules differ (family.py x1.42, xfam/pipeline x1.1; lcurve says n* ~ x1.26 per doubling ->
  x1.3 for 2.1x). L33's e_ts cross-fit covers weight drift within the val day, J17 covers frames for rglgb only
  (+0.00004); no measurement of whether click-volume-sensitive heads (item vectors: +0.009 within per doubling) change
  the standalone order at C7.
- Pre-test. fam2.sh K24 with VAL_DAY=6 (~30 min), family.py control (n* at 5 frames vs 460/410 at 3; predicted x1.19),
  J18 columns at days 1-5 + head (~25 min). Report n*(5)/n*(3) and the standalone order of {tsfx24g recipe, J18,
  l15_l14hg head if cheap} vs VAL_DAY=4. **Action if n* ratio outside [1.10, 1.45]: set GROW to the measured exponent and
  rebuild the two heaviest finals (tsfx24g, J18); if a standalone order flips by >= 0.0005: refit Caruana with that
  family shrunk toward the 5-frame order. Otherwise DEAD (write the number, stop).**
- Expected board effect +-0.0001; P(action) 0.2. Leak: VAL_DAY=6 labels are train labels; nothing eval.

### Audit: checked and NOT queued (AUDIT.md F1, F3, F7, F9)
More frames / 12-h cutoffs / day-0 targets (lcurve +0.00014 per doubling, J17, W5, box C); the family round rule (Q28
n* x 1.42 is on the plateau side); pipeline.py's own stale BAG rounds 1500/1200 x1.1 and best_iter x1.1 (no pool family
uses that path; hygiene fix only, README still points at it); single-model calibration (binary logloss already targets
the global ranking; B2); the SLATE `pool_cos_all`/`cooc_cos_all` leak columns (absent from the box caches, which are
built without SLATE; add an assert in family.py / mg_head.py).
