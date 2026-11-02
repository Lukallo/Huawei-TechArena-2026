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

## L9 [OPEN, rank 5, after L6-L8 raw numbers] Estimator-diverse column pack ("L1x"): one head over L1 (ridge), L7 (posterior), L8 (pairwise), L3 (click-only iALS, mg_l3_clickals.py), L2 (exact-likelihood refinement) and a soft-impute convex fit of the same signed matrix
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
