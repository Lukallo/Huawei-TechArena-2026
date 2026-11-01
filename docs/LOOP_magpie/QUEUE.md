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

## L2 [OPEN, after L1 step 1] Exact-likelihood refinement of L1: 11-way slate MNL with free users, warm-started, Laplace variance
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
