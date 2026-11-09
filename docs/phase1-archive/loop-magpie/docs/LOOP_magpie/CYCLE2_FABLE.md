# CYCLE 2 / Fable (magpie-fresh-eyes, 3 Nov 2026): light-history users and rare items, from first principles

Board: combo8 0.832342 (team best), 15th 0.832601 (gap +0.00026). Read-only: INSTRUCTIONS, the error audit, CYCLE1 /
CYCLE1_PRETEST / CYCLE2 (magpie-cycle2's user-profile round), BIGSTEP, RESEARCH_ROUND5B (T1-T28), LOOP_CLAIMS (main),
box/QUEUE + box/RESULTS (claude-dev), `pipeline.py` feature code, `tools/loop/mg_c1_pretest.py` and `mg_error_audit.py`.
No compute, no git writes.

## 0. What the record already says about these two cohorts (read before the hypotheses)

1. **The twin true-p ceiling is the wrong reference.** T7 (`r5b_seg.py`, round 5B) ran OUR pipeline on the calibrated twin
   and on real data and compared AUC by h_len, u_imp, i_imp and delay segment: "within ±0.007 everywhere, same shape".
   The audit's gaps (light users 0.750 vs 0.900, rare items 0.735 vs 0.881) are gaps to a scorer that knows U and V. With
   the twin's own estimator the same cohorts are expected to show the same 1.1-1.3 loss/pair ratios as real. Nobody has
   re-run that comparison with the current stack or with the audit's cohort definitions (item CLICKS, not i_imp), which is
   why H0 below is a 20-minute measurement, not a feature.
2. **Every channel a light-history user has is already in the posterior.** Clicks (sphfit MAP, post6/10/F/U/J, Rocchio);
   skips of logged impressions including no-click events (`PSKIP`: exact-likelihood gradient, each skipped item pushes the
   user away by its predicted click probability; `ft_skip`, `u_noclick_util`, `u_oe_k*`); own exposure slates (e_u, ex_cos,
   transductive own slate); c_u evidence (`postU_pany`, rates). T2 (exact IS posterior over (u, c_u) under the 11-way MNL
   with skips, no-clicks and warm-up) adds +0.000 within on the twin. Group-profile smoothing in every flavour is dead
   (G6 global prior, J28 impression prior, C2 2-hop / popularity / skip-share profiles, B8 attention skips, F4 EB priors).
3. **The one thing that repeats across the dead cohort tests and was never addressed is the path, not the columns.**
   J29 clicker centroids: rare within +0.0035..+0.0069, global <= 0. C2 popularity strata: rare within +0.0018, light
   within +0.0009, global -0.00007..-0.00014 (0/4). C2 2-hop: light within +0.0005..+0.0008, light-ROW global AUC
   -0.00007..-0.00026. Every time, the residual LightGBM (binary objective, free between-event movement) converts a real
   in-slate re-ranking into a between-event re-scaling of the cohort's rows, and the audit's offset probes say that scale
   was already at its optimum. The same information put through a share-only path has a precedent: G6 and L14 columns
   were dead in GBDT families (L11, box3_k24g6 +0.00007) and PASS in the MNL net's share-only exposure branch (J23
   +0.00010..+0.00016, J26 +0.00026). That is H1.
4. **Eval carry is < 1 for both cohorts.** At C7 users have 7 training days, so h_len <= 4 and "<= 5 clicks" are smaller
   shares of eval rows than of day-4 val rows (feinmaster F2: new-user gains carry x0.46). Any cohort fix should be
   priced on eval shares before a box is spent (part of H0).

Within-slate gains translate to global roughly 1:1 when uniform (pool -> combo6: within +0.00124, global +0.00133). A
gain confined to 6% (rare) or 13% (light) of pairs therefore caps at about +0.0003 / +0.0002 global for within +0.005 /
+0.0015, and the realistic residuals below are a third of that.

## 1. Hypotheses

### H0 (run first, decides whether J36 continues). Per-cohort reference = our own pipeline on the twin, plus eval cohort shares
- **Mechanism.** If our recipe on `data_twin_real` shows the same loss/pair ratios on h_len 0-4 and item clk <= 5 as on
  real (1.16-1.34 / 1.13-1.35), the excess loss is estimator variance on sparse entities under the generator's own
  model, and no column can remove it; only more clicks per entity would, and eval has 7 days of them. If the twin
  pipeline's ratios are materially LOWER (e.g. <= 1.05 on h 1-4 or item 3-5), real data has cohort structure the 8-D MNL
  twin lacks and the cohort program is justified.
- **Not on the dead list:** T7 did this with the round-5 pipeline (0.8099) on i_imp/h_len quantile segments; it was never
  done with the audit's cohorts (item clicks, h_len 0 / 1-4 split, rare-pos x popular-neg cell) or the current features.
- **Expected:** twin-pipeline ratios within 0.05 of real on both cohorts (P 0.75) -> close the cohort axis for good and
  redirect J36 compute to variance reduction / the honest pick.
- **Pre-test (~20 min laptop, < 6 GB; the only item over the 15-min mark, because it trains one light model).**
  (a) `DATA_DIR="C:/Users/luka/Documents/2026 Huawei TechArena/data_twin_real" VAL_DAY=4 K_SVD=14 FT=1 SPH=1 KAPPA=1
  POST=1 POST_ITEM=1 POST_FIT=1 PSKIP=1 UCU=1 RATES=1 NOCAL=1 OE=1 EV=1 BAG=0 python pipeline.py` (the twin dir already
  holds `ft_c*_k14_r0.4_c0.35_e8.npz` for every cutoff, so no FT fit); save the val scores and `va_rowidx`. Twin slates
  and timeline are the real ones, so the pool's 479,090 val rows index the same rows; labels come from the twin's
  `r_click`. (b) `mg_error_audit.py`: add the pipeline score to the twin model dict next to `twin_true_p` (3 lines; the
  cohorts are already recomputed on the twin's clicks/histories) and print the main table for h_len 0 / 1-4 / 5-9 / 10-20,
  item clk 0 / 1-2 / 3-5 / 6-10 / 11+, the rare-pos x popular-neg cell and within-slate per cohort. (c) Eval shares: from
  `data/eval.npz` `h_off` (share of eval rows with h_len <= 4) and the pre-C7 deduplicated click log (share of eval
  candidates with <= 5 clicks), 1 minute of numpy. **Reading:** |ratio_twin_pipeline - ratio_real| <= 0.05 on both
  cohorts -> STOP the cohort program (write the number into QUEUE J36 and LOOP_CLAIMS). Otherwise H1-H3 are worth boxes
  and the eval shares set their price.

### H1. Share-only (event-sum-preserving) residual path for the cohort columns that already win within-slate
- **Mechanism.** Keep the calibrated base's event sums S_e = sum_event p0 (its between-event order is at the optimum:
  lambda* = 1.0, offsets null, segment mixes null) and let new columns move only the within-event split:
  p_final = S_e x p1 / sum_event p1, where p1 is the ordinary residual-GBDT output. The MNL exposure branch does exactly
  this (adds to candidate logits, never to the no-click logit), and that is where G6/L14 passed after failing in GBDTs.
  J29's cc columns and C2's N/NB/P columns have measured in-cohort within gains of +0.002..+0.007 that the plain path
  threw away as between-event noise.
- **Not on the dead list:** J29, C2 and J28 were all run through the binary residual GBDT with free between-event
  movement; no cohort column was ever gated through a share-only path. It is not a cohort weight or offset (the event
  sums are untouched by construction), not a recalibration (B2/Q41 moved event levels; this freezes them).
- **Expected:** rare within +0.003..+0.006 and light within +0.0005..+0.0012 retained (they are already measured); global
  +0.00003..+0.00015; P(>= +0.00010, 4/4) ~0.2, the best of this cycle because the within gains are not hypothetical.
  Risk: the plain path's between-event moves were partly GOOD (combo6 beats the pool in-cohort globally by +0.0013..
  +0.0028) and the projection also removes those; the control arm measures that.
- **Pre-test (~5 min on top of `tools/loop/mg_c2_pretest.py`, which already builds N/NB/P/S and the harness in 97 s;
  add the J29 cc columns = one sparse product of the deduplicated click log with the C4 unit user vectors, LOO on the
  scored user, seconds).** For each existing arm (control A, N, NB, P, cc, cc+N) score both paths: plain (as now) and
  projected (p_final above, with p0 = the per-fold calibrated base and p1 = the residual output, both as probabilities).
  Report global OOF AUC and the 4 fold deltas vs the PROJECTED control, within-slate all / light / rare, and light-row and
  rare-row global AUC (C2's columns). Also one mix arm with no new columns: pool within-shares on repeat and off-top-group
  rows with combo6 event sums (the audit's two within-slate trade-offs, -0.0019 / -0.0017, which the level-moving segment
  mix could not recover). **PASS:** projected arm - projected control >= +0.00010 (4/4) with the cohort within gain
  retained (rare >= +0.002 or light >= +0.001). **Build on PASS:** the share-only path as a `mg_head` option (event-sum
  freeze after the GBDT) on the l15_l14hg6 and J18 arms with the winning columns; or, more simply, the same columns
  appended to the J26 MNL share-only branch (box4/5/6 inputs exist), gated replacing box4_j26a.
- **Leak status:** identical inputs to J29/C2 (click log and impressions < C4 + own slate; val labels only in the
  training folds of the harness).

### H2. Data-driven item concentration kappa_i (clicker agreement) in place of the click-count proxy, item side and user side
- **Mechanism.** The production item uncertainty is `Ai = A8(2 x item clicks)` (`pipeline.py` POST block; `Aif(2.55 x
  icl)` in POST_FIT), i.e. the posterior concentration of v_i is a function of the click COUNT only. Under the generator,
  a click is approximately a vMF draw of the clicker's u around v_i with concentration ~beta, so the posterior
  concentration of v_i is the norm of the clickers' resultant, beta x |sum_w u_w|: five clickers who agree pin v_i far
  better than five who are spread or who are one light user re-clicking (repeat bonus, not taste). For a rare item the
  difference between "3 coherent heavy clickers" and "3 incoherent light clickers" is the whole information content, and
  the GBDT sees only i_clk / i_nusers. The same kappa_i, used as the per-item weight in the user's history sum, sharpens
  the posterior of a light user whose 1-4 history items are rare-but-coherent and flattens it for incoherent ones.
- **Not on the dead list:** J29 used the clicker centroid DIRECTION (cc_cos, cc_gap); its length was never a column. F4
  EB priors shrink toward exposure neighbours; residual ALS / anchored refinement refit v_i; this changes neither v_i nor
  any level, only the per-item confidence multiplier on cos. Not a cohort offset (it varies within every i_clk bin).
- **Expected:** rare within +0.001..+0.003, light within +0.0005..+0.001, global +0.00000..+0.00008; P(pass) ~0.1.
  It is the last unmodelled term of the item-side predictive, and T3/T4 say the item side is data-limited, so the honest
  expectation is a sharper rare-item ranking that the global metric barely sees; run it through H1's projected path too.
- **Pre-test (~4 min, < 4 GB, in the C1/C2 harness).** Click log `cl` as in `mg_error_audit.build_cohorts` (train
  labels + train/eval histories < C4, dedup (user, item, ts)). U, V = the C4 K24 unit user/item vectors J29 used (box
  `sphfit_c1737676800_k24_lw.npy` / the matching ft file; any one lineage). Per item: n_i = distinct clickers, Q_i =
  sum of unit u_w over distinct clickers (LOO of the scored user when it clicked i), R_i = |Q_i| / n_i, kappa_i =
  R_i (8 - R_i^2) / (1 - R_i^2) x n_i / (n_i + 3) (the sph_kappa estimator), A_i = I_4(kappa_i) / I_3(kappa_i).
  Columns: `i_R`, `i_kap`, `i_A`, `ft_cos` = cos(U_u, V_i), `ft_cos_A` = i_A x ft_cos, `i_rep_frac` = 1 - n_i / clicks_i;
  user side: Rocchio sums over the scored event's history items with weights A8(2 x icl) (production form) and with
  A_i (new), predictive log-ratio log_cd(|M|) - log_cd(|M + beta V_i|) for both (`pp_icl`, `pp_kap`) and their
  difference. Arms over the expo control: K (item columns), KU (K + user columns), each plain and projected (H1).
  Report global, folds, within all / light / rare, rare-row and light-row global. **PASS:** >= +0.00010 (4/4) and rare
  within >= +0.002 (K) or light within >= +0.0015 (KU). **Build on PASS:** replace `2 x icl` by kappa_i in the POST /
  POST_FIT shrinkage of the production cache (one line each) and rebuild one K24 family with the production recipe;
  gate vs pool + kept with the same-recipe control.
- **Leak status:** clean (clicks < C4, own-user LOO; no val labels).

### H3. No-click-event skips as rare-item evidence, as a gated COLUMN rather than a backbone swap (box pre-test, not laptop)
- **Mechanism.** 37% of events have no click and never touch the item vectors in the production fine-tune (clicked
  events only); for a rare item with ~80 impressions and 3 clicks, those skips are ~40% of its evidence and the only
  evidence that is not already in the 3 clicks. B3's outside-option fine-tune used them and gained +0.0010 within
  standalone, but was measured only as a BACKBONE swap through a whole K24 family (+0.00004 4/4), where popular items
  (no gain, more noise) dominate. As a column `oo_gap` = cos(u, v_i^oo) - cos(u, v_i^prod) with i_clk and i_imp beside
  it, the trees can use it only where the skip evidence is a large share of the item's data.
- **Not on the dead list:** B3 = backbone replacement; B8 = attention-weighted skips in the L14 ALS fit (a different
  estimator); L14 "split no-click skips" is the signed-ALS basin. The gated-column form was never run.
- **Expected:** rare within +0.001..+0.003, global +0.00000..+0.00006; P(pass) ~0.1. Lower than H1 because B3's within
  gain was small to begin with.
- **Pre-test (box4, ~5 min; the oo val vectors from JOB-magpie-31 are on box4, not the laptop).** Score the pool val rows
  with the B3 oo K24 user/item vectors and the matching production vectors at C4: `oo_cos`, `prod_cos`, `oo_gap`,
  `oo_gap_rk` (within-event pct rank), `oo_gap x log1p(i_clk)`; arms over the expo control, plain and projected; same
  report as H2. On a laptop-only day: `box/embtest.py`'s `oo` recipe at K14 on clicks + no-click slates < C4 (one FT, the
  only cost; likely 10-20 min).
- **Leak status:** clean (impressions and labels < C4).

## 2. Not proposed, and why (so the next cycle does not re-derive them)
- Co-exposure smoothing of rare items' exposure vectors: the degree-normalised SVD already pools an item's impressions
  through its users' vectors; a second hop is the same estimator. Exposure is independent of taste (T14/T19), so
  exposure-space neighbours carry no taste prior (F4 dead).
- Sampler profile as a c_u or taste prior for light users: R^2 of taste on exposure -0.14; c_u has no observable
  correlates (T8, Q43, F7); G6u and C2 dead.
- History-item quality for light users as COUNT columns (`h_pop_mean`, `pop_vs_hist`, `Aif(icl)` in POST_FIT already
  carry the count form); the agreement form is H2's user side.
- Item age / first-impression time: no item introduction over time (0 cold items in eval; no CTR drift), so age is a
  noisy copy of i_imp.
- Slate context, IIA, group crowding, repeat propensity, time patterns, warm-up click density, history timing: all
  measured null (resmine b1/b4, B13, T8, r14 warmrate, F15).

## 3. Order
H0 first (it can end the program honestly); then H1 on the laptop with C2's script; H2 inside the same run; H3 only as a
box4 side job if H1 passes (its value is in the projected path). Any PASS vs combo6 needs a re-check vs combo8 before a
build, and an eval-share price from H0(c).
