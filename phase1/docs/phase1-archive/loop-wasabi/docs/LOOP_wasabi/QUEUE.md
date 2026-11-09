# loop-wasabi Track B queue

Format: `## W<n> [OPEN|RUNNING|DONE|DEAD: reason] title`. Full mechanism and evidence for the items carried over
from Adarsh's queue are in `docs/R5_LOOP/QUEUE.md` (Q35, Q17, Q24, Q30). Read those sections before starting.

## W1 [DEAD 2 Nov: split-half c_AB +0.0008 max (bar +0.01), taste-only within +0.0003 [−0.0000, +0.0007] (bar +0.002); per-event variant weaker; see RESULTS] Q35 gate, steps 1–2: exposure-aware sphere fit at the day-4 cutoff (no bag needed)

- Port `docs/R5_LOOP/diag/r7_lab2.py ARM=expo_est` to real data in the `docs/R5_LOOP/diag/r7_real_ref.py` frame,
  at the day-4 cutoff.
- The offset per training event is a·E[log π_u(g)] + b·e_u·(f_i − m_g), with (a, b) = (0.63, 1.78). Exposure
  coordinates come from `r5b_expo.py` (label-free impressions before the cutoff, plus the event's own slate).
- Variant: a per-event offset from Q32's e_u^(h).
- **Non-circular gate:** split-half c_AB of the new vs old sphere vectors (`splithalf.py`). Then the within-event
  AUC of the taste-only part on VAL_DAY=4 first events (mean-history and Rocchio queries).
- **Pass to W2:** c_AB +0.01, or taste-only within +0.002. Cost: about 1 h, < 3 GB.

## W2 [DEAD: W1 failed its gate (c_AB +0.0008 vs +0.01, within +0.00038 vs +0.002)] Q35 step 3: residual columns over the tsfx24g bag

`sph_roc`, `sph_full` and `sph_hist` from the new vectors, as residuals over the local tsfx24g bag (`r6b_gate.py`
harness, probit(rank) base). **Pass:** ≥ +0.0001 with CI > 0. Heavy build spec in Adarsh's Q35.

## W3 [DONE 2 Nov (box JOB-wasabi-2): expo vs control day 6 +0.00175 [+0.00144,+0.00211] = day 4 +0.00178; no growth at eval volume] Q17 steps 1–2: the Q11 exposure family at VAL_DAY=6

- Needs a day-6 tsf K24 cache (a 6.6 GB build, alone).
- Report expo vs control at day 6 against day 4's +0.00175.
- Step 3 (the volume-weighted greedy) is already DEAD: see `docs/R5_LOOP/RESULTS.md` A6. Don't redo it.

## W4 [DEAD: premise gone, W3 shows no exposure-gain growth from day 4 to day 6] Q24: residual exposure slope at day 4 vs day 6, extrapolated to eval

**Pass:** day-6 Δ ≥ +0.0002 global and λ_6 ≥ 2·λ_4. Spec in Adarsh's Q24.

## W5 [DEAD 2 Nov (box JOB-wasabi-1): arm -0.00025 [-0.00040,-0.00010] vs control, 4/4 folds < 0; house gate +0.00002 FAIL] Q30: `TARGET_END=split`

- In `pipeline.py` `train_events`: `w = (e_ts >= c) & (e_ts < end)`.
- Rebuild the tsn24 val cache (6.6 GB, alone).
- Bag at Q28's n* × (rows ratio)^0.5.
- **Pass:** ≥ +0.0002 with CI > 0, and no loss in delay 0–24 h.

## Fresh-eyes round 1 (Fable)

Read only: INSTRUCTIONS.md, RESEARCH_LOG §1 and §3, the RESULTS banners, the DEAD/CLOSED lines and PT2 "Closed".
Every probe is a `wasabi_fe_*.py` script in the repo root (< 1.5 GB, < 2 min each), VAL_DAY=4. The base is the r6_rg
board blend rebuilt from `data/pool/pool_r6_rg.npz`: 0.81747 on the 479,090 pool rows. Residual frame (fe_2/5/8/10):
LightGBM, init_score = probit(rank(blend)), 2 folds by user, 2 seeds, 250 rounds. Deltas are against a control that has
only the base score. The control itself is −0.00045 below the base, so arm − control noise is about ±0.0001.

**Pricing (fe_3: a toy of §1's generator, no data).** Oracle global AUC with exact vectors is 0.859. Taste error
dominates: moving cos(û, u) from 0.8 to 0.9 is worth +0.033. A perfect c_u is worth only +0.0015 to +0.003 at any taste
level. Within-event pairs are about 9 of ~450k negatives per positive, so global AUC ranks P(click) across events. fe_4
agrees: a separable mass/share stack lifts has-click AUC from 0.6705 to 0.6742 and gains nothing global. A gain of
+0.0005 needs about +0.002 effective taste cosine, or new information.

**Data integrity (fe_1): clean.**
- Rows are contiguous by event. CTR by within-event file position is flat (0.0625–0.0632), so there is no position channel.
- File event order is random, not time order. No slate has a duplicate item.
- All 5.18M train-window history entries match a train click (0 orphans).
- Eval histories have 0 entries at or after the cutoff and 0 orphans. No history entry sits at or after its own event.
- 1,411 same-user same-minute event groups: negligible.

## W6 [DEAD, gate executor B 2 Nov 00:31: best +0.0008 within (mean-history), +0.0003 on the production Rocchio scorer, bar +0.001; RESULTS W6] Duplicate-click down-weighting in the user context

- **Mechanism.** The production context counts every logged click: `get_ft_log` does `A.sum_duplicates()`, and sphfit's
  q_e is the mean of logged clicks. So an item clicked k times gets weight k. 19% of logged clicks before C4 belong to
  (u, i) pairs clicked more than once (9.6% of pairs). Under MNL with a small repeat bonus (γ ≈ 0.3), the k-th click on
  the same item adds almost no new taste direction, so heavy repeaters' profiles collapse onto a few items.
- **Evidence (fe_7, Rocchio on the C4 SVD init from `r7_prep` Vn).** Weights k^0.5 vs k:
  - within-event AUC on non-repeat candidates: +0.00055 (14 dims), +0.0006 (8 dims);
  - global: +0.0004 / +0.00035;
  - k^0 lands between the two. The sign is the same in both bases. This is a weak-vector proxy (within about 0.75).
- **Test (cheap).** Run sphfit at VAL_DAY=4, K14, with context weights k^0.5: `A.data **= 0.5` in `get_ft_log`, and the
  same weights in q_e. Compare the sphere scorer's within-event AUC with production's 0.7942.
- **Pass:** ≥ +0.001 within. Then carry the flag in the next family rebuild; it needs no gate of its own.
  Otherwise DEAD.

Killed this round (fresh-eyes):
- **W7 [DEAD, fe_1] Within-event position / file-order channel.** CTR is flat across the 10 file positions.
- **W8 [DEAD, fe_1] Hidden events in histories.** No orphan history clicks in train or eval, and no eval history reaches
  past the cutoff. There are no unseen clicks to recover.
- **W9 [DEAD, fe_2] Repeat bonus only on the visible 20-click window.** Candidates whose earlier click has fallen out of
  the window are 123 rows (0.03%). The arm is −0.00008.
- **W10 [DEAD, fe_2] (u, i) impression fatigue.** Columns: prior impressions, prior non-clicked impressions, shown in
  the last slate, hours since last shown. Result +0.00003.
- **W11 [DEAD, fe_2] User × time-bucket has-click propensity.** −0.00009.
- **W12 [DEAD, fe_2] Session carry-over.** Columns: has-click of the last pre-C event and the gap since it. −0.00011.
- **W13 [DEAD, fe_4] Separable blend.** Each family's event mass log Σp and log-share are weighted separately: −0.00006
  vs the rank blend. A log-linear LR stack is −0.00007.
- **W14 [DEAD as a new item, fe_5] Exposure × taste interaction and slate group crowding over the blend.** Raw exposure
  columns +0.00016, crowding +0.00016 (3/4 quarters), explicit z0 × exposure products +0.00000. The +0.00016 is exposure
  left in the r6_rg blend, most likely because rglgb has none. It prices round 7's "our exposure columns inside rglgb"
  step at about +0.0002.
- **W15 [DEAD, fe_8] Slate competition on the blend itself.** The blend's own in-event rank, others' logsumexp and gap
  give +0.00004. Each family's in-event rank and share give +0.00011 (3/4 quarters). Both below the bar.
- **W16 [DEAD by evidence, fe_6] TARGETS=all own-history mismatch.** 64% of target events are non-first, and 83% of
  those carry 2.35 post-c clicks in their own history that an eval row never has. Repeat flags flip on 0.37% of target
  rows (1.7% of positives). Round 8's non-first ×0.5 weight (+0.00002) already shows the mismatch costs nothing, and
  truncating would add label noise on the flips. This is distinct from W5.
- **W17 [DEAD, fe_9 proxy] K_SVD should grow at 7 days of labels.** In the SVD-Rocchio proxy the best K is 32 / 16 / 16
  at day 2 / 4 / 6. There is no upward drift with data.
- **W18 [DEAD, fe_10] Heterogeneous repeat propensity (per-user / per-item γ).** Split-half reliability of user
  repeat CTR is 0.163, against 0.556 for non-repeat CTR, with a cross-correlation of 0.127. So repeat CTR is overall
  propensity plus noise. The residual is +0.00001.
- **W19 [DEAD, fe_11 mini fit] Leave-item-out (vs leave-event-out) user context in the sphere item fit.** Within
  non-repeat: 0.72816 vs 0.72810 after 8 epochs. Caveat: this is a proxy fit, not the production one.
- **W20 [DEAD] New-user cohort recalibration.** Eval has 2.7% new users vs val's 6.0%; empty-history events are 1.3% vs
  1.2%. The fe_2 arms carried n_events and found nothing, and Q10/Q41 already cover the reweighting.
- **Not proposed: posterior predictive integration over user taste.** Under a vMF posterior, E[exp(β u·v)] is monotone
  in μ·v, so it can't change within-event rank. The cross-event part is what the GBDT already learns from counts, and
  Q25 is DEAD.

**Verdict.** No cheap hypothesis reaches +0.0005, and none looks like +0.001. The only open item from this round is W6,
a rider. The data has no leak or side channel. Everything mapped in §1 is already in the blend, and every residual
probe is inside ±0.0002. The remaining headroom is the quality of the taste and item estimates (+0.01 effective cos is
about +0.003). That is the territory of the owned routes: lineages, Q49, Q50, and round 7's rglgb rinse, which W14
prices at about +0.0002.
