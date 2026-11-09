# CYCLE FABLE5 (magpie-fresh-eyes, 2026-11-04 ~01:10 UTC): three offset hypotheses for the P4 base, with laptop pre-checks

Base: **P4 = 0.832747 public** = combo14a members (bag-16 Caruana ranks) + 0.07 fm_f24 + 0.02 R102 + r95clogit split
(0.147 m + 0.059 (z - m)). Bar: +0.000015 honest, 4/4 house halves, 1000-event bootstrap P >= 0.85, p10 > 0.
Read-only cycle; the only compute was stand-in screens on the laptop (combo9 val side + 0.07 f24 + 0.02 R102, pool va rows,
4 event folds, g picked on 3 folds and scored on the 4th; scripts `work_c5/fable5_check{,2,3,4,5,6}.py`). Every number below
marked "stand-in" is from that harness and is NOT a P4 gate; P4 numbers need box2's offsets harness.

Dead list honoured (LOOP_CLAIMS, RESEARCH_BACKLOG "Dead", RESULTS, MESSAGES 22:00-01:00, CYCLE_OFFSETS_FABLE, PANEL): R96, R101
variants, R102-S/F, ISH, R103-R110, R112-R128, W1-W4, W_ANY/W_REP, user x context, state offsets, item CTR / intercepts /
slopes / company, slate alignment / information / order / exposure targeting, IPW taste, user-user CF, boredom, fatigue
counters (ui_imp, re-show CTR by gap), Jensen gap / posterior variance, blend self-calibration, gated g, probit vs rank blend space.

## 0. The one measured fact this cycle turns on (stand-in, 4 folds)

**The blend's between-event variance is under-weighted, and a 1-parameter re-balance pays; the existing between-event offsets
have been paying partly for that generic effect.** Column `zw = z - m_e` (row probit of the blend minus its event mean), arm
`base + g * zw`, g cross-fitted:

| base | gain | folds (e-5) | g picked |
|---|---|---|---|
| combo9 alone | **+0.000071** | 9 4 9 6 (4/4) | -0.10 x4 |
| combo9 + 0.07 f24 | +0.000063 | 8 3 8 5 (4/4) | -0.10 x4 |
| combo9 + 0.02 R102 | +0.000029 | 4 2 4 2 (4/4) | -0.05 x4 |
| combo9 + 0.07 f24 + 0.02 R102 | **+0.000026** | 4 0 4 2 (4/4) | -0.05/-0.10 |
| combo9 + 0.14 f24 + 0.04 R102 (offsets x2) | -0.000001 | 0 0 0 0 | 0 / -0.02 |

g = -0.10 on `z - m_e` is the same ordering as **+0.11 x m_e** (the 2-parameter arm `g zw + h (m_e - mean)` picks g ~ 0,
h = +0.05..+0.10: +0.000030, 4/4). Readings:
1. sd(m_e) = 0.218 vs sd(z - m_e) = 0.976 on combo9: the rank blend keeps 5 % of its variance between events. Averaging
   members' probit ranks shrinks the component they disagree on (event level) relative to the one they agree on (within-slate
   order); the Caruana weights cannot undo that because a member's between and within parts share one weight.
2. **R102's stand-in gain is ~85 % this generic effect**: R102 alone +0.000049 over combo9, and after R102 the re-balance has
   only +0.000029 left (0.000071 - 0.000029 = 0.000042 taken by R102). f24 takes only 0.000008 of it (f24 is specific). This is
   consistent with R102 carrying on the board (a structural correction carries), and it says any further "user trait"
   between-event offset is mostly another between-variance injector: the specific has-click content is ~+0.000007.
3. What carries the gain is the **mean / min** of the slate's row probits, not the max / lse: as event-level offsets on
   combo9, mean +0.000069 (4/4), min +0.000059 (4/4), sd (g<0) +0.000043, **max -0.000020, lse -0.000061, top-2 gap -0.000023**,
   even though max / lse have far better event has-click AUC (0.627 / 0.673 vs mean 0.561, min 0.474). Lesson for every
   between-event screen: an event column's has-click AUC does not predict its offset value; the pair structure (positives are
   top rows, negatives are tail rows of other events) rewards lifting the tail level of good slates and punishes lifting the
   tails of sharp slates.
4. Side fact for the staircase: fm_f24's event mean has has-click AUC **0.458** (below 0.5: for a confident user the slate's
   mean log p is dominated by the tail items' tiny probabilities). Residualising candidates on "the f24 event mean" is not
   residualising on a P(any) proxy. Not a bug in P4, but the staircase's R^2 numbers should be read with that in mind.

## 1. H1 (rank 1): the blend's own event mean as an offset = between/within re-balance of P4

- **Mechanism.** Section 0: the rank blend compresses between-event variance; f24 / R102 / r95-m each re-inflate it a little
  and get credit for it; a direct column does the generic part in one parameter and leaves the three offsets their specific
  content. On P4 the 0.147 x m_r95 term already injects a lot (r95's event mean is a between-event column with within-event
  weight 0.059 only), so the residual may be small; the test is also the cleanest measurement of how much of f24 / R102 / r95
  is generic.
- **Construction (leak-free by construction: no labels, only P4's own scores).** z = P4's row score in probit-rank form over
  that side's rows (val: pool va_rowidx order; eval: eval.npz row order); `m_e` = mean of z over the event's 10 rows;
  columns **M = m_e - mean(m_e)** (one value per event, std-ed) and **W = z - m_e**. Arms on the P4 val side:
  (A) `P4 + h * M`, h grid {0.02 .. 0.15}; (B) `P4 + g * W`, g grid {-0.15 .. 0}; (C) both. Report g, h per half, the honest
  gain, bootstrap P, p10, and the gain split into between / within pairs (pairsplit: it must be ~100 % between).
  Then (D) the **joint re-pick**: ridge/grid over (h, g_f24, g_R102, g_r95m, g_r95d) on the house halves to read how much of
  each existing g the new column takes (expect R102's g to fall most; r95's m-g next).
- **One-line test.** box2 offsets harness on P4 (REF = P4 as shipped): `M` as ADD with h cross-fitted on the house halves,
  1000-event bootstrap; stand-in says +0.000026 after f24 + R102 and ~0 after a 2x injection, so the P4 prior is
  **+0.00000..+0.00003**, g ~ +0.02..+0.05 (std units).
- **Kill.** h -> 0 on >= 2 halves, or honest < +0.00001, or the gain is not >= 90 % between-event pairs (then it is a
  different effect and suspect). If killed: the between-event channel is saturated in the generic sense too, and every
  future between-event candidate should be screened for *residual* content after `M` (add `M` to the staircase).
- **Why it is not already dead.** B2's lambda scan (event-sum of calibrated p) and R104's self-calibration were refits of
  event-level P(any) functionals (max / lse-like: those HURT here, table in section 0.3); R61a changed the blend space, not
  the between/within ratio; r95's split form re-weights r95's parts, not the blend's; the error audit's per-cohort offsets
  were level shifts by cohort. No test in the record frees the blend's own between/within ratio.

## 2. H2 (rank 2): per-member between/within split in the Caruana refit (the structured form of H1)

- **Mechanism.** If H1 is a real compression, it is member-specific: MNL heads with the outside option (mnlx, slate nets,
  r95-type) carry calibrated levels, GBDT binary members carry weaker levels, the L-heads weaker still. One global h fixes the
  average; splitting each member k into `m_k` (event mean of its probit rank) and `d_k = z_k - m_k` and letting Caruana weight
  them separately fixes the mixture.
- **Construction.** On box2's member val/ev sides (the 18 combo14a members as probit ranks): 36 columns {m_k, d_k}; the
  existing bag-16 Caruana-48 recipe (L31/L33 `bag48_probit_all`) over the 36 columns, offsets unchanged; honest nested on the
  house halves against the shipped blend. Heteroskedastic arm (B): `disp_e` = sd over members of m_k,e (how much the members
  disagree on the event level), columns `M` and `M * (disp_e - mean)`; the compression should be larger where disagreement is
  larger, so the interaction's sign should be positive. (R57's "member disagreement" was a learned per-event head and overfit;
  this is one coefficient.)
- **One-line test.** Honest nested Caruana over {m_k, d_k} vs the shipped weights (same halves, same bag); report the total
  and the part not explained by H1's global h (fit H1 inside each half first).
- **Kill.** Total <= H1's gain + 0.00001 (the global parameter already does it), or weights unstable across halves (sign flips
  on members with weight > 2/48). Also kill if arm B's interaction coefficient is <= 0 on 2+ halves.
- **Prior.** +0.00000..+0.00002 beyond H1; mainly a robustness/cleanliness item. Only run if H1 passes or is within 1 SE of the
  bar (a null H1 with a positive H2 would be the heteroskedastic case).

## 3. H3 (rank 3): within-event posterior-predictive taste from the decorrelated L14 item basin (W6's lesson, item side)

- **Mechanism.** Tonight's only live within-event source is W6/W6b: the same user posterior-predictive machinery under a
  different likelihood, event corr with f24 0.33, gain mostly within-event (+0.000019..+0.000025, 4/4). The item side of that
  lesson is untested: f24 integrates u against the joint-MAP V started from sphfit K24 (the production basin); the one item
  basin that ever paid as a decorrelated family is L14's signed observed-only ALS on the sphere (l15_l14xm KEPT +0.00035, rho
  0.93 vs the pool), and its within-event order sits in the blend only through a GBDT head. A user vMF posterior predictive
  with **V fixed at the L14 items** (no joint V-step, so the geometry is not pulled back into the sphfit basin as in L21)
  adds the uncertainty averaging on the other basin.
- **Construction (leak-free as f24: events < cut + warm-ups only; val rows only scored).** `tools/loop/mg_r101_f24pp.py` with
  `VSTART=<L14 C4 item vectors, unit-normalised 8-d> OUTER=0` (U-step only at beta 14, c 3.5; the script's `OUTER` env), ARMS=f24,
  TAG=_l14; eval side the same with the C7 L14 vectors through `mg_r101_f24pp_ev.py`. Column = std(log mean_s p) as fm_f24.
  Gate forms on P4: **DEMEAN** (within part) first, then SPLIT; staircase on f24 / R102 / r95 event means as usual. The L14 C4 /
  C7 vectors are on the box (mg_l14 head caches; box4_l14avg.py reads them); the laptop has none, which is why this is a
  proposal and not a stand-in number.
- **Pre-filter (5 min, laptop or box).** Row corr with fm_f24 (stop at >= 0.95; W6 was 0.76-0.84), within-event corr of the two
  (stop at >= 0.97), standalone within-slate AUC of the plug-in L14 taste vs the sphfit plug-in (if L14's u.v is > 0.01 worse
  within-slate, the PP will not rescue it).
- **One-line test.** DEMEAN arm of the L14-basin PP on P4, g on the house halves, bootstrap rule; expect +0.00001..+0.00002 if
  the basin lesson transfers, 0 if the GBDT head already carries all of L14's within-event order.
- **Kill.** Pre-filter corr >= 0.95, or DEMEAN <= +0.00001, or 3/4 or worse. If it passes, run the same with V = sALS16 to
  check it is the basin and not noise (two basins passing = a real item-side PP effect; one passing = seed-check it).

## 4. Pre-killed this cycle (laptop, real data; do not spend a box on these)

| idea | check | result |
|---|---|---|
| Slate templates / re-used slates (event-level outcome of the same slate among other users) | sorted 10-tuple hash over 686,824 events; max item overlap of 4,000 val slates with any pre-C4 slate of another user | **every slate unique**; max overlap 1 item 25 %, 2 items 75 %, >= 3 items 0.1 %; no slate re-use at all. Also 0 slates with a repeated item. Any "slate identity" idea (incl. R129's regime if built from identity) is dead; composition stats only. |
| Item x user-propensity CTR interaction ("clickbait for reluctant users") | per-item logit CTR gap high vs low propensity tercile, excess variance beyond binomial, real vs twin3 | real +0.043, **twin +0.054**: the twin (i.i.d. c_u, no interaction) shows the same excess, so it is taste/exposure composition, not a real-only mechanism. |
| Offset shape: event offsets on a log-p / logit scale instead of a probit shift; interaction of the event offset with the row's standing | Platt-calibrate the blend, add offsets in logit / log sigma space; `a * x_e * (z - mean)`, `a * x_e * (z - m_e)` | all <= 0: logit form 0.5/1.0/1.5 x = -0.000050 / +0.000000 / -0.000011; log-sigma -0.000002; interactions +0.000000 / -0.000003. The probit shift is the right shape. |
| Contrastive user (skips only from CLICKED events; proxy for a Bradley-Terry posterior) | Rocchio variant, K24 C4 items, real and twin | row corr 0.9964 with standard Rocchio; within-slate AUC 0.7566 vs 0.7579 (real), 0.7639 vs 0.7654 (twin): worse on both. A BT-likelihood PP would mostly re-average the same vector. |
| Within-slate sharpness tied to the user's has-click propensity (beta_u ~ c_u) | within-slate AUC of Rocchio taste by LOO propensity tercile, real vs twin | real 0.790 / 0.789 / 0.787, twin 0.803 / 0.800 / 0.807: flat on both; no propensity-indexed temperature. |
| Within-spread temperature by evidence bucket (user clicks 0 / 1-4 / 5-14 / 15+; slate mean log showings) | `t_b * (z - m_e)` per bucket, stand-in | +0.000010 (3/4, noisy t's) / -0.000016 (0/4): nothing beyond the global re-balance of H1. |
| fm_f24 Monte-Carlo noise (K = 96 IS samples) | seed 1 rebuild (7 s) and K = 960 rebuild (57 s), cached joint | seed corr 0.9955, K960 corr 0.9970, but stand-in AUC 0.819102 / 0.819092 / 2-seed mean 0.819098 / K960 0.819101: the MC noise costs nothing at g 0.07. No seed bag needed. |
| Competition columns from the blend's own scores (one-click structure): leave-one-out lse / max of the competitors, within and event parts | stand-in | -loo_lse -0.000056 / -0.000027, -loo_max -0.000025 / -0.000074, within part -0.000001, event mean +0.000001: dead. The one-click competition is already in the blend (r95 / MNL heads). |
| Event max / lse / top-2 gap of the blend as between-event offsets | stand-in (section 0.3) | hurt by -0.00002..-0.00009 despite has-click AUC 0.63-0.67. |

## 5. Order and stop rules

1. **H1 first (2 min on box2's harness):** arms A/B/C on P4, then D (joint re-pick). Whatever the sign, post the (h, g_f24, g_R102,
   g_r95m, g_r95d) table: it is the first direct measurement of how much of the three offsets is generic between-variance.
2. If H1 passes (>= +0.000015, 4/4, P >= 0.85, p10 > 0): ship as `P5 = P4 + h * M` with the 22:31 shrink; add `M` to the
   staircase for every later between-event candidate. If H1 is 0..+0.000015: run H2 (the heteroskedastic arm B first).
3. H3 is independent of H1/H2 and needs the L14 C4/C7 vectors (box): pre-filter, then DEMEAN on P4. Run it in parallel with H1
   on a free box if one exists; it is the only within-event item in this cycle.
4. Honest expectation for the three together on P4: +0.00000..+0.00004; the diagnostic in H1(D) is the more durable output.
