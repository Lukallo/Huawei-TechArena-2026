# LEVER round 2: running list (4 Nov, started 12:45 UTC, hand-in 19:30 UTC)

**Base = P5** (`data/r8/box2_PROBE_P5_va.npy`, val 0.81935). A lever counts only if it passes BOTH legs:
- **val leg:** P5 base, pool `va_rowidx` order, cut C4 = 1737676800.
- **d6 leg:** columns rebuilt at C6 = 1737849600 on `box5_d6_rows` (351,380 rows, 35,138 events, box-results-3).
  No P5/P7 day-6 file exists on box-results-3 or box-candidates, so I built a **local day-6 base**
  (`data/r8/d6/lev2_d6base.npy`, AUC 0.83936): equal-weight mean of probit(rank) of the 15 R171 C6 members on
  box-results-3 (rgxg6, i2c_r18gb1, rglgb, rggen, k24g6, 3x mnlx, r95clogit, r18_k20g6, r18j40dk16s4, j26k20a,
  j26k24r18gs4, mnlx_g6k20s23, r84s4; mean pairwise corr 0.968), standardised, plus P5's offsets at their shipped g:
  0.07 z(f24 C6, magpie frame) + 0.02 z(R102 C6) + 0.034 z(W6b d6, wolf). Corr with box5_d6_base 0.989.
  Builder: scratchpad `lev2/mkbase6.py`.

Gate (both legs, same code, scratchpad `lev2/g2.py`, log `lev2/gates.log`): rider = `probit(rank(base)) + w*z(col)`,
family = `(1-w) probit-rank(base) + w probit-rank(col)`; w by grid (+-0.0025..0.25 log grid, then refined) on 3
training event folds, scored on the 4th; 4 folds x seeds {7, 11} = 8 deltas per leg.
**Pass = val >= 7/8 positive AND d6 mean positive.**
Harness check: Fable L1 = va +7.26e-5 7/8 (w 0.024), d6 (box4_L1_d6) +4.53e-5 6/8 (w 0.019).

## Tests

| # | Hypothesis | Column(s) | val (e-5, folds) | d6 | Verdict |
|---|---|---|---|---|---|
| 1 | Item-only evidence columns (vincent: item-only interactions travel between periods) | `i_lctr`, `i_limp`, `i_trend24/48`, `i_limp24/48`, `i_age`, `i_since_lc`, `i_lctr_W`, `i_limp_W`, `limp_x_ctr_W` (scratchpad `lev2/itemcols.py`) | best limp_x_ctr_W +1.80 (5/8, w +); i_limp24 +0.82 (4/8); rest -0.7..+0.6 | i_limp +1.6 (7/8) but **w < 0** (val w > 0); limp_x_ctr_W -0.14 | DEAD: every item-evidence column flips sign between the legs (P5 under-uses popularity on val, the day-6 blend over-uses it), so there is no transferable item offset here |
| 2 | Member: hashed-ID logistic regression (item, user, user x g20, item x tb, item x dt, user x tb, g20 x tb; fit on rows < cut), a different learner and feature view | `m1_lr` C 0.1 (`lev2/m1_lr.py`) | rider +0.32 (6/8), family +0.43 (6/8); alone 0.552, Spearman with P5 0.07 | rider -0.96 (4/8), family 0 | DEAD: too weak alone (0.55) to be a member; ID memorisation adds nothing over P5 |
| 3 | Member: LightGBM on a target-encoding / ID-cross view with no embeddings (delay, item imp/CTR/24h/tb/dt lifts, g20 x tb, user CTR / any-rate / x tb, user x group lift, user-item impressions, in-history count and age, recency-weighted history group share, slate-relative versions); frames = users' first events after the 3 previous day cuts | `m3_te` (`lev2/tefeat.py`, `lev2/m3_te.py`) | alone **0.606** (d6 0.619), Spearman with P5 0.18; rider -0.23 (6/8), family -0.41 (4/8) | -0.70 (1/8) | DEAD: without taste embeddings the signal is tiny (best single feature in-history count 0.55); a member needs embeddings (the other discoverer's LightGCN lane covers that) |
| 4 | Delay calibration: is P5 mis-levelled by hours since the cut? (eval delay p90 70 h vs val 46 h) | `delay`, `log1p(delay)`, `delay >= 24h` as event offsets | -0.60 (1/8), -0.25 (5/8), -0.68 (3/8) | +0.13, +0.08 | DEAD: P5's event mean rises with delay (-0.07 at 0-6 h to +0.11 at 48-80 h, probit) while the any-click rate is flat (0.62-0.64), but the rise is earned by composition: no delay offset helps |
| 5 | Diagnostic: does a rider's gain decay with delay (vincent's J6 finding)? | L1, J6-n16 on P5 by delay bucket | L1 [0,6) +1.8, [6,12) +12.3, [12,24) +9.5, [24,48) +0.2, [48,80) +22.0; J6 +6.7, -3.0, +4.2, +1.9, -0.6 | L1 [0,6) -9.0, [6,12) +10.5, [12,24) +9.1; J6 -4.9, +1.4, +4.6 | too noisy per bucket to read a slope (1-4/4 folds per cell) |
| 6 | Diagnostic: day type. Eval is 97 % weekday rows (users come back Mon/Tue), d6 is 100 % Sunday, val is 73 % Friday. Do the public losers win only on weekend rows? | B176, P10 (J6 .025), L1, L22 increments on val by day type | weekday / weekend: B176 +19.2 / +16.3; J6 +2.6 / +1.5; L1 +8.6 / +6.6; L22 +4.8 / +0.5 | - | NO: every increment is at least as good on weekday rows, so day type does not explain the val -> public losses. Note for gate design: the d6 leg is an all-Sunday leg |
| 7 | Re-gate of fleet columns that have both val and d6 files (box-results-3) on this 3-leg harness (d6 base v1 for this batch) | box1c gA singles + gA5comp, box1 gA i_limp x i_ctr, R153 anti10, vincent agevi / slateattlf / slatesim | **gA5comp +11.0 (8/8)**, taste_r25 x i_lclk +4.5 (7/8), slatesim +2.9 (7/8), gA2_T3 +2.2 (7/8), lastclk^2 +2.0 (7/8), anti10 +1.7 (5/8), i_limp x i_ctr +1.5 (6/8), agevi +1.2 (6/8) | gA5comp **-0.6 (3/8)** [v3 base: -0.84, 0/8], r25 x i_lclk -0.3, slatesim -1.2 (0/8), gA2_T3 -0.35, lastclk^2 -0.8 (1/8), anti10 +0.4, i_limp x i_ctr +0.0 (7/8), agevi +1.2 (7/8, w < 0) | the d6 leg separates the val-only B176 pieces (gA5comp, slate substitution, gA2_T3) from the ones that hold. Consistent with the board: B176 / the riders file lost on public. Nothing here passes both legs at a useful size |
| 8 | Day-type lift (eval is 97 % weekday scored by members trained on Fri/Sat/Sun frames; d6 is Sunday scored by Thu/Fri/Sat frames, the mirror case): g20 x day type, g20 x tb x day type, item x day type, labels < cut | `dtlift_{va,d6}.npz` (`lev2/dtlift.py`) | not testable: no weekend labels before C4 (val column is 0 on weekend rows) | g_x_dt **+2.77 (6/8)** w +0.016 [v2: +2.44, 5/8]; gtb_x_dt +0.30; i_x_dt -0.65 (0/8) | sub-bar and val-untestable. On eval the column is the weekday lift, which is small by construction (5/7 of labels are weekdays). Not a candidate |
| 9 | Are P5's offsets right at C6? Gate each offset component again on the d6 base (negative w = the base over-applies it) | R102, f24, W6b, r95 at C6 | - | **R102 +3.95 (7/8) at w -0.018** (removes almost all of its 0.02); f24 -0.1; W6b -2.0 (0/8); r95 +6.8 (7/8, w +0.15) | R102 is redundant at C6 (box5 saw the same on its single-family base). Same direction as test 6b below (user click-rate columns want w < 0 on d6). r95 result led to base v2 |
| 10 | Target-encoding view columns as single riders (from test 3's features; this batch on d6 base v1) | 22 columns: user any-click rate, user CTR, user x tb, user x group lift, user-item impressions, in-history, group shares, item x tb / dt, g20 x tb, ... | g_x_tb (= an L1 rebuild) +5.8 (7/8); all others -1.4..+0.5 | g_x_tb +1.9 (6/8); **u_anyrate +5.9 (8/8) and u_lctr +5.9 (7/8), both w < 0**; ug_lift +1.5 (6/8) but val 0/8 | DEAD as riders. Finding: on d6 the blend over-applies the user's own click propensity (u_anyrate on d6 base v3 +7.9 8/8 w -0.022; on box5's single-family d6 base +2.4 7/8 w -0.014), while on val it is calibrated (-0.3, 4/8). See test 13 |
| 11 | Better d6 base. v2 = v1 + P5's r95 terms (0.147 m + 0.059 (z - m)); **v3** = member weights by NNLS of probit-rank(P5_va) on probit-rank of the 14 members that exist at C6, using their val twins in `box3_r170_X_c4.npy` (R^2 0.9965, fitted AUC 0.81891 vs P5 0.81935; weights r18j40dk16s4 .25, i2c .15, rgxg6 .13, j26k24 .12, r84s4 .09, rggen .09, r18_k20g6 .08, j26k20a .05, k24g6 .03, rglgb .02, mnlx 0), plus the same offsets. AUC v1 0.83936, v2 0.83937, **v3 0.83948** | `data/r8/d6/lev2_d6base_v3.npy` (`lev2/mkbase6v3.py`) | - | on v3: L1 +4.76 (6/8), J6 +1.78 (6/8), gA5comp -0.84 (0/8) | **all tests from here use v3**. Harness reads the public record correctly so far: the B176 pieces fail d6, J6 is weak on d6 |
| 12 | Item group / item x user activity (#events < cut, 6 buckets) lift, labels < cut, activity of a labelled row = the user's #events before that row (eval's activity mix sits between val and d6) | `g_x_act_K300`, `g_x_act_K1000`, `i_x_act` (`lev2/actlift.py`) | +0.10 (4/8), +0.07 (4/8), -0.48 (4/8) | -0.97 (0/8), -1.00 (0/8), -1.70 (2/8) | DEAD |
| 13 | P5's R102 offset (user has-click prior, g 0.02) at C6: halve it (fixed g -0.01 on z(R102), no fitting) | `box3_r102_va` / `magpie_frame_c6_r102` | **-0.37 (3/8)**, vaW -0.44 (3/8) | **+4.83 (8/8)**; fitted w -0.018 gives +3.95 (7/8) | not a pass (a removal cannot be >= 7/8 positive on the val it was fitted on), but the cost on val is a third of a fold sd and d6 wants R102 gone. Listed under BOX JOB as a probe idea, not a HANDOFF |
| 14 | **L22 seg20** (user segment x item group lift; 20 k-means segments of each user's impression group mix, NMF-KL G20 item groups on impressions < cut + target slates, labels < cut, K 300), built with the same code (`lev2/l22.py`, = `scripts_r8/l22.py` + d6 mode) for all three periods; my eval rebuild reproduces the shipped `fable_L22_seg20_ev_poolorder.npy` byte for byte (b9ec8944) | val `data/fable_L22_seg20_va.npy` (1d422800), d6 `data/r8/d6/lev2_L22_seg20_d6.npy` (7d61f87f) | **+3.06 (7/8)** w +0.0166; vaW +2.90 (6/8); given L1 +3.20 (7/8) | **+14.63 (8/8)** w +0.031; given L1 +14.60 (8/8) | **PASSES both legs.** L1 given L22: val +7.34 (7/8), d6 +4.59 (6/8): the two are additive. Caveats: (a) seed noise: NMF / k-means seeds 1-3 give val +1.66 (6/8), +2.30 (5/8), +0.92 (5/8), d6 +11.9 (7/8), +12.5 (7/8), +16.2 (8/8), so seed 0's 7/8 on val is partly luck while d6 holds for every seed; (b) base dependence: on box5's single-family d6 base it is +0.26 (4/8), on the best single C6 member +0.40 (4/8), and on my blend without rggen / rglgb it is -0.02. It fills a gap that the rg members plus P5's f24 / W6b offsets leave (with offsets: +12.0 for f24, +9.1 for W6b), and that gap grows from C4 to C6. P5 carries both (rggen 0.09 of the NNLS fit), so the d6 base v3 is the right proxy for P5 |
| 15 | L22 bag of seeds 0-3 (mean of z) | `lev2_L22bag4_{va,d6}.npy` | +2.58 (6/8), vaW +1.99 (5/8) | **+16.55 (8/8)** w +0.032 | same signal with the seed noise averaged out; val 6/8 misses the 7/8 bar by one fold. Eval seeds 1-3 are building in case the coordinator prefers the bag |
| 16 | L22 construction variants (seed 0): 10 / 40 segments, segments from click group mix (labelled clicks + visible history clicks < cut) instead of impressions; per-activity table of seed 0 | `lev2_L22_s0_k{10,40}`, `lev2_L22_s0_k20_clk` | k10 +1.32 (5/8); **k40 +4.66 (6/8)**; clk +1.43 (5/8) | k10 +14.6 (8/8); **k40 +16.0 (8/8)**; clk +8.0 (7/8) | impression-based segments beat click-based ones (the exposure policy's user model is the signal). By activity (#events < cut), seed 0 at w 0.0166: val [0,2) +1.3, [2,5) +1.6, [5,8) +6.2, [8,13) +2.2, [13,21) +15.3, 21+ -7.2; d6 -2.3, +13.7, +6.3, +11.0, +11.7, **21+ +20.9 (4/4)**. Gains sit in heavier users, and eval's heavy share (21+: 17 %) is close to d6's (20 %), not val's (7 %) |
| 17 | L22 refined to item level: segment x item lift shrunk (K 50) to the segment x group rate | `lev2_L22_seg20_{va,d6}_i.npy` | -0.59 (3/8) | -1.27 (3/8) | DEAD: the signal is at group level only |
| 18 | Segment x item popularity decile / CTR decile lift (L22's segments, items by pre-cut impressions or CTR instead of NMF group) | `lev2_segx_k20` pop, ctr | +0.31 (5/8), +0.03 (4/8) | -0.06, +0.09 | DEAD: it is the content group, not popularity, that segments prefer |
| 19 | L22 with 80 segments (seed 0) | `lev2_L22_s0_k80` | +3.88 (6/8) | **+16.96 (8/8)** | same family, plateau from 40 segments up |
| 20 | Segment x group x tb residual (L22 x L1 three-way, relative to the product of the two shrunk rates) | `lev2_L22tb_{va,d6}` (`lev2/l22tb.py`) | -0.06 (4/8) | +0.09 (7/8) | DEAD: L1 and L22 do not interact |
| 21 | L22 k40 with k-means seeds 1, 2 | `lev2_L22_s{1,2}_k40` | +1.33 (6/8), +0.87 (4/8) | +13.6 (7/8), +10.2 (6/8) | k40 seed 0's +4.66 on val was a good draw too |
| 22 | **L22B30**: bag of 30 L22 columns (NMF seeds 0-2 x k-means seeds 0-4 x 20 / 40 segments), mean of z; mean pairwise corr 0.79 val / 0.81 d6 / 0.85 eval | `data/r8/d6/lev2_L22B30_{va,d6,ev}.npy` (`lev2/l22bag.py`) | **+3.08 (6/8)** w +0.0175, folds [-0.4 5.5 7.0 2.4 -7.7 1.1 8.1 6.6]; vaW +2.59 (5/8) | **+16.51 (7/8)** w +0.034 | the construction-noise-free L22. Same val mean as seed 0 (folds [3.3 2.9 5.6 0.8 -1.8 0.7 6.0 6.8]); one fold is far negative, so 6/8 |

## HANDOFF

### H1. L22 seg20 rider on P5 (passes both legs)
- **What:** user segment x item group lift (Fable round 2's L22, construction unchanged). Labels strictly < cut; NMF groups
  and k-means segments use impressions < cut plus the target rows' own slates (label-free).
- **Files (pool order):** val `data/fable_L22_seg20_va.npy` (md5 1d422800, pool `va_rowidx` order); eval
  `data/fable_L22_seg20_ev_poolorder.npy` (md5 b9ec8944, pool `ev_rowid` order; built with labels < 1737936000; my
  rebuild today reproduces it byte for byte); d6 `data/r8/d6/lev2_L22_seg20_d6.npy` (md5 7d61f87f, `box5_d6_rows` order,
  labels < C6). All three from the same code in the same environment.
- **Numbers:** val over P5 **+0.0000306, 7/8**, w +0.0166 (activity-weighted val +0.0000290, 6/8); d6 over the P5-weighted
  day-6 blend (v3) **+0.0001463, 8/8**, w +0.031. Given L1 it is unchanged (val +3.20 7/8, d6 +14.60 8/8), and L1 given L22
  is unchanged too (val +7.34 7/8, d6 +4.59 6/8).
- **Build:** `score = probit(rank(P5)) + 0.0166 * (L22 - mean_va) / sd_va` with mean_va -0.03125, sd_va 0.28635 applied to
  both sides (the raw eval column has mean -0.0355, sd 0.2891, so per-side z gives almost the same result). The d6 fit
  says 0.031; I would not go above 0.0166 on a val-fitted base.
- **Scripts:** `scripts_r8/lev2/l22.py` (mode va | d6 | ev; = `scripts_r8/l22.py` plus a d6 mode), gate `scripts_r8/lev2/g2.py`,
  d6 base `scripts_r8/lev2/mkbase6v3.py`.
- **Risks (read before using):** (1) this column was in the riders file (B176 + L1 + L22), which lost on public; my d6 leg
  fails the B176 pieces (gA5comp -0.84 0/8, slatesim, gA2_T3), not L22. (2) Seed noise: other k-means seeds read val
  +0.9..+2.3 (4-6/8), so the true val gain is nearer +0.00002 than +0.00003, while d6 is +0.00010..+0.00016 for every seed.
  (3) Base dependence: on single-family d6 bases it is ~0. Its value comes from the gap that P5's rg members (rggen 0.09)
  plus the f24 / W6b offsets leave, and that gap is 5x larger at C6 than at C4. Eval's user-activity mix is close to
  d6's (users with 21+ prior events: val 7 %, eval 17 %, d6 20 %), and the d6 gain sits in exactly those users.
- **Alternative:** `lev2_L22B30_{va,ev}` (md5 743adf6e / b56c36cf; d6 f7c23ff0): the 30-column bag, val +3.08 (6/8), d6
  +16.51 (7/8), w +0.0175 on its z (val sd 0.887; use (x / 0.887) as z on both sides). It removes the seed lottery but
  misses the 7/8 val bar by one fold.

## BOX JOB: R102 at half weight (short; probably already covered)
On d6, halving P5's R102 offset (fixed g -0.01 on z(R102)) reads +4.83e-5 (8/8); on val it costs -0.37e-5 (3/8). The
fleet's R175 already tested removing / half-weighting R102 and found it dead on val, and offsets have not carried to
public, so I am not proposing a probe. Record only: user click-propensity terms (R102, u_anyrate) want w < 0 at C6.
