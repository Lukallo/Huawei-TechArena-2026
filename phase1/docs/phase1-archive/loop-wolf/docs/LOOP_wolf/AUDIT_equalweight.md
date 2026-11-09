# Equal-weight audit (Wolf discoverer round 2, 4 Nov 2026, read-only)

Question (Marsellus, "compositional" hypothesis): where does the stack combine two kinds of observation with EQUAL weight,
and which of those weights is untested? Ranked by expected effect x cheapness. Two facts shape the ranking:
- Only two estimator paths are LIVE (not absorbed by the rank blend): the **F24 user posterior-predictive offset** (joint-MAP b14
  MNL, `/home/user/work/wf_f24pp.py` = magpie's `tools/loop/mg_r101_f24pp.py`, ev side `mg_r101_f24pp_ev.py`) and the **W6**
  logistic PP candidate (`diag/wolf_logitpp.py`, alive on screen). Every item-vector / user-vector weight change that reaches
  production through a MEMBER was absorbed (R10: +0.0005..0.0008 per family, 0 over the combo; "every R25 variant ties combo13").
- Sizes before C4 (train.npz): 392,831 events, 247,219 clicked (62.9 %), 145,612 no-click (37.1 %); **repeat clicks 29,984 =
  12.1 % of in-window clicks** (clicked item in the event's own history); **warm-up clicks 577,679 = 70.0 % of all pre-C4 clicks**
  (median 10 per user); median 5 events per user.

Quick check run in this audit (< 2 min, `diag/wolf_screen.py GRID=neg ARMS=MEAN,DEMEAN` on `fm_f24_va.npy`, P4 base):
**F24's single g = 0.07 for its between-event and within-event parts is already optimal: MEAN g -> 0 (honest -0.0000086),
DEMEAN +0.0000011 (g 0.01, P 0.64, p10 < 0). Split-g for F24 = DEAD.** (`/home/user/work/audit/f24_split_screen.log`)

## Ranked checklist (untested weights first)

### 1. F24 posterior: has-click term vs conditional-choice term of each event (equal weight = one log-likelihood)
- (a) `/home/user/work/wf_f24pp.py:109-110` (= `cdev/tools/loop/mg_r101_f24pp.py:116-117`, `docs/LOOP_feinmaster/diag/fm_d7_bayes.py:96-97`,
  `fm_f24_ev.py:92-93`): `lle = sum_j y_j z_j + 1[no click] c - logsumexp([z, c])`, summed per user with weight 1 per event.
- (b) Each event's term decomposes exactly as `log P(any|u) + 1[click] log P(j | any, u)`. The has-click part depends on the
  constant outside option c = 3.5 (misspecified: W0 found per-user has-click is not a trait, R53/H4 found real has-click
  far from the twin's); the conditional-choice part is robust to c. No-click events (37 % of events) contribute ONLY the
  has-click part. Both parts carry weight 1 today; R101(b) integrated c_u (dead) but never tempered this part.
- (c) Scan `W_ANY in {0, 0.5, 1 (prod), 1.5}` multiplying `log P(any|u)` (or `log P(none|u)`) inside `lle`, conditional part at 1;
  sub-case `W_NC` on no-click events only. Metric: wolf_screen ADD on P4 as a SWAP (base = P4 - 0.07 fm_f24, screen the new
  column) and as an ADD on P4 (= residual over f24). Also print held-out within-slate AUC and event has-click Brier of p.
- (d) Changes the F24 offset (val + eval via `mg_r101_f24pp_ev.py` with the same switch). Cost: val ~7 min per arm with the
  cached joint MAP (`/home/user/work/r10/joint_b14.npz`; predictive alone was 8 s of the 424 s log), eval ~15 min (C7 joint refit
  cached after the first run). 2 GB class. **Cheapest live lever in the stack.**

### 2. F24 posterior (and joint MAP): repeat clicks counted as taste at full weight (12.1 % of in-window clicks)
- (a) Same lines as 1 (`wf_f24pp.py:109`), plus the V/U steps `fm_a2_joint.py:59,69` (no repeat term anywhere in the F24 model);
  compare `cdev/sphfit.py:99` (`+ gam * rep`, gamma fitted 0.17..0.55) and pipeline `postF` (gamma 0.167).
- (b) Under the DGP a repeat click is partly the repeat bonus gamma, not taste; F24 attributes it 100 % to u (and V). R32 tested
  the repeat weight only in R18 features / sALS dedup (W = 1 optimal there); never in the F24 likelihood.
- (c) Build `rep_e` for pre-C4 clicked events (padded history == clicked item, vectorised, 30 s); scan `W_REP in {0, 0.5, 1}` on
  those events' terms in `lle`; optional arm: `+ GAMMA * rep` in z (posterior AND predictive, gamma 0.3) so repeat candidates
  get the bonus in the denominator too. Metric as in 1 (SWAP / ADD screen; within-slate AUC on non-repeat clicked events as a
  purity check).
- (d) F24 offset; same cost as 1 (+ 30 s). Cheap.

### 3. W6 (live candidate): warm-up clicks as Bernoulli positives at weight 1 with NO negatives
- (a) `docs/LOOP_wolf/diag/wolf_logitpp.py:32` `AU = cat(ru, wu); AY = cat(ry, ones(len(wu)))`, `:37` Lipschitz over all rows;
  posterior weights use the same rows.
- (b) 70 % of all clicks are warm-ups; they enter as positives without their 9 unseen companions = the "click-only pull" that R10
  fixed in sphfit (held-out 11-way NLL -0.00236 at warm weight 1.5, the biggest item-side gain found). In W6 the imbalance is
  worse: in-window rows are 6 % positive, warm-up rows 100 %.
- (c) Scan `W_WARM in {0.5, 1, 1.5}` as a row weight on the warm-up positives (gradient and IS log-lik), and the R10 analogue:
  add 9 impression-rate companions per warm-up as negative rows (`sphfit.py:71` recipe). Metric: W6 PP column on P4 (ADD, the
  current read is +0.000016..0.000019, 3-4/4) and the plug-in; held-out row NLL of the logit model on [C3, C4) rows.
- (d) W6 column (val + ev). Cost: logit joint MAP refit (4 outer x 100 FISTA iters on 4.5 M rows, ~5 min per the running job)
  + IS (~2 min); eval side same. Medium-cheap, 1.5 GB (the running W6 job: RSS 1.5 GB).

### 4. Joint MAP for F24: warm-up clicks as a linear `B u.v` term in BOTH blocks (the R10 defect, on the item side)
- (a) `fm_a2_joint.py:59` (log-lik), `:69-72` (U and V gradients `+ B * index_add(wu, V[wi])` / `(wi, U[wu])`), `:78` (S0 init);
  identical in `wf_f24pp.py:44-53`, `mg_r101_f24pp.py:44-53`, `mg_r101_f24pp_ev.py`. Weight = same beta as the exact MNL events.
- (b) Warm-up pull without a denominator (what R10 replaced by marginalised 11-way choices in sphfit). The MAP starts from the
  R10 vectors (`sphfit_c1737676800_k24_r10.npy`) but 4 outer V-steps re-impose the click-only pull (R38/R45 "walks back" pattern;
  `cos(V, V0)` printed per outer step). LWARM was scanned only in the user POSTERIOR (0.5 / 1 / 2 -> keep 1, dead), never in the
  MAP's V step.
- (c) Scan `LW_V in {0, 0.5, 1}` on the warm-up term of the V step only (U step at 1), plus the arm "V frozen at the R10 start,
  U-only MAP". Quick metric: plug-in `u.v` within-slate AUC on val clicked events + the F24 SWAP screen.
- (d) F24 offset; cost = joint refit 7 min (val) + 15 min (ev at C7, `sphfit_c{C7}_k24_lw.npy` start must exist) + predictive.
  Medium. Expected effect low-medium: R99 (F24 with R25 V) was -0.00007, i.e. V changes move F24 little, but this one is
  a different direction (less pull, not a different estimator).

### 5. sALS views of R25: warm-up clicks = in-window clicks at weight 1 (skips separately weighted)
- (a) `cdev/box/magpie_r31_sals.py:11` (k = union of warm-up and in-window click cells), `:35` (`w = [1 (clicks), WS (skips), PSW]`,
  WS 0.25 sals16 / 0.1 l1PQ, target -A = -0.3); `box/r25_build.py:17` mixes 0.65 R18g + 0.35 aligned sALS.
- (b) Warm-up clicks are 6-7 % less taste-informative at every age (osprey R7); in R18 the warm view gets its own learned mixer
  weight, in the sALS views it does not. R31 tested warm-up pseudo-SKIPS (dead), not a warm-up click weight; R19/R20 tuned WS, A.
- (c) Scan `WW in {0.5, 0.8, 1.5}` on the warm-up click cells; metric = R6 harness held-out 11-way NLL of R25' at C3 / C4 (bar
  -0.0010 as R25 used).
- (d) Reaches production only through R18/R25 members (absorbed path) and F24-with-R25 is dead -> expected ~0 on the blend even
  if NLL improves. Cheap (two sALS fits ~5 min each) but low value; run only if 1-4 are exhausted.

### 6. F24 eval column: three IS runs averaged with equal weight (K 96 / 96 / 192)
- (a) `docs/LOOP_feinmaster/diag/fm_f24_ev.py:109-112` `P = stack(run(96,.7,0), run(96,.5,2), run(192,.7,1)); lp = log(P.mean(0))`
  (val: the same three `fm_d7_bayes_pred_*_va.npy` caches, not present on this box).
- (b) The K192 run has half the MC variance; inverse-variance weights would give it ~2x. The log prints the run-to-run corr of
  log p; if it is >= 0.99 the effect is nil.
- (c) Re-average with weights (1, 1, 2) and screen; needs the per-run val caches (Nihal's machine) or a re-run of 3 x predictive
  (3 x 8 s with the cached joint MAP) in `wf_f24pp.py` with SEED/K switches.
- (d) F24 offset; cost ~0. Expected tiny; listed for completeness.

### 7. rg frames: "day" targets and "first" targets, 3 cutoffs each, concatenated at weight 1
- (a) `cdev/box/rggen_g6.py:32` `tr = [frame(score - k DAY, t, score) for t in ("day","first") for k in (3,2,1)]`; the rg LightGBM
  frames (rgxg6, 7 seeds, the largest member) use the same frame set.
- (b) "first" rows are the eval-like population, "day" rows are later events of the day; blocks k = 3,2,1 also equal.
- (c) Scan a weight 2 on "first" frames and a weight 1.5^(k) recency; metric: frame AUC + ADD/SWAP vs rgxg6 in combo13s.
- (d) rgxg6 member rebuild = 7 seeds x LightGBM on 3.6 M rows (hours). Analogues are dead (K24 family: R62 flat, first-only
  -0.00029, Q10 eval-matched +0.00003, R67 -0.00001) -> low expected effect, expensive. Do not run today.

### 8. sphfit / joint MAP: clicked events vs no-click events, each weight 1 in the 11-way softmax
- (a) `cdev/sphfit.py:100-102` (`c0` outside option, events weighted 1), `fm_a2_joint.py:59`.
- (b) c0 / c absorb the has-click level, but with a constant c the no-click events still push u and V. Item 1 is the live
  version of this on F24's user side; the item side (V) would be the joint-MAP variant with `W_NC` on no-click events in the
  V step.
- (c) Scan `W_NC_V in {0.5, 1}` in the V step; quick metric: plug-in within-slate AUC on val, then the F24 SWAP screen.
- (d) F24 offset (joint refit 7 + 15 min). Low-medium; run after 1 and 4.

## Already tested (mark as such; do not re-propose)
- **Warm-up weight, item fits:** `cdev/sphfit.py:31,135` SF_WARM_W (0.5 production K24 family; R10 umix_nc scan w 1.0 / 1.5 / 2.0,
  held-out NLL 1.73406 / **1.73363** / 1.73779 -> 1.5 best; family +0.0005..0.0008, absorbed over combo10bag4, MESSAGES 07:40-08:49);
  `softmax_ft.py:291` FT_LOGW (lineages lw0.3 / 0.6 / 1.0; k20r5lw6g is in production); `pipeline.py:728` WARM_W (pt2 issue #23, old lineage).
- **Warm-up weight, F24 posterior:** `mg_r101_f24pp.py:117` LWARM 0.5 / 1 / 2 = +0.000135 / +0.000146 / +0.000121 over combo9 -> keep 1 (dead).
- **Warm-up weight, user taste (pipeline `Qf`/`Qt`, 293-309):** osprey_warmw.py ridge solve, weight 1.0 / 0.8 / 0.6 / 0.4 -> within
  0.7929 / 0.7930 / 0.7928 / 0.7915 (flat, dead; MESSAGES 07:04). Warm-up clicks are a 6-7 % STEP less informative, no decay.
- **Repeat weight, R18 features / sALS:** R32 (W = 1 optimal; sALS cells deduped). F24 side untested -> item 2.
- **Skip weights:** sALS WS / A tuned (R19/R20); sphfit alpha learned (`sphfit.py:92`); pipeline Rocchio 0.8 n/(n+50) + PSKIP exact
  gradient (`pipeline.py:309,349,394`); R22 IPW skips dead; R31 pseudo-skips dead; R18 learns skc / skn / warm view weights.
- **Recency / old vs new events:** DECAY (`pipeline.py:270`, uniform) dead by R7 "no drift"; R62 training-block recency flat; delay
  tempering of F24 (TAU) passes val, fails public; R102 no decay best; R72 not established.
- **No-click vs clicked rows in the GBDT families:** p4 + J40c (ROWSEL delay48 / evalw) dead; TARGETS=all vs first-only (-0.00029).
- **Cold users:** R61b dead. **Blend space / member weights:** R61a, Caruana weights = tuned. **R25 mix 0.65/0.25/0.75:** R30 optimal.
- **F24 g shared between between- and within-event parts:** tested in this audit, dead (above).

## Not a weight, but a val/eval asymmetry worth one line
`fm_f24_ev.py:49-52` / `fm_a2_joint.py ev`: eval users' in-window clicks that are not labelled train clicks ("eval-new" keys) enter
the C7 joint MAP and posterior as LINEAR warm-up terms, while at val every in-window click is a full 11-way event. The ev log
prints `warm-up keys: train N + eval-new M`; if M is a large share of eval users' evidence, F24's eval semantics differ from val.
No val test exists; only a consistency check (W_ANY from item 1 would also reduce the gap, since linear terms have no has-click part).
