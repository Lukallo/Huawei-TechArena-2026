# Fresh eyes, round 1 (outside expert, 4 Nov)

Work dir for scripts and columns: `fe/` (untracked). Quick screening gate `fe/qgate.py` = same protocol as
`r8_gate.py` (4 event folds x 2 seeds, w by grid on training folds) with a coarser w grid (21 rider / 13 family points).
All numbers are on the VAL_DAY=4 split against `box2_PROBE_P5_va.npy` (AUC 0.81935) unless stated.

## My model of the generator (formed before reading any team notes)

Built from the data only:

| Observation | Number | Reading |
|---|---|---|
| Row order inside an event | CTR 0.0625-0.0632 at all 10 positions | no position effect |
| P(event has a click) | 0.629; flat over tb (0.627-0.632), dt, day, hour | no context effect on the outside option |
| User any-click rate on days 0-3 predicts days 4-6 | event AUC 0.619 | user-specific outside utility |
| Slate contains 0/1/2/3 items from the user's history | P(any) 0.61/0.72/0.78/0.84 | outside option competes with slate utility: MNL with an outside good, not "coin then choose" |
| Candidate already in history | CTR 0.29 vs 0.057; 12% of clicks are repeats | repeat consumption |
| Slate overlap between consecutive events of one user | 0.036 items vs 0.003 random | slates mildly personalised |
| Slate candidates vs popularity-sampled items, similarity to user history centroid | AUC 0.535 | the logging policy is only weakly taste-targeted |
| Item CTR (pre-cutoff) | standalone 0.527; true item sd ~0.013 vs binomial 0.016 | small item bias |
| Item x time-bucket, item x day-type, item trend over days | gate +0.000000 / -0.000014 | no item-context effect |
| Click-matrix spectrum (deg-normalised SVD) | 9 near-equal values 0.534-0.543, then decay to the 0.45 noise floor by ~25 dims; null 0.43 | ~10 equal-weight directions plus weaker ones: low-dim taste space |
| Similarity of candidate to history click at lag 1 vs lag 20 | within AUC 0.625 vs 0.626 | no taste drift inside the 20-click window |
| Same time-bucket history clicks vs other-bucket (equal counts) | 0.669 vs 0.665; same dt 0.671 vs 0.669 | at most a tiny context-dependent taste |
| Centroid vs max / log-mean-exp kernel over history items | centroid 0.720 > lme5 0.717 > max 0.685 | single taste vector per user, not multi-interest |

So: utility(u, i) = kappa * <u, v_i> + small item bias + repeat bonus; choice = MNL over 10 candidates + a
user-specific outside option; stationary user vectors; no position or context effects. That is a sphere/MNL model,
which matches what the base already looks like (well calibrated in every segment below).

## Per-segment residuals of P5 (val, isotonic-calibrated mean p vs mean y)

P5 is calibrated in every segment I checked (|y - p| < 0.002 except tiny bins), so linear riders on segment
features cannot gain. AUC inside the segment is where it is weak:

| Segment | rows | AUC |
|---|---|---|
| history length 0 (no clicks ever) | ~4% of events | **0.583** |
| history length 0-3 | 45k | 0.729 |
| history 19-20 | 187k | 0.846 |
| no pre-cutoff event (new user) | 2,860 events | 0.750 |
| first post-cutoff event on day 5-6 (infrequent users; weekend) | 128k | 0.800 vs 0.826 on day 4 |
| candidate item with 0-6 pre-cutoff clicks | 45k | 0.762 vs 0.845 for 51+ |
| last click > 116 h ago | 59k | 0.776 |
| time bucket 3 vs 0 | | 0.809 vs 0.830 |

Event level: P5's event AUC for "any click" (sum of exp score) is 0.672; within clicked events P5 puts the click
first 39.7% of the time, within-event AUC 0.807.

## Tests (gate = mean delta AUC, positive folds of 8, median w, standalone AUC)

| # | Hypothesis | Column | Gate |
|---|---|---|---|
| 1 | user outside-option rate not fully used | logit shrunk any-click rate, k=1/5 | -0.000005 / -0.000004, 0/8 |
| 2 | repeat impressions | count of earlier impressions of the item to the user | -0.000007, 0/8 |
| 3 | shown-before-never-clicked | flag (CTR 0.092 vs 0.060) | (r8_gate, see CANDIDATES) ~0 |
| 4 | impression-SVD taste (slates as taste evidence) | sim to user's impression centroid / slate centroid / history centroid in impression space | +0.000000 / -0.000019 / -0.000020 |
| 5 | item x context CTR | tb, dt | -0.000014 / +0.000000 |
| 6 | item trend | last-day item CTR vs earlier | +0.000000 |
| 7 | nested-logit cannibalisation | similarity-weighted share of competitors (click-SVD16) | **+0.000033, 6/8, w -0.015** (sign as predicted, small) |
| 7b | same, SVD32 / max similarity | | +0.000006 5/8; -0.000017 |
| 8 | stacked LightGBM on 24 first-order features + base as init score | | OOF AUC 0.8176 vs 0.8194 (overfits; nothing left in first-order features) |
| 9 | multi-interest kernel | max / lme over history sims | all <= 0 |
| 10 | state dependence of the outside option | previous event clicked / decayed last 5 | +0.000000 / -0.000015 |

| 11 | exposure-based item embedding (mean taste of users an item was shown to) | cos with click embedding 0.146 vs null 0.014 (the logging policy is taste-aware), but sim(user, exposure emb) gate -0.000010 |
| 12 | transductive exposure: item counts in the val slates, ratio to pre-cutoff; last-day exposure ratio | +0.000000 / -0.000006; catalogue is static (49,996 of 50,000 items seen on day 0) |
| 13 | event-level any-click model (LGBM on 17 event features incl. base lse) recombined as share x P(any) | event OOF AUC 0.6712 vs base lse 0.6723; family gate +0.000010 4/8 |
| 14 | P5 dispersion vs evidence: probit(rank(P5)) x z(log nprev / log item clicks / log histlen) | single +0.000018..0.000030, 6-7/8; mean of three: **+0.000046 8/8 on d4** but **-0.000005 4/8 (box5_d6_base) / -0.000003 3/8 (lev2_d6base) on d6** -> P5-specific under-dispersion, not generator signal. Fails the two-period rule. |
| 15 | user predictability (mean clicked percentile under click-SVD affinity, split-half r=0.28) x deviation | -0.000003 |
| 16 | user repeat propensity (split-half r=0.13) on history items | +0.000000 |
| 17 | item item-transition counts at lag 1/2/5/10 from last click (lag-1 self-repeat 3.5% vs lag-10 0.8%) | <= 0 |
| 18 | item-kNN co-click (raw / cosine / hits) to history | +0.000000 (w = 0 in all folds) |
| 19 | history span, clicks per day, clicks-per-day / events-per-day | <= 0 |
| 20 | calibration of P5 on prior rejections (shown before, not clicked, split by "other item clicked" vs "no click") | y 0.098 / 0.083 vs p 0.096 / 0.085: calibrated |
| 21 | context-dependent taste, paired test (same-tb vs other-tb history clicks, 3 each, 3 seeds) | tb diff +0.0015/+0.0026/+0.0000 (se 0.0022); dt -0.0010/+0.0005/-0.0012 -> none |
| 22 | user mainstreamness (mean log-pop of clicked items, split-half r=0.56) x item log-pop | +0.000000 (w = 0) |
| 23 | nested-logit rider (#7) rebuilt on d6 | d4 +0.000033 6/8; **d6 -0.000010 3/8 (lev2_d6base), -0.000011 3/8 (box5_d6_base)** -> fails |
| 24 | hidden events: history clicks inside the train window without a matching train click | 0 of 431,080 -> train holds every event |
| 25 | P(any) vs delay from cutoff to the user's first event (cut at day 1, 2) | flat 0.627-0.648; activity and propensity independent |
| 26 | row order inside an event as hidden recommender rank | CTR/base/popularity flat over position -> random order |
| 27 | satiation: last-click similarity vs time since last click | no decay pattern (0.645 at 1-6 h, 0.625 at >24 h) |
| 28 | taste drift via span of the 20-click history (histlen 20 only) | base within-AUC 0.846 / 0.835 / 0.829 for span <7 / 7-14 / 14-28 d; but lag-1 vs lag-20 equal, so this is user type (frequent clickers are sharper), and urate x deviation gave 0 |
| 29 | exposure embedding restricted to cold items (<=3/6/10 clicks) | 0 in every case; non-click-exposure embedding is anti-predictive (0.48), i.e. it is the MNL negative the base already uses |
| 30 | shape of logging-policy targeting | uniform small shift of the similarity distribution (~0.14 extra targeted slots per slate), no targeted tail |

Two-tower MNL of my own (fe/tt.py): memorises (holdout loss rises from epoch 1, 2.042 -> 2.047 -> 2.200, vs 2.11 for a
no-information model). Not pursued: the team's MNL family covers this and I would not beat it in the time left.

Eval vs val coverage: eval first events reach 7 days past the cutoff (90th pct 2.9 d, max 7.0 d) while val can only see
3 days, so ~10% of eval users (the least active, shortest histories) have no val analogue. P(any) does not depend on the
delay (#25), so this is a weighting shift, not a calibration risk.
| 31 | item-level persistence of P5 residuals (split-half over val events) | r = 0.004 / 0.010 / 0.013 (se 0.005): at most a trace of item-level error |
| 32 | unusual-hour events (log prob of this hour under the user's own hour profile; entropy x deviation) | +0.000000 all three |
| 33 | **one-click budget: P5's calibrated probabilities over-fill strong events** | see below |

### H33: event probability-mass cap (the base does not enforce "at most one click")

The data rule is at most one click per event. P5 scores candidates one by one, so its isotonic-calibrated
probabilities can add up to more than one click:

| event sum of calibrated p | events | clicks per event | sum p |
|---|---|---|---|
| < 0.5 | 9,721 | 0.410 | 0.413 |
| 0.5-0.8 | 31,837 | 0.655 | 0.649 |
| 0.8-1.0 | 6,274 | **0.834** | **0.858** |
| >= 1.0 | 77 | 0.922 | 1.032 |

Also by own score x strength of the other nine: top-3% rows with strong competitors are over-predicted
(e.g. top-3% rows in events with two such rows: y 0.337 vs p 0.358; alone: 0.407 vs 0.407).

Column: S_e = sum of the event's 10 isotonic-calibrated base probabilities (isotonic cross-fitted on two random
event halves), col = -max(S_e - T, 0), constant within the event. It only moves events against each other.

Rider gate (probit(rank(base)) + w z(col), fine grid -0.06..0.03):

| T | d4, P5 | d6, lev2_d6base | d6, box5_d6_base |
|---|---|---|---|
| 0.60 | +0.000024, 7/8 | +0.000047, 8/8 | +0.000089, 8/8 |
| 0.70 | +0.000030, 7/8 | +0.000051, 8/8 | +0.000096, 8/8 |
| 0.75 | +0.000026, 6/8 | +0.000058, 8/8 | +0.000098, 8/8 |

Holds on both periods and both d6 bases. Smooth MNL-style forms do worse: -log(1 + sum odds) is
-0.000024 (d4) / +0.000059 (d6 lev2) and -log S is ~0, so the error sits only in the top tail of event mass.

Official `r8_gate.py` (61-point grid) on the T = 0.7 column:
- over P5: **+0.000030, 6/8, w~0.015** (`FE_evmass_P5`);
- over the shipped B176 + L1 + L22 blend (`data/r8_b176_riders_va.npy`): **+0.000025, 6/8, w~0.015** (`FE_evmass_on_b176riders`).

Variants (qgate fine grid, d4 P5 / d6 lev2):
- -relu(S-0.7) x (1-share): +0.000032 7/8 / +0.000052 8/8;
- -relu(S-0.7) x [row is not the event's top]: +0.000038 7/8 / +0.000050 7/8;
- -relu(S-0.7) x share: +0.000005 / +0.000020;
- -relu(S - max p - 0.4): +0.000017 8/8 / +0.000019 7/8;
- nonparametric log(isotonic E[clicks | S] / S): -0.000015 5/8 (too noisy);
- full MNL renormalisation, -log(1 + sum odds): -0.000010 2/8 / +0.000054 7/8 / box5 +0.000102 7/8.

So the shrink belongs to the non-top rows of over-full events, and only the top tail of S matters.

Where the over-fill comes from (events with S >= 0.8, calibrated per column, clicks minus S):

| column | gap |
|---|---|
| va_rglgb (binary LightGBM) | -0.058 |
| va_lsfx24g / va_tsfx16g / 20g / 24g / w14g (binary) | -0.044 .. -0.052 |
| va_mnlx_* (MNL, softmax over the slate) | -0.015 .. -0.021 |
| P5 blend | -0.031 |

The binary-objective families never see the one-click budget; the MNL ones mostly do. The same cap rider on a
single component: rglgb **+0.000108 8/8**, tsfx24g +0.000066 7/8. The blend absorbs part of it. (I expected capping
each binary component before blending to beat capping the blend; the d6 demo under BOX JOB says it does not.)

Over-fill by history length (S >= 0.8): -0.048 (hist 0-4), -0.042 (5-9), -0.023 (10-19), -0.030 (20). Heavy users
are also under-filled at S 0.6-0.7 (+0.022), i.e. their true clicks-vs-S curve is concave. The rider gains in
heavy-history events (+0.000063 inside hist >= 10) and loses a little inside hist < 10 (-0.000041), because there
the S 0.7-0.8 band is under-filled (+0.015 for hist 0-4).

Component capping vs blend capping (equal-weight probit blend of the 11 pool columns, w = 0.025 fixed a priori on
binary columns, 0 on mnlx): raw blend 0.816754; cap on the blend +0.000019 6/8; caps on the components
0.816783 (+0.000029, in-sample), after which a blend-level cap adds -0.000010 0/8 (fully absorbed).

### H33 cap-only version (superseded by `## HANDOFF (final)` at the end)

**Candidate: H33 event probability-mass cap rider** (one-click budget). Passes on both periods.

Files (float32; rider column, same value on the 10 rows of an event):

| file | rows / order | built on |
|---|---|---|
| `fe/evmass_P5_va.npy` | 479,090, `va_rowidx` order | P5 val, isotonic cross-fitted on two val event halves |
| `fe/evmass_b176r_va.npy` | 479,090, `va_rowidx` order | `data/r8_b176_riders_va.npy` (shipped blend) |
| `fe/evmass_b176r_ev.npy` | 529,390, `ev_rowid` order | isotonic fit on all val (b176r val -> y_va), applied to `data/r8_b176_riders_ev_poolorder.npy` |
| `fe/evmass_lev2_d6.npy` | 351,380, `data/r8/d6/box5_d6_rows.npy` order | `data/r8/d6/lev2_d6base.npy`, isotonic cross-fitted on d6 |

Script: `fe/evmass.py` (modes `val`, `eval`, `d6`; T = 0.7). It needs only the base scores, the event ids and the
labels of the period the base is scored on, so it rebuilds at any VAL_DAY: for VAL_DAY=6 run
`python fe/evmass.py d6 <d6 base> <out>`. The column is base-specific: rebuild it on whatever blend it rides on,
with that blend's own val file for the isotonic map (`eval` mode). Apply as
`probit(rank(base)) + w * z(col)` with w ~ +0.015..0.02 (the column is <= 0, so high-mass events go down).

Gate numbers:

| base | gate | delta | folds | w |
|---|---|---|---|---|
| P5 (d4) | r8_gate rider | +0.000030 | 6/8 | 0.015 |
| P5 (d4) | qgate, fine grid | +0.000030 | 7/8 | 0.018 |
| B176 + L1 + L22 (d4) | r8_gate rider | +0.000025 | 6/8 | 0.015 |
| lev2_d6base (d6) | qgate, fine grid | +0.000051 | 8/8 | 0.0195 |
| box5_d6_base (d6) | qgate, fine grid | +0.000096 | 8/8 | 0.027 |

Single binary components gain more from the cap (+0.000108 rglgb, +0.000066 tsfx24g; MNL families -0.000004), but
capping components before an AUC-greedy blend did not beat capping the blend (see BOX JOB, low priority).

## BOX JOB: per-component one-click cap before the blend (LOW PRIORITY after the d6 demo below)
- For every binary-objective family column F in the blend pool (val, d6 and eval files): isotonic-calibrate F on its
  own labels (cross-fitted on two event halves for val/d6; fit on val for eval), S_e = event sum,
  F' = probit(rank(F)) + w_F * z(-max(S_e - 0.7, 0)), w_F by grid on training folds of the same r8 protocol.
- Rebuild the blend (same recipe as P5/B176) from the F' columns; MNL families unchanged.
- Gate: new blend vs P5 (family mode) at VAL_DAY=4 and 6; also check that a blend-level cap on top adds ~0.
- Memory: under 2 GB per family; CPU minutes per family.
- Local d6 demo (`fe/blend_d6.py`): Caruana selection (20 steps) over 15 d6 component files, 4 folds x 2 seeds.
  Raw blend 0.839493; components capped first: -0.000003 (6/8); cap on the blend: +0.000009 (6/8). With an
  AUC-greedy blend over these files the cap is nearly absorbed (the greedy picks MNL mass for free), and capping
  the components first does not help. So the riders on the team's actual blends (+0.00002..+0.00009) are the
  deliverable; this box job is only worth running if the production recipe differs a lot from Caruana selection.

## Against LOOP_CLAIMS (read only after H33 was found)

- Closest prior work: F4 "pool-level between-event recombination" (scale optimum g = 1.0, P(any) residuals
  -0.00000) and B2 "between-event audit ... lambda, cohort, S_e AUC all FAIL; between-event at optimum". Both look
  at the event level with linear forms (a scale on the between-event part, residuals of P(any), the AUC of S_e).
  H33 is a one-sided, saturating correction that only touches the top third of events by mass; any linear or
  log form washes out (my own -log S and -log(1 + sum odds) are ~0 or negative on d4). So I think it was tried in a
  form that could not see it, not tried wrongly in detail.
- B17 "MNL objective in the K24 exposure family: every mix worse than binary" fits the picture: the binary objective
  ranks better within the event, but it leaves the one-click budget unenforced. Keep the binary families and cap
  them afterwards, rather than switching their objective.
- Already covered by the team, and I agree with their verdicts: repeat propensity (B13), exposure embeddings (Q35,
  B11/B12), multi-interest (R6), item transitions (R13), satiation/boredom (R15), user x context lifts (C9, R105),
  per-user has-click offset (R102, kept; my user-rate rider is 0 on top of it), warm-up weighting (R123).
- Not in the claims list and dead here: nested-logit cannibalisation (#7/#23, fails d6), P5 dispersion by evidence
  (#14, fails d6), unusual-hour events (#32), history-span click rate (#19).

H33 follow-ups:
- official r8_gate over B176 alone (`data/dl_b176/box3_B176_va.npy`): +0.000020 6/8, w~0.015. Column
  `fe/evmass_B176_va.npy`. (No B176 eval column: `box3_B176_ev.npy` is on another scale, see below.)
- cap only in events with history >= 10: d4 +0.000036 6/8, d6 lev2 +0.000042 7/8, d6 box5 +0.000081 8/8; only in
  history < 10: -0.000002 0/8 / +0.000002 3/8. All the gain sits in heavy-history events in both periods, but
  restricting the cap does not beat the plain version on d6, so I keep it unrestricted.
- model-based form of the same fix: move the base's event mass to an MNL component's mass,
  col = log S_mnlx - log S_base (mnlx_tsf_k20 on d4, box3_mnlx_g6s01 on d6): d4 +0.000035 6/8, d6 lev2 +0.000024
  7/8; one-sided min(S_mnlx - S_base, 0): +0.000020 7/8 / +0.000024 7/8. Same signal, independent route.

### HANDOFF update: two-column H33 (cap + MNL mass)

Second column `fe/mnlmass.py`: col2 = log S_mnlx - log S_base (pool `mnlx_tsf_k20_seed0` on val/eval;
`data/r8/d6/box3_mnlx_g6s01_d6_va.npy` on d6). Rider with both columns,
probit(rank(base)) + w1 z(cap) + w2 z(col2), (w1, w2) by grid on training folds (`fe/gate2col.py`):

| base | delta | folds + | per-fold delta (1e-6) | typical (w1, w2) |
|---|---|---|---|---|
| P5 (d4) | **+0.000049** | 7/8 | 49, -7, 56, 84, 46, 3, 78, 85 | (0.015, 0.010) |
| B176 + L1 + L22 (d4) | +0.000041 | 6/8 | 40, -12, 33, 94, 54, -29, 73, 72 | (0.015, 0.010-0.015) |
| B176 (d4) | +0.000027 | 6/8 | 25, -43, 36, 77, 41, -34, 75, 41 | (0.010-0.015, 0.010) |
| lev2_d6base (d6) | **+0.000060** | 8/8 | 103, 29, 61, 50, 11, 73, 97, 52 | (0.015-0.020, 0.010) |

Files:
- columns: `fe/evmass_{P5,b176r,B176}_va.npy`, `fe/evmass_b176r_ev.npy`, `fe/evmass_lev2_d6.npy`;
  `fe/mnlmass_{P5,b176r,B176}_va.npy`, `fe/mnlmass_b176r_ev.npy`, `fe/mnlmass_lev2_d6.npy`.
- ready scores on the shipped blend (w1 = 0.015, w2 = 0.010 fixed): `fe/h33_b176r_va.npy` (va_rowidx order, val AUC
  0.819719 vs 0.819664 in-sample) and `fe/h33_b176r_ev.npy` (ev_rowid order, Spearman 0.99979 with the shipped eval
  scores). `fe/apply_h33.py` builds these for any base.
- eval builds rank-probit both the val and eval base first (`prk` in the scripts): `box3_B176_ev.npy` is on a [0,1]
  rank scale while its val file is probit, and a raw isotonic transfer silently caps nothing. I removed the two
  B176 eval columns I had built before noticing this.
- d6 rebuild: `python fe/evmass.py d6 <d6 base> out` and `python fe/mnlmass.py d6 <d6 base> <d6 mnlx> out`.

Cap rider (T = 0.7) on single d6 components (qgate, grid up to w = 0.05):
box1_j6n16_d6 (AUC 0.7946) **+0.001536 8/8** (w at the grid edge), box1_rgxg6_d6 (LightGBM, 0.8361) **+0.000198 8/8**,
box3_i2c_r18gb1_g6s4_d6 (0.8366) +0.000095 8/8. With d4 rglgb +0.000108 and tsfx24g +0.000066, every binary
family gains 1e-4 or more on its own, against +0.00003..0.00006 on the finished blend (but see the d6 blend demo under BOX JOB).
After H33 the event-level residual by history length (-0.0075 light / +0.0063 heavy terciles) does not turn into AUC:
log1p(histlen / warm-up clicks / all clicks) riders on the H33 score are -0.000001..+0.000002.
- two-column H33 on the newest d6 base `lev2_d6base_v3` (AUC 0.83948): **+0.000087, 8/8** (per fold 145, 52, 114,
  33, 43, 95, 71, 142 x 1e-6), weights (0.015-0.02, 0.01-0.02). Columns `fe/evmass_lev2v3_d6.npy`, `fe/mnlmass_lev2v3_d6.npy`.

### HANDOFF update 2: col2 averaged over four MNL families (final choice)

`fe/mnlmass4.py`: col2 = mean over {mnlx_lsf_k24, mnlx_tsf_k16, mnlx_tsf_k20, mnlx_warm_k12} of log S_mnl - log S_base
(d6: box3_mnlx_g6s01, box4_mnlx_g6s23s4, box5_mnlx_g6s01_k16, box6_mnlx_g6k20s23). Two-column gate (`fe/gate2col.py`):

| base | cap + single mnlx | cap + 4-MNL mean |
|---|---|---|
| P5 (d4) | +0.000049 7/8 | **+0.000049 8/8** (37, 0, 54, 90, 46, 6, 61, 96) |
| B176 + L1 + L22 (d4) | +0.000041 6/8 | +0.000040 6/8 |
| B176 (d4) | +0.000027 6/8 | +0.000029 6/8 |
| lev2_d6base (d6) | +0.000060 8/8 | **+0.000067 8/8** |
| lev2_d6base_v3 (d6) | +0.000087 8/8 | **+0.000095 8/8** (149, 79, 127, 41, 52, 82, 95, 139) |

Final files on the shipped blend (w1 = 0.015 cap, w2 = 0.010 col2): `fe/h33m4_b176r_va.npy` (va_rowidx order) and
`fe/h33m4_b176r_ev.npy` (ev_rowid order); columns `fe/mnlmass4_{P5,b176r,B176}_va.npy`, `fe/mnlmass4_b176r_ev.npy`,
`fe/mnlmass4_{lev2,lev2v3}_d6.npy`. Note the d4 fold spread: two of eight folds are ~-0.00002 on the B176 bases.

More H33-adjacent tests (d4 P5):
- within-event share swap toward MNL, log share_mnl4 - log share_base: -0.000013 0/8. Only the event mass is wrong,
  the binary families rank better inside the event (agrees with B17).
- log(user has-click rate) - log S_base (k = 3 / 10): -0.000005 / -0.000009 (R102 already in the base).
- cross-fitted LightGBM event correction (offset logit S_base; S_mnl4, top-3 p, histlen, nprev, urate, warm clicks,
  gap, hour, repeats): +0.000019 8/8, below the two hand-made columns (+0.000049). Not kept.

**Strict gate (`fe/gate_strict.py`)**: the isotonic maps for the base and the four MNL families are refit on the
training folds inside every fold (no label of a test-fold event touches its own columns), then (w1, w2) by grid:

| base | cap only | cap + 4-MNL mass | per-fold, 2-col (1e-6) |
|---|---|---|---|
| P5 (d4) | +0.000026 6/8 | **+0.000040 6/8** | 22, -24, 61, 88, 43, -4, 62, 73 |
| B176 + L1 + L22 (d4) | +0.000023 6/8 | +0.000035 6/8 | 7, -14, 35, 101, 32, -33, 65, 88 |
| lev2_d6base (d6) | +0.000045 8/8 | +0.000042 8/8 | 78, 38, 42, 47, 12, 4, 87, 30 |
| lev2_d6base_v3 (d6) | +0.000064 8/8 | **+0.000081 8/8** | 117, 58, 99, 68, 58, 63, 83, 98 |

These are the numbers to quote. Expected board effect: roughly +0.00003..+0.00008.

## HANDOFF (final)

**H33: one-click budget riders.** The base scores candidates one at a time, so in events with several strong
candidates its calibrated probabilities add up to more than the single click an event can have (top ventile of
event mass: 0.862 clicks vs 0.913 predicted). The binary-objective families cause it (rglgb -0.058, tsfx/lsfx
-0.044..-0.052 at S >= 0.8); the MNL families barely do (-0.015..-0.021).

Two per-event columns, used as riders on the final blend:
1. cap: `-max(S_base - 0.7, 0)`, S_base = event sum of isotonic-calibrated base probabilities (`fe/evmass.py`);
2. MNL mass: `mean_k log S_mnl_k - log S_base` over the four MNL families (`fe/mnlmass4.py`).

Score: `probit(rank(base)) + 0.015 z(cap) + 0.010 z(mnl mass)` (`fe/apply_h33.py`).

Strict gate (isotonic maps refit inside each training fold; `fe/gate_strict.py`):
P5 d4 **+0.000040 6/8**; B176 + L1 + L22 d4 +0.000035 6/8; lev2_d6base d6 +0.000042 8/8; lev2_d6base_v3 d6
**+0.000081 8/8**. Cap alone: +0.000026 / +0.000023 / +0.000045 / +0.000064. The official `r8_gate.py` on the cap
column alone: P5 +0.000030 6/8, B176 + L1 + L22 +0.000025 6/8, B176 +0.000020 6/8.

Files (float32):
- val, `va_rowidx` order (479,090): `fe/evmass_P5_va.npy`, `fe/mnlmass4_P5_va.npy`; on the shipped blend
  `fe/evmass_b176r_va.npy`, `fe/mnlmass4_b176r_va.npy`, combined score `fe/h33m4_b176r_va.npy`.
- eval, `ev_rowid` order (529,390), built on `data/r8_b176_riders_ev_poolorder.npy` with isotonic maps fit on val:
  `fe/evmass_b176r_ev.npy`, `fe/mnlmass4_b176r_ev.npy`, combined score `fe/h33m4_b176r_ev.npy` (Spearman 0.99979
  with the shipped eval scores; 34.9% of eval rows sit in capped events vs 33.9% on val).
- d6, `data/r8/d6/box5_d6_rows.npy` order (351,380): `fe/evmass_lev2_d6.npy`, `fe/mnlmass4_lev2_d6.npy`,
  `fe/evmass_lev2v3_d6.npy`, `fe/mnlmass4_lev2v3_d6.npy`.

Rebuild for any blend and either period (needs only the blend's val + eval files and the MNL columns; run from
the repo root with `PYTHONPATH=fe`):
```
python fe/evmass.py   val  BLEND_VA.npy OUT_cap_va.npy
python fe/evmass.py   eval BLEND_VA.npy BLEND_EV.npy OUT_cap_ev.npy
python fe/mnlmass4.py val  BLEND_VA.npy OUT_mnl_va.npy
python fe/mnlmass4.py eval BLEND_VA.npy BLEND_EV.npy OUT_mnl_ev.npy
python fe/evmass.py   d6   BLEND_D6.npy OUT_cap_d6.npy          # VAL_DAY=6
python fe/mnlmass4.py d6   BLEND_D6.npy OUT_mnl_d6.npy
python fe/gate_strict.py va BLEND_VA.npy ;  python fe/gate_strict.py d6 BLEND_D6.npy
python fe/apply_h33.py BLEND_EV.npy OUT_cap_ev.npy OUT_mnl_ev.npy OUT_score_ev.npy
```
Caveats: the columns are blend-specific (rebuild on the blend you ship); the eval scripts rank-probit both val and eval
blend files first because some eval files come on another scale; two of eight d4 folds are slightly negative on the
B176 bases; on an AUC-greedy (Caruana) blend of 15 d6 components the cap adds only +0.000009, so a blend recipe that
leans on MNL families already gets part of this.
One more eval caveat: the eval isotonic map works by quantile (both files are rank-probit). Eval holds more light,
infrequent users than val, so a given eval quantile is a slightly weaker row than the same val quantile and eval S is
probably a little over-stated (34.9% of eval rows capped vs 33.9% on val). That means slightly too much capping on
eval; at w = 0.015 the cost is small, but if the team has eval blend scores on a fixed (non-rank) scale, use those.

## Resume at 17:13 UTC (after the coordinator's box result)

Box result relayed by the coordinator: H33 as a rider on P5 got val +0.000012 (P 0.776, fail) and d6 +0.000149. The
per-component version is on the box. New bar: about +150e-6 of signal on val that P5 does not already have.

| # | Hypothesis | Result |
|---|---|---|
| 34 | the user's P5 residual at their d4 val event (clicks - S) carries over to their d6 event | lev2_d6base_v3 +0.000031 8/8, lev2_d6base +0.000028 8/8, **w negative**: users who clicked more than predicted at d4 are over-predicted at d6, so the d6 base over-reacts to the latest event. That is a shrinkage issue (the team's per-user beta line, R146-R162). It cannot be built for eval without base predictions on each user's last pre-cutoff event, and it is far below the bar. |
| 35 | team train-row predictions for a per-user surprise history | `data/final_Rtr.npy` / `c2_Rtr.npy` hold row indices and labels only, with no scores, so this was not built. |

Bottom line against the +150e-6 bar: none of my 35 hypotheses gets near it on val. H33 is a real but small
calibration fix (strict gate +0.00004 d4 / +0.00008 d6; the box saw +0.000012 / +0.000149). Everything I tested on
the generator side (context, drift, multi-interest, nesting, exposure, item trends, slates, timing) is either already
in P5 or fails on the second period.
