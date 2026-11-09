# box3 batch 1 (2 Nov 2026, 14:20-14:40 UTC): residual mining over the kept blend: NEGATIVE

**Question.** Is there any cheap raw signal (item, user, user x item counts, slate composition, timing) that the kept
blend (pool + kept.json, val 0.81802) does not already carry? This is a broad screen for "simple structure we missed"
before spending hours on mechanisms.

**Design** (`box/box3_resmine.py`, 1 min, 1.7 GB peak RAM, 46 threads). VAL_DAY=4 pool rows (479,090 rows, 47,909 first
events), the gate's 4 event folds. All features use only rows/clicks with time < C4 (1737676800) plus the scored slate.
- Base: kept blend; per training fold a logistic calibration on [probit rank, its square, gap to event max, log event
  sum], used as LightGBM `init_score`; LightGBM learns the residual only (lr 0.01, 31 leaves, min leaf 400, L2 10).
- Arm A: residual on pool-derived columns only (score, within-event rank, gap to max, event mean, event sum).
- Arm B: arm A + 36 raw columns: item impressions / clicks / shrunk CTR / no-click-event share / history clicks (all,
  warm-up only) / distinct clickers / history clicks per impression / audience c_u; user impressions / clicks / events /
  shrunk has-click rate / history clicks; user x item shown-before and clicked-before; delay since C4, time bucket,
  day type, gap since the user's last event, hours since last history click, history length, distinct history items,
  in-history count; for 4 item columns the within-slate rank, gap to slate max and slate mean; repeat and
  seen-before counts in the slate.

**Result** (global AUC, out-of-fold):

| | 150 rounds | 400 rounds |
|---|---|---|
| base (kept blend) | 0.81802 | 0.81802 |
| calibrated base (init only) | 0.81800 | 0.81800 |
| arm A (re-shape only) | 0.81778 (-0.00025) | 0.81745 (-0.00058) |
| arm B (+ raw) | 0.81791 (-0.00011) | 0.81777 (-0.00026) |

A first version that trained the GBDT from scratch on the features (no init_score) lost 0.0024 even with the pool score
as a feature, so the residual design is required. No arm beats the base at any round count, and B's edge over A is B
over-fitting less. Fold noise is about +-0.0001, so any single missing raw feature worth >= +0.0003 would have shown.

**Reading.** The kept blend already carries everything in item / user / pair counts, slate composition and timing.
This agrees with Q23 (group-level exposure columns +0.00015 at most), Q8 (recency), Q14 (sequences), box4 batch 1
(drift, context, delay) and Fable rounds 3-4 (estimation-limited). A bomb, if there is one, is not a missing column of
this kind. It would have to be a better *estimator* (more information per click) or an input we don't build at all.

**Not a candidate; no job written.**

---

# box3 batch 2: posterior-variance columns of L1 (lit scan 2, #3): NEGATIVE

`box/box3_postvar.py` (95 s, 3.5 GB). magpie's L1 fit (`mg_l1_sals.py fit()` from origin/loop-magpie, K16 A0.3 LAM3 WS0.1
SW20 svd init) at C4 reproduces the reference exactly (cos AUC 0.77435, within 0.7806). Sigma_u = G_u^-1, Sigma_i = G_i^-1;
per pool val row var = p'Sigma_i p + q'Sigma_u q + tr(Sigma_i Sigma_u), z = mu/sqrt(var), mu + var/2.
Standalone: z within 0.7670 and mu+var/2 0.7707 vs dot 0.7693 (the plug-in cos 0.7806 is still best); corr(log var_i, log
item clicks) -0.37. Residual over the kept blend (resmine harness, vs the calibrated base 0.81800):

| arm | 100 rounds | 250 rounds | shallow (7 leaves, min 2000, 400 rounds) |
|---|---|---|---|
| M (L1 dot, cos, rank, gap) | -0.00013 | -0.00038 | -0.00017 |
| MV (M + var, var_i, var_u, z, mu+var/2, ranks, gaps) | -0.00005 | -0.00020 | -0.00010 |
| V only (var columns, no mean) | | -0.00014 | -0.00005 |

MV beats M by +0.00007 to +0.00018 (4/4), but V alone is negative, so that edge is MV re-shaping the redundant L1 mean
less badly, not information. Uncertainty adds nothing over the blend (item and user click counts, its proxies, were null in
batch 1 too).

# box3 batch 3: taste fit with the exposure term as an OFFSET: real but small, no job

**Mechanism.** The twin (`twin_ceiling.py` on main: 8-sphere taste + MNL + repeat bonus + c_u) has no exposure term, yet the
exposure block is our largest single channel (l15 head +0.0067), and exposure says nothing about taste direction (Fable R4,
R^2 -0.14). So the click utility has a second, independent user x group affinity term. Every taste fit (production FT, L1)
learns u.v alone and absorbs that term as noise; the head adds exposure back only afterwards. Partialling it out should
clean the vectors. Not covered by IPW (V3 re-weights) or Q16 (fits the exposure metric with taste fixed).

**Test** (`box/box3_expoffset.py`, 4 fits in parallel, 70 s, 2.9 GB each). ex_cos exactly as `r5b_expo.py` at C4; offset
o = standardised ex_cos on all 4.32 M observed L1 cells; target t -> t - c*o; c* = weighted LS slope of t on o = 0.0268
(weak on the +1/-0.3 scale). Pool val rows (30,157 clicked events for within):

| c | raw cos within | best cos + w*ex within (w) | AUC at that w |
|---|---|---|---|
| 0 | 0.7806 | 0.7848 (0.04) | 0.77786 |
| c*/2 | 0.7804 | 0.7850 (0.05) | 0.77799 |
| c* | 0.7801 | **0.7854** (0.05) | **0.77812** |
| 2c* | 0.7796 | 0.7850 (0.05) | 0.77802 |

Paired event bootstrap, c* vs 0 at own-best w: within +0.00057 [+0.00011, +0.00111]; standalone AUC +0.00026. Raw cos
falls as c grows (taste no longer absorbs typicality) while the combination rises, which is the predicted sign. But the
size is about 1/20 of a doubling of clicks, and Fable R3 measured that +0.001..+0.003 within-gains reach the GBDT as
< +0.0001. **Not job-worthy as an L1 variant.** The effect could be larger in the production softmax FT, where the
exposure term is on the logit scale (Q16's A matrix gave +0.005 within as a separate term). That build would be the
offset version of Q16 inside the FT loop: hours of code for an expected +0.0001 at the gate. Parked unless a box is idle.

**Overall (batches 1-3).** No missing column (raw counts, slate, timing), no uncertainty channel, and a weak but real
taste-cleanup effect from partialling out exposure. Together with box4 batch 1 and Fable R3/R4: the blend is at its
estimator's limit on every axis tested cheaply.

# box3 batch 4: hour-scale item state ("trending"): NEGATIVE

box4 batch 1 closed day-level item drift; this closes the hour scale. `box/box3_burst.py` (train rows, 391,7k clicked
events, no model). Within-event AUC of: (a) impression burst = item's impressions by other events in the same clock-hour /
its mean hourly rate: 0.5041 vs a null (hours permuted within item) of 0.5031, nothing; (b) windowed item CTR from other
events minus its week CTR (leave-own-row-out, shrunk):

| window | real | null (hours permuted within item) | excess | excess with the same user's rows also removed |
|---|---|---|---|---|
| +-3 h | 0.4995 | 0.4974 | +0.0021 | -0.0006 |
| +-12 h | 0.5059 | 0.5021 | +0.0039 | |
| +-24 h | 0.5094 | 0.5034 | +0.0060 | +0.0009 |

The apparent trend that grows with the window is the scored user's own repeat clicks of the item in nearby events (static
replay, CTR 0.29 after a click; already in the repeat columns). With other users only, the excess is noise. Item appeal is
static at every timescale; nothing to build from other users' concurrent slates.

# box3 batch 5: per-item utility scale / appeal (Fable R1 H5, never run): NEGATIVE beyond counts

`box/box3_itemscale.py` (40 s, 0.95 GB). Users split in hash halves A/B; L1-recipe signed ALS (K16, 15 sweeps, svd init) on
each half's cells before C2; the other half's users folded in; clicked events of days 2-3 scored with unit-sphere cos and a
global beta (MLE 4.0; within 0.698-0.699 on half-data vectors). Per item, score statistics of a log-scale s_i
(sum beta (y-p)(cos - event mean)) and of an additive appeal (sum (y-p)); split-half correlation across items of the two
independent estimates (events of B on Q_A vs events of A on Q_B), z vs a shuffled-item null:

| items (shows per half) | scale r (z) | appeal r (z) | scale, count-controlled | appeal, count-controlled |
|---|---|---|---|---|
| >= 5 (40,592) | +0.053 (11.6) | +0.021 (4.5) | +0.007 (1.5) | +0.005 (1.0) |
| >= 15 (9,384) | +0.088 (8.1) | +0.074 (7.3) | +0.021 (2.2) | +0.019 (1.7) |
| >= 30 (1,987) | +0.099 (4.1) | +0.147 (6.2) | +0.043 (1.9) | +0.063 (2.7) |

Count control = cubic splines in log impressions, log clicks, log history clicks, each half's click count and shows. The raw
reliability is estimation precision (items with more clicks have better vectors in both halves, so their cos is sharper)
and popularity, both already carried by the heads' count columns (resmine batch 1, PROBE_TRANSFORMER §9). What is left is
r <= 0.02 for typical items: a per-item parameter would be > 95 % noise. Nothing to build.

# box3 batch 6: fresh-eyes round (Fable subagent, read-only, all dead lists read first): no untested hypothesis found

Fable's own checks (scripts copied to `research_notes/box3_fable5_scripts/`, each < 1 min; numbers are Fable's, not re-run by
box3). Frame: K14 click SVD at C4, unit items, Rocchio users, within-event AUC on the 30,145 clicked val events (base 0.7626).
1. File order within the same minute: has-click vs within-minute rank AUC 0.5005; user position split-half r 0.002. No leak.
2. Discrete prototypes (items snapped to k-means centroids, K 64-4096): all negative (best -0.0023), rare items too; users
   snapped to prototypes -0.0001..-0.08. Taste is continuous on the sphere.
3. Reliability-weighted Rocchio (history click weight n_i/(n_i+kappa)): -0.0004..-0.0059.
4. Leave-one-out (zero-diagonal) item refit: +-0.0003; user-reliability weights in the item refit +0.0002.
5. Anisotropic metric in the taste subspace: +0.020, but that is the known sphere-8 projection; flat within the 8 dims.
6. Sampler click reaction in taste space: cos(clicked item, next slate) - cos(clicked item, previous slate) = -0.0041
   (SE 0.0013); exposure dims -0.0003. Slates are taste-blind dynamically too.
7. SVD spectrum after popularity: 0.448 -> 0.393, no gap.
Fable's verdict: generator static, exposure taste-blind, taste continuous; the blend is at the estimator limit on every
measured axis. Its suggested uses of idle boxes (low variance): (a) re-validate the kept set and refit weights at
VAL_DAY=5/6 (closer to eval volume; W3 checked only the exposure family), (b) final-mode seed bags of the heaviest heads
(l15_l14xm, tsfx24g, mnlx nets), gated as replacements, (c) run the paired 30/70 final-pick bootstrap (L19 recipe) on
box_r7joint_bag vs _refit2 vs the L32 licence-safe fallback.

# box3 batch 7: three laptop pre-tests (outside-model ideas) — `box/box3_laptop3.py`

**A. Repeat-masked L1/L14 (Gemini #2): no-op by construction.** Before C4 there are 824,898 unique (user, item, ts) clicks and
734,748 unique (user, item) cells: 90,150 repeat clicks (10.9 %). L1/L14 positives are already the unique cells
(`np.unique(user*NI + item)` in mg_l1_sals.py), so a repeat mask removes 0 cells; every pair keeps its first click. The idea only
bites in the production FT (per-event softmax, where a repeat-click event is a training example), which this box doesn't run.

**C. Click-model shape (SARDINE check): smooth logistic, no threshold.** Clicked val events (301k rows), L1 cos raw and
partialled on exposure, 30 quantile bins: click rate 0.017 -> 0.42, local logit slope flat at ~4.5 over the top 80 % of the
range (1-2 in the bottom decile, where the rate floors at 0.017). Row-level log-lik: logistic -84,781 (slope 4.52) vs the best
single step -88,485; partialled: -85,291 vs -88,848. Nothing like sigmoid(100(s-0.65)); ranking is not a sign-near-threshold
problem.

**B. G4 group satiation / G5 group deficit** (Q23 groups, k-means K20 on exposure dims 1-19, 8,000 most-shown items), as a
cross-fitted residual over the kept blend (resmine harness, vs calibrated base 0.81800). Standalone within: g4_hrs (recency of
a click in the group) 0.5692, g5_clk (user's click share of the group) 0.5739, g5_imp 0.5616, g5_def 0.4474.

| arm | vs calib | folds |
|---|---|---|
| G4 (hours since the last group click, group clicks in 24/72 h) | -0.00002 | 2/4 |
| G5 (impression share, click share, deficit, ranks/gaps) | **+0.00021** | 4/4 |
| G4+G5 | +0.00021 | 4/4 |
| G4+G5 shallow (7 leaves) | **+0.00028** | 4/4 (+0.00026..+0.00033) |

The first residual arm today that beats the base (every batch-1/2 arm was negative). Robustness checks below.

**G5 robustness** (shallow arm, vs calib; all 4/4 folds positive): K20 seeds 0/1/2 +0.00028/+0.00026/+0.00018; K40 +0.00021;
K10 +0.00010. Ablation (K20 seed 1): click share only (g5_clk, g_nclk, rank, gap) **+0.00024**; impression share only +0.00005;
deficit only +0.00004. So the signal is the user's **click distribution over the discrete exposure groups** (a group-level
taste/attention profile from all pre-cutoff clicks, smoothed). Differs from Q23 (impression shares = typicality), Q32/Q33
(grp5 / recent-click group, recency-weighted, near miss +0.0001 over one bag) and L28 (continuous history-exposure cos, kept
in l15_l14hxm, which is inside the base here). Caveat: a residual cross-fitted on val itself; columns inside a head trained
on frames usually carry less. **Job J20** puts it through the house gate inside the kept l15_l14 head.
Tools: `box/box3_g5.py` (as-of-cutoff columns; self-check reproduces within 0.5739), `box/box3_g5_extra.py` (EXPO_EXTRA npz
in mg_l28_expoB.py's layout, MERGE= to append to the L28 expoB file; tested on a stand-in cache, test block identical to the
direct val columns).

# box3 batch 8: is single-model strength training-volume-limited? NO (learning curve)

Context: board forensics (laptop 15:40) say the leaders run one calibrated model at about 0.834 public vs our best single
about 0.828. `box/box3_lcurve.py` runs `box/family.py` unchanged (the tsfx24g recipe: K24 production frame, exposure Q11 +
Q23, backbone init_score, 2 bag configs, n* chosen on val) with whole training events sub-sampled by event hash; this box's
own K24 caches (`box/drivers/fam2.sh k24 24`, val cache 27 min). One seed per config; fixed val rows.

| training events | rows | bag val AUC | per doubling | n* (cfg 0 / 1) | peak RAM |
|---|---|---|---|---|---|
| 25 % | 789,400 | 0.81396 | | 290 / 260 | 5.2 GB |
| 50 % | 1,578,770 | 0.81420 | +0.00024 | 380 / 440 | 5.5 GB |
| 100 % | 3,158,600 | 0.81434 | +0.00014 | 460 / 410 | 6.7 GB |

Diminishing: another doubling of training frames (sub-daily cutoffs, more target events) is worth about +0.0001 to the
single model. The +0.006 single-model gap is not training volume; it has to be features/estimators (what J18's all-blocks
model tests). Don't spend a box on more frames.

# box3 batch 9: extending G5 (now PASSED in the head: J20 replacing l15_l14hxm +0.00012 4/4, box2)

`box/box3_g6.py` (3.5 min, 2.5 GB), same residual harness (shallow, vs calibrated kept blend). Click shares of the
candidate's group for exposure groups at 4 resolutions and for taste groups (k-means on unit L1 item vectors at C4):

| arm | R250 | R500 | folds (R250) |
|---|---|---|---|
| ex20 (= G5 click part) | +0.00023 | +0.00018 | 4/4 |
| ex10+20+40+80 | +0.00029 | +0.00027 | 4/4 |
| ta32 / ta128 / ta512 alone | -0.00003 / +0.00001 / -0.00001 | -0.00009 / -0.00000 / -0.00005 | mixed |
| ta32+128+512 | -0.00003 | -0.00006 | mixed |
| **ex all + ta all (G6)** | **+0.00035** | **+0.00035** | 4/4 |

Taste-group shares alone are ~0 (taste is in the vectors already; standalone ta32 within 0.6365 is just a weaker taste
estimate), but they add about +0.00006 next to the exposure shares, and the multi-resolution exposure shares add about
+0.00006 over K20. G6 = +0.0001 over G5 as a val residual. Builder: `box3_g5.py g6_cols` (reproduces these columns exactly),
`box3_g5_extra.py G6=1`. Job J21 = the G6 arm of J20.

# box3 batch 10: G7, the transpose of G5 (item CTR within the user's segment): NEGATIVE

`box/box3_g7.py` (3.4 min, 3.0 GB). Users with >= 20 pre-C4 impressions clustered (MiniBatchKMeans K 10/20/50/100) by
exposure profile (mean item factor, dims 1-19) or by unit L1 user vector; per candidate the item's CTR among the user's
segment over pre-C4 train rows, shrunk (kappa 10) to the item's overall CTR, plus lift / n / rank / gap. Standalone within:
ue20 0.5388, ut10 0.6221 (a weak taste proxy). Residual over pool + kept:

| arm | R250 | R500 |
|---|---|---|
| user-exposure segments ue10..100 | +0.00004 (3/4) | -0.00002 |
| user-taste segments ut10..100 | -0.00007 | -0.00014 |
| ue + ut | +0.00002 | -0.00004 |
| G6 (reference) | +0.00035 (4/4) | +0.00035 (4/4) |
| G6 + ue + ut | +0.00036 | +0.00036 |

The signal is the user-side click profile over item groups (G5/G6), not item-side segment CTRs. The G line ends at G6 (J21).

# box3 batch 11: more user-side profiles over item partitions, on top of G6: NOTHING beyond G6

`box/box3_g8.py` (3.5 min, 2.8 GB). Standalone within: popularity-decile click share 0.5435, popularity gap 0.5334, per-user
CTR in the candidate's taste cluster (tq32) 0.5836, per-user CTR in its exposure group (eq20) 0.5304. Residual over pool + kept:

| arm | R250 | R500 |
|---|---|---|
| G6 (reference) | +0.00035 | +0.00035 |
| G6 + popularity profile (decile share, gap to the user's mean clicked popularity, z, ranks) | +0.00037 | +0.00037 |
| G6 + per-user CTR in taste clusters K32/128 (uses skips) | +0.00035 | +0.00035 |
| G6 + per-user CTR in exposure groups K20/40 | +0.00034 | +0.00032 |
| G6 + all three | +0.00034 | +0.00032 |

Saturated: G6 is the block to ship (J21).

# box3 batch 12: G6 inside the production single model (family.py tsfx24g recipe, box3's own K24 caches)

`box/box3_famx.py` = family.py unchanged + FEXTRA columns (G6 via `box3_g5_extra.py G6=1`, built per training block at its own
cutoff; 35 columns, total 86). Seeds 1,2, both bag configs, n* on val; driver `box/drivers/box3_famg6.sh`.

| family | bag val | alone | rho vs pool | house refit vs pool + kept (0.81802) |
|---|---|---|---|---|
| control (box3_k24ctl) | 0.81435 | 0.81439 | 0.954 | -0.00000 (0/4) FAIL |
| + G6 (box3_k24g6) | **0.81470** | 0.81474 | 0.953 | **+0.00007 (4/4)**, weight 8.2/48 |

Every bag member gains +0.0003..+0.0004 at every round count; n* grows 460/480 -> 560/590 (more signal to fit). G6 lifts a
production single model by +0.00035, the same size as the val-residual pre-test, so the pre-test carried 1:1 here. As a
family it is under the +0.00010 team bar (and the base lacks J20's G5 head, which overlaps). Use: G6 belongs in single
models (J18 swap expoBg5 -> expoBg6) and heads (J21), not as another family. Finals for both arms are built
(box/work/k24/l1/fam_box3_k24{ctl,g6}_ev.npy) in case a refit wants them.

# box3 batch 13: group-level recency on top of G6: +0.00005 at most, closes the G line

`box/box3_g9.py` (3.5 min). Exposure-group (K20/K40) share of the user's last 1/3/5/10 clicks + "candidate is in the last
click's group". Standalone within rises with k (last1 0.536 -> last10 0.573; all-clicks G5 0.574), so it is a noisier
all-clicks share, not a recency effect (agrees with Q8/Q33). Residual over pool + kept: alone +0.00028 (overlaps G6);
G6 + recency +0.00040 / +0.00038 vs G6 +0.00035 (per fold +0.0001/0/+0.00005/+0.00004). Inside a head even G6 over G5 shrank
to +0.00002 (J21, box2), so this would vanish. Not a job.

**Calibration of the residual harness:** G6's val-residual gain (+0.00035) carried 1:1 into a production single model
(batch 12, +0.00035 bag val), and G5's into a head as a replacement (+0.00012 house, J20). Increments of <= +0.0001 at the
residual level have not survived a head.

# box3 batch 14: user x exposure-group affinity as a choice residual: NEGATIVE

Idea: G5's click share mixes taste with a user x group affinity; isolate the affinity as sum(y - p) over the user's
impressions in each group, p from a taste-only softmax (unit L1 cos, MLE beta), shrunk (kappa 5/20), K20/K40.
- In-sample (`box/box3_g10.py`, L1 at C4, residuals on all pre-C4 clicked events): beta hits the grid edge (14) because the
  clicks are already in the vectors; affinity alone +0.00006/+0.00001, G6 + affinity +0.00036 (G6 +0.00035).
- Out-of-sample (`box/box3_g10o.py`, L1 at C2, residuals on clicked events in [C2, C4), beta 6.5): alone +0.00005 (3/4) /
  +0.00002; G6 + affinity +0.00034 / +0.00032, i.e. -0.00001..-0.00003 vs G6.
G5/G6's gain is not a measurable affinity beyond taste; it acts as an absolute click profile the head combines with the rest.

# box3 batch 15: G6 inside the MNL exposure net: PASS +0.00012 (4/4), two seeds

`box/box3_mnlx.py` runs r5b_slatenet_expo.py unchanged (LOSS=mnl, 8 epochs) with the exposure-branch inputs from env paths;
box3's K24 caches (`expo_{val,final}.npz` = Q11 + Q23, 51 cols) with or without the 35 G6 columns appended
(`box/drivers/box3_mnlg6.sh`, `box3_mnlg6b.sh`). ~65 s/epoch val, 3.7 GB; final 6.6 GB.

| MNL exposure net | alone | rho vs pool | house vs pool + kept (0.81802) | weight |
|---|---|---|---|---|
| control, seed 0 | 0.81449 | 0.952 | +0.00002 (3/4) FAIL | 5.2/48 |
| + G6, seed 0 | 0.81484 | 0.950 | +0.00012 (4/4) PASS | 10.2/48 |
| + G6, seed 1 | 0.81476 | 0.949 | +0.00012 (4/4) PASS | 10.5/48 |
| **+ G6, seeds 0+1 rank-avg** | **0.81491** | 0.950 | **+0.00012 (4/4) PASS** | 10.8/48 |

Seed correlation 0.998 (val and eval). Same +0.0003..+0.0004 standalone lift as in the GBDT (batch 12), but the MNL learner is
decorrelated enough from the GBDT-heavy kept set that the gain clears the +0.00010 bar, where the G6 GBDT families did not.
Files on box-results: box3_mnlx_g6s01_{va,Rva,ev,Rev}.npy (Rva = v_Rva train-row ids, Rev = final_Rev eval-row index).

# box3 batch 16: + L28 expoB in the G6 MNL net: nothing

expoB built on box3's K24 caches with magpie's mg_l28_expoB.py (read from origin/loop-magpie, unmodified; EXPO check corr
1.000000 / max diff 0 on ex_cos, ex1_17, ex_nimp, train and test). MNL exposure net inputs = expo 51 + G6 35 + expoB 7
(`box/drivers/box3_mnlg6b_expoB.sh`): seed 0 0.81483 (+0.00011 4/4), seed 1 0.81486 (+0.00012 4/4), 2-seed avg 0.81494
(+0.00012 4/4, weight 10.5/48) vs G6-only 2-seed 0.81491 (+0.00012). Same information; no finals built.
Context: combo6 (box2) = combo4 + box5 K16 + box6 K20 G6 MNL nets, honest +0.00026 vs a2; the refit gives box3's K24 MNL
0 weight (duplicate of box4's seeds). The MNL+G6 member line is saturated at about +0.00002 per extra lineage.

# box3 J29 (3 Nov): clicker-centroid taste columns for rare candidate items: FAIL (spec rule)

`box/box3_j29.py` (73 s, 1.6 GB). Base = combo6's val side (box2_a2_combos_va.zip; a2-form scores rank-normalised for the
harness). U_w = unit mean of box3's K24 sphere-8 item vectors (sphfit at C4) over w's deduped pre-C4 clicks; c_i = unit sum of
the distinct clickers' U, leave-one-out of the scored user (2.5 % of rows); cc_cos, cc_n, cc_gap (vs cos(U, V_i)), cc_rk.
Cohorts: 30,145 clicked val events, 1,493 whose clicked item has <= 5 pre-C4 clicks, 24,012 with 11+.
Standalone within (all / rare): cc_cos 0.7916 / 0.7139; cos(U, V) rare 0.7248; combo6 rare 0.7095, 11+ 0.8198.

| arm (vs ref) | global R250 / R500 | folds | within, item <= 5 | within, 11+ |
|---|---|---|---|---|
| B cc vs calib | -0.00000 / -0.00008 | 3/4, 1/4 | +0.0035 / +0.0069 | +0.0004 / +0.0003 |
| C G6 + cc vs G6 | +0.00006 / +0.00007 | 4/4, 4/4 | +0.0002 / +0.0010 | +0.0006 / +0.0006 |
| G6 vs calib (sanity: combo6 contains G6) | +0.00002 / +0.00002 | 2/4 | -0.0006 / +0.0001 | 0 |

The clicker view does sharpen ranking inside rare items (B: +0.0035..+0.0069 within on that slice), as magpie's audit
predicted, but costs as much elsewhere: global 0. With G6 present, +0.00007 (4/4) global, under the +0.00010 bar, and the
rare-item within gain shrinks to +0.0002..+0.0010. Rule: PASS needs both in one arm; neither arm has both. Close the item
side as estimation-limited (T3/T4), per the spec.
