# magpie error audit: where combo6 loses global AUC on VAL_DAY=4 (3 Nov, magpie-auditor-2)

Analysis only: no training and no git writes. Script: `tools/loop/mg_error_audit.py` (about 1 min for the tables,
about 10 min with the offset probes). Env `FAM=1` gives per-family cohort AUCs and `MIX=1` gives segment-gated mixes.
Logs (local, untracked): `audit_dl/audit2.log`, `audit_dl/fam.log`, `audit_dl/mix.log`. Numbers:
`audit_dl/audit_out.json`.

## TL;DR
- **No cohort has a level error.** For each cohort (repeat, item clicks, candidate-in-top-group, h_len, u_imp,
  exposure concentration, delay) I added one probit offset per bin to combo6, fitted on one event half and scored on
  the other (the gate's folds). Every held-out delta was between −0.00004 and +0.00000, with 0 to 2 of 4 folds
  positive. Segment-gated mixes of combo6 with rglgb, J18 or the pool were between −0.00002 and +0.00002. Q48 and B2
  now hold for row-level cohorts as well: the rank blend's cross-cohort order is at its optimum.
- **The excess loss sits in two estimation-limited cohorts.**
  - **Light-history users** (h_len 0–4: 13.5% of rows, 13.1% of pairs, 15.3% of the loss).
  - **Rare candidate items** (≤ 5 pre-C4 clicks: 6.3% of rows, 5.7% of pairs, 6.6% of the loss).
  Their loss/pair ratios are 1.16–1.35. The twin's true-p ceiling gives 0.81–1.02 on the same cohorts.
- **combo6 beats J18 and the pool in-cohort in every large cohort** (+0.0013 to +0.0024 in-cohort AUC). The gain is
  uniform, so no cohort is left behind by the blend. There are two within-slate trade-offs, both from the exposure
  channel:
  - Clicked repeats: −0.0019 ± 0.0004 vs the pool.
  - Clicked off-top-group candidates: −0.0017 ± 0.0004 vs the pool, against +0.0100 on top-group candidates.
  Neither moves global AUC when re-mixed (MIX = 0).
- I propose two fixes. Both are new columns, not re-weighting, because re-weighting was just shown to be zero here.
  The P(pass) of each is low (0.10–0.15). Pre-test specs are in `audit_queue_draft.md` (J28, J29).

## Method
- **Rows.** These are the r6_rg pool's VAL_DAY=4 rows: 479,090 rows, 47,909 events × 10, aligned by `va_rowidx`. The
  zip's `va_rowidx.npy` equals the pool's exactly, and J18 was aligned through `box2_j18g6_Rva.npy`.
  - combo6 (zip `combo6_va.npy`; box2 meta in-sample 0.81880): global 0.81880, within-slate 0.80640.
  - a2: 0.81856.
  - J18 (`box2_j18g6x`): 0.81691 / 0.80527.
  - pool (W0 rank average, `mg_gate.py`): 0.81747 / 0.80516.
- **Cohorts.** All use C4 = 1737676800 and only pre-C4 information, except the event's own history.
  - h_len = `diff(h_off)` of the event.
  - u_imp = the user's pre-C4 impression rows, binned at quartiles of users with u_imp > 0 (31/51/101).
  - Item clicks = pre-C4 clicks deduplicated by (user, item, ts). They come from train labels plus train and eval
    histories (the `box3_g6.py` recipe).
  - Repeat = the candidate is in the event's own history.
  - Delay = e_ts − C4.
  - **Exposure groups** follow the box3 G5/G6 recipe, rebuilt from pre-C4 impressions only (box3 also adds the val
    slates):
    - SVD-24 of the degree-normalised user × item impression matrix.
    - k-means with K = 20 on dims 1–19 of the top-8000 items.
    - Concentration = the user's top-group share of pre-C4 impressions, in tertiles (< 0.20 / mid / ≥ 0.27).
  - "Candidate in the user's top group" is a row-level cohort.
- **Metrics.**
  - Pair share and loss share use half-attribution: each positive/negative pair counts ½ to the positive's cohort and
    ½ to the negative's. Shares therefore sum to 1 over a partition.
  - ratio = loss share / pair share, and global 1 − AUC = Σ.
  - AUCin = AUC on the pairs where both rows are in the cohort.
  - Within-slate = pos-anchored pairs inside clicked events (the clicked row in the cohort vs every negative of its
    event).
  - The full pos-cohort × neg-cohort cell tables are in the log.
  - SEs come from an event bootstrap of the within-slate differences (200 resamples).
- **Twin ceiling.** `data_twin_real` (β 4.7, σ 0.5, c0 2.8) has the same timeline and slates with simulated clicks
  and histories. I scored the TRUE `p_train` on the same 479,090 rows, with cohorts recomputed on the twin's own
  clicks and histories. The exposure groups are shared, because the impressions are identical.
  - Twin global ceiling: 0.88217 (ours 0.81880; gap 0.0634).
  - The ceiling knows the true U and V. Light-user and rare-item gaps against it are therefore partly Bayes-limited
    estimation (T2: user side at the posterior limit), not a learnable miss.
  - Treat the twin **ratio** as each cohort's intrinsic difficulty, not as a reachable target.
  - Prior per-cohort stakes: feinmaster F2 put the new-user ceiling at +0.0023 val (×0.46 on eval), h 1–4 at +0.0056
    and delay48 at +0.0017. BIGSTEP area 4 has "real = twin segment by segment (T7)".
  - The twin has far fewer repeat rows (2.1% vs 6.9% of pairs), so its repeat cells don't compare.

## Main table (combo6; the twin column = true-p ceiling on the twin's own cohort)

| cohort | rows | pairs | loss | **ratio** | twin ratio | AUCin c6 | J18 | pool | a2 | twin AUCin | w-slate c6 | J18 | pool |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| h_len 0 | 0.012 | 0.010 | 0.013 | **1.342** | 0.807 | 0.5808 | 0.5701 | 0.5778 | 0.5790 | 0.9196 | 0.5674 | 0.5569 | 0.5592 |
| h_len 1–4 | 0.123 | 0.121 | 0.140 | **1.163** | 0.919 | 0.7504 | 0.7485 | 0.7487 | 0.7498 | 0.9003 | 0.7375 | 0.7386 | 0.7377 |
| h_len 5–9 | 0.208 | 0.203 | 0.216 | 1.061 | 1.002 | 0.7956 | 0.7937 | 0.7941 | 0.7954 | 0.8817 | 0.7854 | 0.7843 | 0.7842 |
| h_len 10–20 | 0.658 | 0.666 | 0.631 | 0.947 | 1.016 | 0.8371 | 0.8351 | 0.8358 | 0.8369 | 0.8783 | 0.8275 | 0.8261 | 0.8261 |
| u_imp 0 | 0.060 | 0.060 | 0.070 | **1.162** | 0.942 | 0.7502 | 0.7490 | 0.7494 | 0.7500 | 0.8952 | 0.7312 | 0.7312 | 0.7309 |
| u_imp 1–30 | 0.204 | 0.204 | 0.222 | 1.087 | 0.972 | 0.7849 | 0.7827 | 0.7836 | 0.7845 | 0.8885 | 0.7723 | 0.7714 | 0.7715 |
| u_imp 31–50 | 0.190 | 0.190 | 0.194 | 1.022 | 1.000 | 0.8107 | 0.8084 | 0.8090 | 0.8104 | 0.8821 | 0.8012 | 0.8004 | 0.8002 |
| u_imp 51–100 | 0.285 | 0.286 | 0.277 | 0.970 | 1.018 | 0.8293 | 0.8273 | 0.8279 | 0.8292 | 0.8778 | 0.8202 | 0.8181 | 0.8183 |
| u_imp > 100 | 0.261 | 0.260 | 0.237 | 0.911 | 1.015 | 0.8489 | 0.8473 | 0.8476 | 0.8487 | 0.8786 | 0.8394 | 0.8388 | 0.8382 |
| item clk 0 | 0.001 | 0.001 | 0.001 | **1.354** | 1.262 | 0.6943 | 0.6761 | 0.6661 | 0.6986 | 0.8193 | 0.556 | 0.563 | 0.563 |
| item clk 1–2 | 0.008 | 0.007 | 0.009 | **1.222** | 0.935 | 0.7024 | 0.6988 | 0.6994 | 0.7041 | 0.8967 | 0.6449 | 0.6543 | 0.6543 |
| item clk 3–5 | 0.054 | 0.049 | 0.056 | **1.131** | 1.018 | 0.7584 | 0.7556 | 0.7569 | 0.7579 | 0.8781 | 0.7202 | 0.7209 | 0.7166 |
| item clk 6–10 | 0.176 | 0.166 | 0.176 | 1.066 | 1.000 | 0.7918 | 0.7896 | 0.7897 | 0.7912 | 0.8822 | 0.7680 | 0.7672 | 0.7648 |
| item clk 11+ | 0.761 | 0.778 | 0.759 | 0.975 | 1.000 | 0.8273 | 0.8256 | 0.8262 | 0.8272 | 0.8823 | 0.8198 | 0.8185 | 0.8190 |
| fresh | 0.975 | 0.931 | 0.956 | 1.026 | 1.011 | 0.8083 | 0.8062 | 0.8068 | 0.8080 | 0.8794 | 0.7833 | 0.7820 | 0.7817 |
| repeat | 0.025 | 0.069 | 0.044 | 0.644 | (0.469) | 0.6921 | 0.6894 | 0.6895 | 0.6916 | (0.756) | 0.9783 | 0.9787 | **0.9802** |
| delay 0–6 h | 0.166 | 0.165 | 0.156 | 0.950 | 1.022 | 0.8362 | 0.8339 | 0.8352 | 0.8361 | 0.8768 | 0.8259 | 0.8235 | 0.8234 |
| delay 6–24 h | 0.565 | 0.565 | 0.560 | 0.990 | 1.005 | 0.8222 | 0.8204 | 0.8206 | 0.8220 | 0.8809 | 0.8112 | 0.8102 | 0.8099 |
| delay 24–48 h | 0.186 | 0.187 | 0.195 | 1.043 | 0.977 | 0.8027 | 0.8011 | 0.8017 | 0.8024 | 0.8876 | 0.7877 | 0.7874 | 0.7874 |
| delay 48 h+ | 0.083 | 0.083 | 0.088 | 1.067 | 0.971 | 0.7927 | 0.7901 | 0.7919 | 0.7924 | 0.8888 | 0.7776 | 0.7761 | 0.7773 |
| expo: no pre-imp | 0.060 | 0.060 | 0.070 | 1.162 | 0.942 | (= u_imp 0) | | | | | | | |
| expo top < 0.20 | 0.266 | 0.262 | 0.250 | 0.953 | 1.016 | 0.8351 | 0.8330 | 0.8340 | 0.8350 | 0.8783 | 0.8255 | 0.8235 | 0.8244 |
| expo mid | 0.360 | 0.361 | 0.360 | 0.996 | 1.004 | 0.8201 | 0.8182 | 0.8188 | 0.8199 | 0.8811 | 0.8093 | 0.8077 | 0.8080 |
| expo top ≥ 0.27 | 0.314 | 0.317 | 0.321 | 1.012 | 0.992 | 0.8144 | 0.8125 | 0.8126 | 0.8139 | 0.8840 | 0.8019 | 0.8018 | 0.8005 |
| cand off top group | 0.819 | 0.785 | 0.791 | 1.007 | 1.004 | 0.8156 | 0.8136 | 0.8143 | 0.8153 | 0.8813 | 0.7895 | 0.7878 | **0.7913** |
| cand in top group | 0.181 | 0.215 | 0.209 | 0.975 | 0.984 | 0.8184 | 0.8165 | 0.8173 | 0.8182 | 0.8853 | 0.8563 | 0.8571 | 0.8463 |
| no-click event (negatives only) | 0.371 | 0.198 | 0.206 | 1.039 | 1.081 | (att 0.8118) | | | | (att 0.8726) | | | |
| click event | 0.629 | 0.802 | 0.794 | 0.990 | 0.982 | 0.8234 | 0.8207 | 0.8214 | 0.8231 | 0.8875 | 0.8064 | 0.8053 | 0.8052 |

**Ranked by ratio (cohorts with ≥ 0.5% of pairs):**
1. item clk 1–2: 1.22 (twin 0.94).
2. h_len 0: 1.34 (1.0% of pairs; twin 0.81).
3. h_len 1–4: 1.16 (twin 0.92).
4. u_imp 0: 1.16 (twin 0.94).
5. item clk 3–5: 1.13 (twin 1.02).
6. u_imp 1–30: 1.09 (twin 0.97).
7. delay 48 h+: 1.07 (twin 0.97).

Every other cohort is ≤ 1.06. The largest excess loss in absolute terms (loss share − pair share) is in h_len 1–4
(+0.019), u_imp 1–30 (+0.018), h_len 5–9 (+0.013), u_imp 0 (+0.010), item 6–10 (+0.010) and item 3–5 (+0.007).
Heavy users (h 10–20, u_imp > 100) carry the surplus at 0.91–0.95.

**Cross-cohort cells (combo6 vs twin):**
- **Rare-item positive vs popular negative.** item clk 3–5 positive × 11+ negative: AUC 0.735 vs twin 0.881. The gap
  of 0.146 is 2.3× the global gap, so rare-item positives sink below popular negatives. A per-bin offset doesn't fix
  it (−0.00003, 0/4), so it is discrimination inside rare items, not their level.
- **Off-group positive vs top-group negative.** Candidate off the user's top exposure group (positive) × in it
  (negative): AUC 0.745, pair share 13.2%, loss share 18.6% (ratio 1.41). The twin gives 0.872 / 14.4% / 15.6% (1.09).
  Real top-group candidates are clicked more than the twin's (20.8% vs 16.5% of positive pairs), so the exposure
  hinge is stronger on real data. The offset probe is null here too.
- **Fresh positive × repeat negative.** AUC 0.226, 7.0% of the loss on 1.6% of the pairs. The twin is worse still at
  0.312, so this is intrinsic: repeat CTR is 0.29.
- **h_len 0 positive × h_len 10–20 negative.** AUC 0.649: cold positives lose to warm negatives.

**combo6 vs J18 vs pool (within-slate, bootstrap SE):**
- combo6 − J18:
  - Positive (2–4.5 SE): h 10–20 +0.0014 (0.0003), u_imp 51–100 +0.0021 (0.0005), delay 0–6 h +0.0024 (0.0008),
    item 11+ +0.0014 (0.0004).
  - Flat or negative inside the noise on the weak cohorts: h 1–4 −0.0011 (0.0014), u_imp 0 −0.0001 (0.0020),
    item 1–2 −0.0093 (0.0067), item 3–5 −0.0007 (0.0018).
  - **In-cohort global AUC, though, is up there too** (h 1–4 +0.0020, u_imp 0 +0.0012, item 3–5 +0.0028), so the blend
    gain is not concentrated in strong cohorts once the between-event pairs count.
- combo6 − pool on two cohorts:
  - Repeat positives: −0.0019 (0.0004).
  - Off-top-group candidates: −0.0017 (0.0004). rglgb, the non-exposure family, is the best single family there
    (0.7916).
  - On top-group candidates combo6 is +0.0100. The exposure families buy top-group order at a small within-slate cost
    elsewhere.
  - Segment-gated mixes recover nothing globally: combo6 + rglgb by top-group gives +0.00000 and by item ≤ 5 gives
    +0.00002 (4/4, below any bar).

**Offset probes (combo6, held-out global Δ, 4 folds):**

| cohort | held-out Δ | folds > 0 |
|---|---|---|
| repeat | +0.00000 | 2/4 |
| item_pre_clk | −0.00003 | 0/4 |
| cand_in_top_group | −0.00004 | 0/4 |
| h_len | −0.00004 | 2/4 |
| u_imp | −0.00003 | 0/4 |
| expo_conc | −0.00003 | 0/4 |
| delay | −0.00001 | 0/4 |

The fitted offsets are all within ±0.1 probit, so the blend's level is right for every cohort.

## The two cohorts and one fix each

### 1. Light-history users (h_len ≤ 4; equivalently u_imp ≤ 30)
- **Size and loss.** 13.5% of rows, 13.1% of pairs and 15.3% of the loss. Ratio 1.16–1.34 vs twin 0.81–0.92, so the
  twin finds them *easier* because it knows U. AUCin 0.750 (twin 0.900).
- **Dead around it:**
  - Cohort weights/specialists (Q10, Q48, F2), recalibration (B2, Q41) and the offset probe above.
  - History-as-exposure for cold users: A1 +0.00020, already in production.
  - New-user history timing (F15), user posterior (T2) and EB priors from exposure **for factor vectors** (F4 1a/1c).
- **Fix: G6u, exposure-prior smoothing of the G6 group click-share columns.**
  - G6 shrinks a user's group click share toward the *global* group click share (pseudo-count 2). For a user with 0–4
    history clicks, the G6 columns are therefore almost pure prior and carry no user information.
  - The user's own pre-C4 *impression* share over the same exposure groups exists for every user with u_imp > 0
    (94%). Exposure typicality is the strongest signal we have (ex_cos is the #1 GBDT feature).
  - Replace the prior with prior_ug = imp_share_ug × (group click rate / group impression rate), and add `n_clk_u` as
    the confidence column.
  - It was never tried. G6's columns were built with the global prior only (box3_g6.py `share_cols`). It is a column,
    not a cohort weight.
  - Risk: ex_cos and e_u already carry the impression geometry, so the gain may be absorbed. P(pass) about 0.15.
  - Expected +0.00005 to +0.00015 global if it passes.
- Pre-test: J28 in `audit_queue_draft.md`.

### 2. Rare candidate items (≤ 5 pre-C4 clicks)
- **Size and loss.** 6.3% of rows, 5.7% of pairs and 6.6% of the loss. Ratio 1.13–1.35 vs twin 0.94–1.26 (the 1.26
  is for 0-click items, which are 0.04% of pairs). The positive × popular-negative cell is 0.735 vs twin 0.881.
  Within-slate, combo6 is no better than J18 here, and rglgb (no exposure, but co-click WALS/gen features) is the best
  family on items with 1–2 clicks (0.669 vs 0.645; n small).
- **Dead around it:**
  - EB/exposure priors for item vectors (F4 1a/1c), the item ceiling (T3/T4: +0.011 cos even with perfect users),
    residual ALS, anchored refinement and logistic MF.
  - The L1 basin is exhausted. Per-bin offsets are null (above).
  - What our heads have never had is an item-side estimator that **doesn't go through a fitted item vector**: for a
    rare item, the fitted v_i is mostly prior and skips.
- **Fix: clicker-centroid taste columns.**
  - For candidate i, take c_i = the normalised mean of the production sphere/FT user vectors U of the users who
    clicked i before the frame cutoff, from the same deduplicated click log.
  - Columns: `cc_cos` = cos(u, c_i), `cc_n` = clicker count, and `cc_gap` = cc_cos − cos(u, v_i).
  - This is one aggregation pass with no new fit, so it isn't a factor estimator. It is the item-kNN view that rglgb's
    co-click columns give it.
  - Risk: for items with many clicks, c_i ≈ v_i (one ALS half-step). The value, if any, sits in the rare items, and the
    trees can gate on `cc_n`. P(pass) about 0.10.
- Pre-test: J29.

## Caveats
- **Global AUC is almost entirely between-event.** Same-event pairs are 0.002% of pairs, so within-slate gains move
  global AUC only through the share scale. The cohort tables use pair attribution, not a causal split.
- **The twin ceiling isn't reachable.**
  - It uses the true U and V. Its cohorts are recomputed on simulated clicks, so pair shares differ: the twin's items
    are clicked more evenly, and it has 3× fewer repeat pairs.
  - The twin is about 0.016 easier than real with our own recipe (round 7).
  - The twin's own pipeline score per cohort, which would be the fair reference, was not computed here: it needs a
    model fit on the twin.
- **The exposure groups differ slightly from box3's.** Mine use pre-C4 impressions only (box3 adds the val slates).
  Group sizes are 501–6,951 items.
- **The val bins are small.** Item 0–2 clicks is 0.9% of rows, and h_len 0 is 1.2% (552 events), so their
  within-slate SEs are 0.007–0.009.
- **combo6's weights were fit on these same val rows** (in-sample 0.81880), so its cohort AUCs are mildly optimistic
  against J18 and the pool. The held-out probes use the gate folds.
