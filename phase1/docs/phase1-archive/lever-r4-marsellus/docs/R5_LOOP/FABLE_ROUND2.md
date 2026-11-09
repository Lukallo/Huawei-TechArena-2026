# Fable round 2: running list (4 Nov, started 01:56 UTC)

Harness: residual gate over the current best val blend `box2_PROBE_P5_va.npy` (val AUC 0.81935, rows = pool
`va_rowidx`), 4 random event folds, logistic on [probit(rank P5), candidate columns], AUC delta per fold.
Scripts: scratchpad `w/h.py` (gate) and `w/t*.py`. Linear residual gates under-read non-linear signal, so a 0
here kills an idea only when the signal would be monotone.

## Tests so far

| # | Hypothesis / mechanism | Test | Number (mean, folds) | Verdict |
|---|---|---|---|---|
| 1 | Train is a subsample (hidden events would show in eval histories) | eval-history clicks since 20 Jan vs train clicks, users with <20 history | equal for 100% of 32,183 users | DEAD: train is complete |
| 2 | CSV slot order leaks the click | CTR by within-event CSV position | 0.0625-0.0632, flat | DEAD |
| 3 | Item appeal drifts over time (lifecycle, trends) | recent-vs-old item CTR (12/24/48 h), exposure trend, item age as residual columns | all within +-0.00004; trend48 +0.000015 (2/4 zero) | DEAD |
| 4 | Slate competition not normalised in the blend (11-way logit denominator) | log-sum-exp of the slate, others-only LSE, slate mean | -0.00006..-0.000004 | DEAD: P5 already slate-calibrated |
| 5 | Has-click is Markov (state beyond static c_u) | logit(has_t) on LOO user rate + has_{t-1} + gap, all train | prev coef +0.04 (LOO coef 0.79) | DEAD: too small to matter |
| 6 | Exposure sampler is 20 hard groups (a discrete model would beat SVD-24) | singular spectrum of the user x item impression matrix | sv: 1, .328 .324 .314 .303 .294 .284 .275 .263, then .239 .227 ... slow decay; no gap at 20 | open, see below |

| 7 | Exposure space is discrete hard groups | k-means on unit SVD factors 1-8 / 1-19: mean cos to centroid 0.85-0.90, smooth q10 | no tight clusters | soft structure only |
| 8 | Exposure sampler is taste-aware (slate reveals taste) | CCA sphere-8 item taste vs exposure factors 1-20 | 0.071 max (null 0.030) | DEAD: near-orthogonal |
| 9 | User exposure mix predicts user taste (prior for light users) | CCA user taste mean vs user exposure mean (>=5 clicks) | 0.082 (null 0.048) | DEAD |
| 10 | Recency-weighted exposure profile (attention decays 48 h) beats the static one | cos(candidate, decayed slate profile tau 12/48 h; decayed click profile; own slate) | all +0.000009 or less; all six together +0.000008 (2/4) | DEAD: absorbed |
| 11 | Warm-up click rate (clicks per hour / train events per hour) adds has-click evidence | event-level column + train rate | -0.000003; with train rate +0.000014 (3/4) | DEAD (corr 0.39 with train rate but absorbed by F24) |
| 12 | Catch-all: LightGBM residual over P5 on 17 raw columns (delay, gaps, repeat position, item counts, history length, ...) | 200 trees, init = P5 logit | -0.00023 (0/4) | DEAD: P5 is clean on raw axes |
| 13 | Item-level residual left in P5 | split-half corr of per-item summed residual on val (5 splits) | +0.0094 (SE ~0.005) | tiny |
| 14 | **Item-group appeal depends on time of day** (exposure share is flat across time buckets, CTR is not) | split-half corr of residual by (tb x 30 exposure clusters): 0.234 (SE ~0.09). Then a leak-free column: pre-cutoff CTR lift of (k-means cluster of the exposure factors) x tb, shrunk k=200 | **K10 +0.000082 (4/4: +14 +7 +3 +8 e-5); K30 +0.000080 (4/4); K100 +0.000027**; day_type x cluster 0.000000; item x tb (no grouping) 0.000000; continuous F23 x tb logit +0.00004 (3/4); taste sphere x tb +0.000004 | **LEAD**: real, group-level, not taste-level. Next: better group recovery (NMF), hour-level profile |

| 14b | Better groups: NMF (KL, G=10/20) of user x item impressions (pre-cutoff + own slates) | item top membership median 0.44-0.48 (soft, not hard groups). Logit fit on pre-cutoff rows of membership x tb, item offset | NMF20 hard x tb **+0.000084 (4/4)**; NMF20 soft +0.000070 (4/4); NMF10 +0.00003; shrunk NMF20-hard x tb lift (k=300) **+0.000078 (4/4: +11 +2 +5 +13 e-5)** | rider, same size as K10; the effect does not sharpen with better groups |
| 14c | Stability of the group x tb lift | K10 lift table, days 0-1 vs days 2-3 vs post-cutoff | corr 0.847; pre vs post 0.812; lift sd 0.032 | static, real |
| 14d | It is per-user (user attends group g at tb b) | user x group x tb click lift and exposure lift | +0.000002 / -0.000008 | DEAD: global effect only |
| 14e | Group appeal trends by calendar day | group x day lift; last-day lift as column | day-to-day lift corr -0.69 / -0.46 (mean-reverting noise); +0.000005 | DEAD |
| 14f | group x tb x day_type | shrunk lift | +0.000061 (4/4) | no better than group x tb |

| 14g | Non-linear exposure x tb (LightGBM on pre-cutoff rows: 12 SVD factors + 20 NMF memberships + tb, item-CTR init; item x tb contrast) | contrast sd 0.032 | +0.000020; with NMF20 lift +0.000074 | DEAD: the hard-group lift is the best form |
| 14h | Item x tb lift shrunk toward its group x tb lift (EB, k 50/150/400) | as column | -0.000005..+0.000003 | DEAD: item-level tb deviation is noise |
| 15 | Same-group competition inside the slate ("agents compete for attention") | count of other slate items in the candidate's NMF20 group; soft version | count +0.000022 (4/4); dummies +0.000008; soft -0.000000; **with the g20tb lift: +0.000103 (4/4: +12 +6 +8 +15 e-5)** | small rider on top of 14 |
| 16 | Residual screen, group x context split-half (8 splits, group main effect removed) | contexts: tb, day_type, delay, user events, history length, item popularity, time since last click, repeat, hour, minute%10, day of week, rank in slate, same-group count, slate repeats | tb **+0.338**; history length +0.28 and item popularity +0.18 (neither survives as a pre-cutoff column: -0.000003, -0.000006); hour +0.077 (tb carried); rest within noise | only tb is real |
| 17 | Re-shown items (user saw this item before, skipped or not) | prior u-i impressions, skips in clicked / no-click events, time since last shown | -0.000008 / -0.000015; only 1.8 % of val rows are re-shows | DEAD |
| 18 | Context-dependent temperature (sharper ranking at some tb / day_type / for repeats) | z(P5) x dummies | -0.000028..-0.000001 | DEAD |
| 19 | Per-user taste differs by tb | cos(candidate, same-tb clicks) - cos(candidate, other-tb clicks), shrunk | -0.000001 | DEAD: taste is static across tb |
| 20 | New public code to rebuild as a lineage (the round-1 move) | `gh search repos` for TechArena 2026 | only ATU (`jancastachova`, already measured +0.0000 in RESULTS.md) and an unrelated repo | nothing new |
| 21 | IDs encode generator order | raw ids are 32-hex (md5-like) | not pursued: INSTRUCTIONS.md says not to interpret ids | not tested on purpose |

Cluster x tb CTR table (K10, pre-cutoff): cluster 0 runs 0.0526/0.0537/0.0593/0.0565 across tb 0-3 (+13 %), cluster
7 0.0595/0.0555/0.0540/0.0552, while every cluster's exposure share is constant across tb to 3 decimals. The hour
profile steps at block boundaries (cluster 0: hours 0-11 about 0.053, hours 12-23 about 0.058), so the mechanism is
keyed on time_bucket, not on a smooth hour curve.

Facts measured on the way: has-click AUC of P5 (event sum of isotonic p) 0.676; oracle has-click would give global 0.8933
(+0.074); within-event AUC of P5 on clicked events 0.8069; items 50,000, median 61 impressions / 4 clicks before the
val cutoff; no duplicate items inside a slate.

## HANDOFF: L1, NMF20-hard group x time_bucket lift (rider, +0.00008 4/4 over P5)

- **Script:** `fable2_tbgroup.py` (repo root, untracked). Run it from the repo root with the venv python.
  - val: `python fable2_tbgroup.py val <path to pool_r6_rg.npz>` writes `data/fable2_g20tb_va.npy` (479,090 rows,
    pool `va_rowidx` order; the script reads `va_rowidx` from the pool npz).
  - eval: `python fable2_tbgroup.py eval` writes `data/fable2_g20tb_ev.npy` in **data/eval.npz row order**. That is
    NOT the pool's `ev_rowid` order. I have already re-indexed it: `data/fable2_g20tb_ev_poolorder.npy` is in
    `ev_rowid` order (map with `{rowid: i}` on `E["r_rowid"]`).
  - Both files are already built on this machine. Each run takes about 4 min with about 2.5 GB peak, so it runs
    locally and needs no box.
- **Check:** the val file reproduces the test column (corr 1.000). Gate over P5: **+0.000078 (+11 +2 +5 +13 e-5)**.
  The hard-NMF logit form was +0.000084 (4/4). Lift sd is 0.032 on val and 0.030 on eval (7-day fit), so the scale is
  stable.
- **How to use:** as an additive logit offset on the final blend, `s = a*probit(rank(blend)) + b*col`. Fit a,b on val
  event folds, the same way as the R102 / has-click offsets. It is an item-side row offset, not a family, and it
  needs no rank-average. The sign is positive (b > 0 in all folds).
- **Optional extra:** the same-group count (number of other slate items in the candidate's NMF20 group) gives
  +0.000103 (4/4) together with the lift. It isn't in the script yet. If wanted, add
  `cnt = bincount(event*20 + g[item])[...] - 1` per target row, using `g` from the same NMF.
- **Leak notes:** the NMF uses impressions only (label-free): train rows before the cutoff plus each target user's
  own slate, which matches the r5b_expo rule. The lift uses labels strictly before the cutoff (val 24 Jan, eval
  27 Jan). The eval tb comes from the event's own row. Nothing post-cutoff is used.
- **Mechanism:** every NMF group's exposure share is flat across time buckets to 3 decimals. Its CTR is not: up to
  +/-12 % relative, stable over days (corr 0.85), stepping at the 6-hour block edges, not per user, and not in taste
  space. It looks like a per-(group, tb) utility offset in the generator that no current feature encodes.

## Later tests (after the handoff)

| # | Hypothesis | Test | Number | Verdict |
|---|---|---|---|---|
| 22 | Group appeal depends on the user segment (k-means of user group-exposure shares) | shrunk segment x group lift, interaction only | K8 +0.000016 (3/4); K20 +0.000019 (4/4: +1 +3 +2 +2 e-5) | sub-bar rider |
| 23 | Per-user group click preference beyond exposure share | shrunk log(click share / exposure share) | +0.000001 | DEAD (G5 has it) |
| 24 | Group-specific sharpness / level | z(P5) x group dummies; group dummies | -0.000035 / -0.000037 | DEAD |

## Ranked leads

1. **L1, group x tb lift** (HANDOFF above): +0.000078..+0.000084, 4/4. Ready as an offset column, built locally.
2. **L1b, + same-group-in-slate count**: +0.000103 (4/4) jointly, so about +0.00002 on top of L1. Ten lines to add.
3. **L1c, put L1 inside the strongest LightGBM head** (box, optional): give the head `g20` (categorical), `tb`, the
   lift and the count as extra columns, then gate the head as a replacement. A tree can use group x tb x exposure
   jointly, so it may give more than the linear offset; I'd guess +0.0001 to +0.0002. It is not measured. The
   coordinator maps it onto whichever head (for example J18) the box already runs.
4. L22 user-segment x group: +0.00002 (4/4). Take it only if it stacks in the team gate.

No step of size +0.0005 was found. P5 is clean on every raw axis I tried: a LightGBM residual over 17 raw columns
lost 0.00023. Within-taste, exposure-recency, has-click, re-show and temperature checks all came back at 0.
The one structural mechanism that no current feature encodes is a per-(item group, time bucket) click offset.
It is real but small, because the groups the NMF recovers are fuzzy (median membership 0.44).

## Summary (10 lines)
1. Fresh-eyes sweep: 24 tests on cached val, all as residual gates over P5 (val 0.81935), 4 event folds.
2. Found one mechanism not on the dead list: item-group click appeal changes with time_bucket, while exposure is flat.
3. It is stable over days (corr 0.85), global (not per user), and not in taste space.
4. As a pre-cutoff, leak-free offset column: +0.000078..+0.000084, 4/4. Files built: data/fable2_g20tb_{va,ev_poolorder}.npy.
5. Adding the same-group-in-slate count gives +0.000103 4/4 in total. User-segment x group gives +0.00002 4/4.
6. Dead: item drift, slate normalisation, has-click Markov, recency exposure, warm-up click rate, re-shows, tb taste.
7. Also dead: discrete hard groups, a taste-aware sampler, exposure-taste coupling, group temperature, raw-column GBDT residual.
8. No new public repo exists to rebuild (only ATU, already measured).
9. Best next step: put the group/tb columns inside the strongest LightGBM head on the box (L1c), unmeasured, maybe +0.0001-0.0002.
10. I did not find a +0.0005 step. The board gap looks like estimator quality, not a missed feature.
