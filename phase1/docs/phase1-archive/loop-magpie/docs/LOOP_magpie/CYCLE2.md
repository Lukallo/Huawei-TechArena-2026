# CYCLE 2 (magpie-cycle2, 3 Nov 2026): user-side group profiles for the weak cohorts: all DEAD, no PASS

Board: combo6 0.832191 was the base for this pre-test; the board best is now **combo8 0.832342** (val side not yet on
box-results). 15th 0.832601. Coordinator focus: light-history users (h_len 0-4) and rare candidate items (<= 5 pre-C4
clicks), with in-cohort within-slate deltas reported next to the global residual.

Script `tools/loop/mg_c2_pretest.py` (97 s wall, < 3 GB, NT=10), log `work_c2/pretest.log`.

## 1. Hypotheses and dead-list check

| # | hypothesis | cohort | dead-list check | status |
|---|---|---|---|---|
| H1 | **2-hop neighbourhood borrowing (N).** For each item j the user clicked (warm-up history included), take j's other clickers (leave-one-out of the user) and average their normalised click profiles over exposure groups K10/20/40/80; column = that borrowed share of the candidate's group (+ lift, rank, gap). A light user with 1-4 clicks borrows a dense profile from co-clickers. | light users | Not G6 (own clicks, global prior), not G6u/J28 (prior from the user's own impression share), not J29 (clicker centroids in taste-vector space, item side), not EB priors toward exposure neighbours (F4, factor vectors). Item-kNN co-click (cf_cos/cooc, rg cols) is item-level, not group-level. | **tested: DEAD** |
| H1b | **NB = confidence blend** (n_ug + 5 N_ug) / (n_u + 5): G6 with the 2-hop profile as the prior instead of the global one. | light users | Same as H1; the J28 analogue with a click-based (not impression-based) prior. | **tested: DEAD** |
| H2 | **Popularity-stratum profile + its 2-hop version (P)**: user's click share over pre-C4 clicker-count deciles and the borrowed version. | rare items | b11 own version +0.00002 over G6; the 2-hop version is new. | **tested: DEAD** |
| H3 | **Skip-share profile (S)**: user's distribution of skips in clicked events over exposure groups K20/K40 (own and 2-hop) + log(click share / skip share). | light users | b11 per-user CTR in groups (+0.00000 over G6) is the closest; a skip distribution (not a CTR) and its 2-hop are new. | **tested: DEAD** |
| H4 | Item-side profile over user groups (transpose of G6). | rare items | **DEAD (box3 b10, G7: +0.00001 over G6)**; also ATU audience views -0.00003 (box/RESULTS). Dropped on coordinator instruction, not run. | DEAD (b10) |
| H5 | Group crowding in the slate (user's group share / sum over the slate's group shares; same-group count). | all | Slate composition null (resmine b1), IIA holds (b4 b2), G6 rk/dmax already in combo6's heads. Not worth a run. | not run, expected ~0 |

## 2. Pre-test

**Data and leak rule** (asserted in the script): click log = deduped (user, item) cells from train clicks of events < C4 +
history clicks with h_ts < C4 of events < C4 and of the scored val events' own histories (the only place a cold user's
warm-up clicks exist); 734,748 cells, max ts < C4. Impressions = train rows of events < C4 (3.93 M). Exposure groups =
box3_g6 recipe (degree-normalised SVD k24, k-means on dims 1-19 of the 8,000 most-shown items) on **pre-C4 impressions
only** (box3 also added the val slates). Skips = non-clicked rows of clicked pre-C4 events. No val labels enter any column.

**Harness**: r6_rg pool val rows (479,090; 47,909 day-4 first events; 30,145 clicked); base combo6_va rank-scaled; per-fold
logistic calibration on [probit rank, square, gap to event max, log event sum] = init_score; LightGBM residual lr 0.01,
7 leaves, min_data 2000, L2 10, ff/bf 0.8, 250/500 rounds; folds hash(ev) % 4. Cohorts: light = h_len <= 4 (3,803
clicked events), rare = clicked item with <= 5 pre-C4 clicks (1,870 clicked events). Within = pos-anchored within-slate
AUC on clicked events (SE ~0.0014 light, ~0.006 rare per the audit).

Standalone within-slate (all / light): k20 own share 0.5691 / 0.5782; k20 2-hop 0.5549 / 0.5779; k20 blend 0.5705 /
**0.5827**; pop 2-hop 0.5336 / 0.5318; k20 skip share 0.5433 / 0.5189. The 2-hop profile is as good as the user's own on
light users and the blend is slightly better: the borrowing works as an estimator, but it is not new information for
combo6.

Calibrated control: global 0.81885 (combo6 raw 0.81880); within all 0.80640, light 0.72659, rare 0.72044.

| arm (vs calibrated combo6) | R250 global | folds (1e-5) | R500 global | folds (1e-5) | within all R250/R500 | within light R250/R500 | within rare R250/R500 | light-row global R250/R500 |
|---|---|---|---|---|---|---|---|---|
| G (own group shares, G6-ex rebuilt; sanity) | +0.00003 | +11 +4 +6 -9 (3/4) | -0.00001 | +10 0 +6 -21 (2/4) | +0.0003 / +0.0003 | -0.0001 / +0.0003 | +0.0004 / +0.0002 | -0.00003 / -0.00016 |
| **N (2-hop)** | +0.00001 | +1 +1 +10 -5 (3/4) | -0.00003 | -4 -2 +8 -12 (1/4) | +0.0003 / +0.0003 | +0.0005 / +0.0008 | +0.0010 / +0.0008 | -0.00007 / -0.00026 |
| **NB (blend)** | +0.00005 | +14 +8 +1 -1 (3/4) | +0.00002 | +17 +2 -2 -6 (2/4) | +0.0004 / +0.0005 | +0.0004 / +0.0006 | +0.0003 / -0.0005 | -0.00006 / -0.00020 |
| G+N | +0.00002 | (3/4) | -0.00004 | (2/4) | +0.0002 / +0.0002 | +0.0003 / 0.0000 | +0.0001 / -0.0006 | -0.00008 / -0.00027 |
| **P (popularity)** | -0.00007 | -3 -8 -7 -7 (0/4) | -0.00014 | (0/4) | +0.0001 / +0.0001 | +0.0009 / +0.0006 | +0.0018 / +0.0017 | -0.00022 / -0.00036 |
| **S (skip share)** | -0.00000 | +1 +8 0 -9 (3/4) | -0.00004 | (1/4) | +0.0002 / +0.0003 | +0.0005 / +0.0012 | -0.0010 / -0.0005 | -0.00010 / -0.00013 |
| N+P+S | +0.00002 | (3/4) | -0.00002 | (2/4) | +0.0002 / -0.0000 | +0.0006 / -0.0003 | -0.0007 / -0.0004 | -0.00013 / -0.00033 |

## 3. Verdicts

- **H1 2-hop neighbourhood borrowing: DEAD.** Best global +0.00001 (3/4), R500 -0.00003; light within +0.0005..+0.0008,
  under 1 SE (0.0014). Light-row global AUC goes DOWN (-0.00007..-0.00026): the borrowed profile reshuffles light users'
  slates slightly but makes their between-event scale worse.
- **H1b confidence blend: DEAD.** Best arm of the cycle, +0.00005 (3/4) at R250, +0.00002 (2/4) at R500, far under
  +0.00010 (4/4). Same light-row global loss.
- **H2 popularity strata: DEAD.** 0/4 at both round counts (-0.00007 / -0.00014). The in-cohort within gains (rare
  +0.0018, light +0.0009) are bought with global between-event loss, exactly the J29 pattern (rare-item ranking sharpens
  while the global scale degrades).
- **H3 skip share: DEAD.** -0.00000 / -0.00004; light within +0.0005..+0.0012 (< 1 SE), rare negative.
- **H4 transpose of G6: DEAD (box3 b10, G7 +0.00001 over G6),** not run.
- **H5 slate group crowding: not run** (resmine b1 slate composition null; IIA).

Reading: on combo6 every user-side group profile, with any smoothing (own, global prior, impression prior J28, co-clicker
2-hop, popularity or skip axes), lands within +-0.00005 global. The light-user and rare-item within-slate gaps move by
< 1 SE while light-row global AUC falls. Together with J28/J29 and CYCLE1 this closes the user-side profile line over
combo6 on the cohort axis: the light-user gap is user-side estimation (T2), not a missing aggregation of neighbours'
clicks.

No PASS, so no J-job spec. (Had anything passed vs combo6 it would need a re-check vs combo8 before a build.)

## 4. Not to re-propose
2-hop / co-clicker-borrowed group profiles (any K, blends with own share), popularity-stratum profiles (own or 2-hop),
skip-distribution profiles (own or 2-hop), item-side segment profiles (G7 / transpose), slate group crowding.
