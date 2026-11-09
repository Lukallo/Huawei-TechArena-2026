# Slate evidence — RULED OUT (issue #3)

> **Status: ruled out, do not retry.** Slates (the 10 shown items) are not label-free evidence of user taste,
> co-shown items share no taste geometry, and adding the eval slates changes nothing that matters.
> One by-product (a co-show "taste" score) gave at most +0.0003 to +0.0006 global AUC in a single-seed GBDT run.
> That is under 1/10 of the leaderboard gap, it was not confirmed across seeds, and it was dropped.

Tests REFRAME.md assumptions **A2** (slates nearly independent of taste) and **A7** (the eval file has no label-free information).
A2 and A7 both stand.

## Setup

- Split: eval-like `VAL_DAY=4` (cutoff day 4; each user's first event in days 4–7). 47,928 events, 30,154 with a click.
- Item vectors: softmax fine-tuned, `K_SVD=14`, projected to the unit 8-sphere (`SPH=1`), built from clicks before the cutoff
  (`build_ft.py`).
- Structural baseline: the PSKIP vMF posterior (pipeline `postF`): within-event AUC 0.7943, global AUC 0.8031.
- GBDT baseline: the full feature cache (`PSKIP UCU JOINT POST_FIT POST_ITEM POST RATES NOCAL OE KAPPA K_SVD=14 SPH MF FT EV`,
  141 features), LightGBM with fixed 1000 rounds: within 0.7984, global 0.80998 (3-seed mean; single seeds 0.80963–0.80986).
- Every difference is shown with a paired event-bootstrap 95% CI (200 resamples). Only labels from before the cutoff are used.
  Slates are label-free, so the validation events' own slates and the eval slates may be used.

Scripts: `slate_common.py` (setup, baseline, bootstrap), `slate_pool_exp.py` (check 2), `slate_cooc_exp.py` (check 1),
`slate_cooc_diag.py` (check 1 follow-up), `slate_gbdt_exp.py` (all checks inside the GBDT), `build_ft.py` (item-vector cache).
`taste_exp.py` now reads `VAL_DAY` (default 6, unchanged behaviour).

## Verdicts

| # | Check | Verdict | Key number |
|---|---|---|---|
| 0 | Re-run of `slate_exp.py` (day-6 split) | Ruled out (as before) | slate-LOO score hurts at every weight: best 0.8096 vs 0.8104 |
| 1 | Items shown together are closer in taste space | **Ruled out** | within-slate pair cosine +0.0002 vs +0.0001 for permuted slates; co-show vectors explain R² = 0.001 of the sphere-8 vectors |
| 1b | Co-show item vectors as an extra feature | **Dropped, too small** | GBDT +0.0003 / +0.0006 global (single seed); 3-seed run not completed |
| 2 | Per-user shown pool is centred on taste | **Ruled out** | pool's link to taste comes only from the user's own clicked items; every weight ≤ 0; GBDT +0.00009 [−0.00003, +0.00022] |
| 3 | Eval slates as extra data | **Ruled out** | no change to check 2; check 1 structural gains identical with or without eval slates |

## 0. Re-run of `slate_exp.py`

Day-6 split, 12-dim fine-tuned vectors (not centred, so cosines carry a shared offset):

```
baseline roc within-AUC 0.8104
mean cos(user taste, shown item) 0.2503 vs random item 0.2158
  + -0.5 * slate-LOO score: 0.8031
  + -0.2 * slate-LOO score: 0.8096
  + +0.2 * slate-LOO score: 0.8072
  + +0.5 * slate-LOO score: 0.7978
  + +1.0 * slate-LOO score: 0.7711
mean cos(user's past-shown centroid, current shown item) 0.3670
```

The "user-persistent slates" reading came from these uncentred vectors. In the centred sphere-8 space it disappears (see 1a and 2a).

## 1. Items shown together

**(a) Geometry.** 493,698 slates (train before cutoff + validation + eval):

- Mean within-slate pair cosine is +0.0002, against +0.0001 when items are shuffled across slates (same popularity).
  A random unit pair in 8 dims has a cosine spread of ±0.354, so this is zero.
- The mean-vector dot product of two slates of the same user is +0.0009, against +0.0001 for a random slate. Spread is ±0.035, so this is also zero.
- SVD vectors of the co-shown matrix explain R² = 0.001–0.002 of the sphere-8 vectors.

The candidate generator places items without regard to taste geometry.

**(b) Co-show vectors as a feature.** User query = mean co-show vector of the user's clicked items. On its own it reaches
within-event AUC 0.556–0.574 (sphere-8 taste: 0.792). Added to the structural baseline:

| Vectors (train slates) | postF + 1.0 × score: within | global |
|---|---|---|
| item × item SVD-8 | +0.00276 [+0.00212, +0.00337] | +0.00276 [+0.00244, +0.00316] |
| item × item SVD-16 | +0.00224 [+0.00151, +0.00282] | +0.00244 [+0.00204, +0.00290] |
| user × shown-item SVD-8 | +0.00427 [+0.00338, +0.00511] | +0.00449 [+0.00402, +0.00507] |
| user × shown-item SVD-16 | +0.00503 [+0.00414, +0.00599] | +0.00532 [+0.00479, +0.00588] |

Negative weights hurt (−0.0022 to −0.0049). This is not the repeat-click effect (`slate_cooc_diag.py`). The gain stays after a
full-log repeat term is added (+0.00213 [+0.00135, +0.00274] within) and on events where no candidate was clicked before (0.7792 → 0.7815).

Inside the GBDT, which already has MF, co-click transitions and popularity features, almost all of it is gone. Single seed
(item × item SVD-16):

| GBDT + feature | within | global |
|---|---|---|
| cooc_cos, train slates | +0.00000 [−0.00050, +0.00067] | +0.00032 [+0.00011, +0.00055] |
| cooc_cos, + own + eval slates | +0.00045 [−0.00009, +0.00102] | +0.00055 [+0.00034, +0.00079] |
| all four slate features | +0.00070 [+0.00008, +0.00129] | +0.00057 [+0.00034, +0.00082] |

The bootstrap does not cover LightGBM seed noise (single-seed baselines spread 0.80963–0.80986). The 3-seed confirmation was
stopped before the co-show arms ran. Even taken at face value, +0.0005 closes under 1/10 of the gap to the top of the board
(0.8252 vs 0.8327). It was not carried forward.

## 2. Is the per-user pool centred on taste?

> **Review note (27 Oct):** the controls below compare with a random user, not with slates that ignore taste. Run on
> `make_synth.py` data (popularity-sampled slates), the same script gives own − random +0.004, own slate +0.002 and
> pool-without-clicks −0.081, so the real values (+0.073, +0.046, −0.051) are above a taste-free baseline: real slates
> are user-dependent, most likely through re-shown items. The usefulness tests in (b) and the GBDT arms still find
> nothing, so the do-not-retry verdict stands; the reading of (a) does not. Details: `docs/RESEARCH_LOG.md` §11.

**(a)** 28,333 held-out clicks of users with a past pool (train slates before the cutoff):

| Comparison | Value |
|---|---|
| cos(clicked item, own pool centroid) − cos(clicked item, random user's pool) | +0.0727 [+0.0659, +0.0781] (own > random in 56%) |
| cos(skipped candidates of the same events, own pool centroid) | +0.0018 |
| cos(pool centroid, click-taste centroid): same user vs random | +0.198 vs −0.001 |
| **pool without the user's clicked items**: own − random, to the held-out click | **−0.0512** [−0.0572, −0.0457] |
| **pool without clicked items** vs click-taste centroid: same user vs random | **−0.088** vs +0.002 |
| validation event's own slate centroid vs click taste, own − random user | +0.046 [+0.041, +0.050] |

The pool's apparent alignment comes from the user's own clicked items inside it. Without them, what was shown points slightly
*away* from taste: the user clicked the near items, so the skipped remainder is farther. The own-slate +0.046 is what a single
clicked item (cos ≈ 0.38 to taste) inside a 10-item slate produces. Skipped candidates sit at cosine 0.002 to the pool.
Slates are not drawn near the user's taste.

**(b)** Pool as a taste observation on the PSKIP posterior (M + w·β·Σpool, M + a·β·unit centroid) or as an added feature, both signs.
Pools tried: train slates, + own slate, + eval slates, + both. No setting has a CI above zero. Best case (train pool):
w = −0.01 gives within +0.00003 [−0.00013, +0.00021], global −0.00002 [−0.00006, +0.00001]. Larger weights of either sign
cost up to −0.005. GBDT (3 seeds): train pool +0.00009 [−0.00003, +0.00022] global; + own + eval pool +0.00004 [−0.00007, +0.00015].

## 3. Eval slates as extra data

Adding the 52,939 eval slates (and, on the split, the validation events' own slates):

- Check 2: no setting turns positive (see 2b).
- Check 1 structural gains with and without eval slates are the same to within ±0.0001 (e.g. item × item SVD-8: +0.00276 → +0.00288).
- The only movement was in the single-seed GBDT co-show arm (+0.0003 → +0.0006), inside seed noise for this setup.

A7 stands: the eval slates carry no usable taste information.

## Do not retry

- Slate centroid, LOO slate mean or pool centroid as taste evidence, with any sign or weight.
- Item vectors from slate co-occurrence as a taste geometry.
- Eval slates as extra slate observations for taste.

If someone wants the co-show by-product anyway, start from `slate_gbdt_exp.py` with `SEEDS=1,2,3` and the user × shown-item
SVD-16 variant, and expect ≤ +0.001.
