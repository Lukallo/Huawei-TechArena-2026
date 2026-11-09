# Fable round 3 (2 Nov 2026): is 0.833 a ceiling, what did ten teams find, what does free compute buy

Board 0.830878 (pool `adx/pool_rg/pool_r6_rg.npz`, val 0.81747 on 47,909 VAL_DAY=4 events). Top cluster
0.8324-0.8331 (ten teams, spread 0.0007). Every number below was measured today, read-only, on `data/train.npz`,
`data/eval.npz`, the pool file and the `data/ft_c*_k14_r0.4_c0.35_e8.npz` fine-tunes (scripts in
`%TEMP%\fable3\{decomp,cu,hc2,fmt,scale,uirec}.py`, each < 2 min, < 3 GB). Nothing in the repo was modified.

**Best bet in two sentences.** The pool is at the information limit of the generator as we understand it on *both*
sides: its has-click ordering already beats the ceiling of a perfectly known static c_u (event AUC 0.674 vs 0.669,
and above the per-cohort posterior ceiling everywhere), and the within-event side is data-limited with steep,
measured curves (+0.009 within per doubling of item clicks, +0.012 per doubling of user clicks), so a +0.002 board
step needs the equivalent of about 40 % more click data, which no re-fit, re-weighting or recalibration of the same
estimator supplies (Q19, Q34, Q36, Q41 all confirm: taste-score gains of +0.001 to +0.003 within reach the GBDT as
< +0.0001). The one mechanism that has ever produced a bomb at this stage is an estimator fitted on a *different data
population* (rglgb, rho 0.906, +0.0014), so the compute should go into a grid of closed-form ALS-type factorisations
(rank x skip-confidence x population) each run through the production GBDT recipe, gated at rho <= 0.93, plus the
H1 rinse; expected +0.0008 to +0.0015 held-out in total, which reaches about 0.832, not 0.833.

---

## 1. Measurements

### 1a. Where the pool's global AUC lives (`decomp.py`; pool rebuilt from the json weights, 0.81747 reproduced)

Pair-type decomposition of the global AUC (positives 30,145; negatives 448,945):

| pair type | share of all pos-neg pairs | AUC on that pair type |
|---|---|---|
| positive vs its own 9 slate-mates | 0.002 % | 0.8052 (the within-event AUC) |
| positive vs negatives of *other clicked* events | 60.4 % | 0.8214 |
| positive vs rows of *no-click* events (37 % of events) | 39.6 % | 0.8115 |

So "within-event" pairs are numerically irrelevant; what counts is the *absolute* level of each row's score across
events, which is P(any) x share. Cross-fitted isotonic calibration of the rank blend (2 folds by event) gives p with
mean 0.0629 (= label mean) and S_e = sum p with mean 0.629 (= has-click rate), so the blend is calibrated as it stands.

| score | global AUC |
|---|---|
| pool (rank blend) | 0.81747 |
| log q + log S_e (calibrated recomposition) | 0.81713 |
| share-only (log q, P(any) constant) | 0.81168 (-0.0058) |
| P(any)-only (log S_e, constant within the event) | 0.56875 |
| log q + lambda log S_e, lambda = 0.6 / 0.8 / 1.2 / 1.5 | 0.81639 / 0.81695 / 0.81684 / 0.81580 (lambda = 1 is the optimum) |
| oracle has-click indicator x our share | 0.89495 (+0.077, unreachable: it is the label) |

Event-level has-click AUC of the pool: S_e 0.6737, logsumexp of probit ranks 0.6731, max 0.6318, mean 0.5627. The
clicked item is the pool's top-1 in 39.5 % of clicked events, in the top 3 in 72.4 %.

### 1b. The has-click channel is at its ceiling (`cu.py`, `hc2.py`)

Per-user has-click rates in train (users with >= 20 events, n = 9,878): var(rate) 0.02644, binomial noise 0.00700,
so **var(c_u) = 0.0194, sd 0.139**, stable across the n >= 10 / 20 / 40 cuts (0.0195 / 0.0194 / 0.0194); split-half
correlation of the rate 0.587. Method-of-moments Beta(6.92, 4.10). Simulated event has-click AUC of the *true* c_u
under that distribution: **0.6694**. Posterior-mean c_u from 5 / 20 / 50 / 100 observed events: 0.593 / 0.636 /
0.653 / 0.661.

The pool by cohort of the user's pre-cutoff event count (val first events, days 4-7):

| pre-cutoff events | events | pool S_e event AUC | shrunk has-click rate AUC | static-c_u posterior ceiling (simulated at the cohort's n) |
|---|---|---|---|---|
| 0 | 2,860 | **0.604** | 0.500 | 0.500 |
| 1-4 | 18,889 | **0.657** | 0.578 | 0.571 |
| 5-9 | 13,671 | **0.678** | 0.603 | 0.603 |
| 10-19 | 8,602 | **0.703** | 0.621 | 0.624 |
| 20-39 | 3,096 | **0.702** | 0.644 | 0.642 |
| 40+ | 791 | **0.732** | 0.661 | 0.654 |

The pool beats the c_u ceiling by 0.05-0.10 in every cohort, so most of its has-click skill comes from the *slate*
(IIA: attractive slates get clicked), not from c_u. Repeat candidates are the visible part: val events with 0 / 1 / 2+
in-history candidates (77 % / 20 % / 2 %) have has-click 0.602 / 0.716 / 0.789, and the pool's mean S_e there is
0.601 / 0.717 / 0.805. Within-user lag-1 has-click dependence beyond c_u: none (P(click | previous click) 0.657 vs
P(click | previous no-click) 0.573 is the c_u heterogeneity itself; residual correlations match the LOO artefact and
Q39's static-c_u verdict). **Conclusion:** the only has-click information not yet used is a sharper estimate of the
slate's attractiveness, i.e. the same item/user estimation problem as the within-event side; there is no separate
between-event lever. Q41's dead recalibrations and my lambda scan agree.

### 1c. Both estimation sides are data-limited, with measured slopes (`scale.py`)

Same 30,157 clicked day-4 first events, same histories, cos(mean sphere8 history vector, candidate), K14 fine-tune:

| item vectors fitted at cutoff | clicks before cutoff | within-event AUC |
|---|---|---|
| day 1 | 62k | 0.7735 |
| day 2 | 124k | 0.7799 |
| day 3 | 186k | 0.7854 |
| day 4 (honest reference) | 247k | 0.7905 |
| day 5 / 6 / 7 (LEAKY: the val clicks are inside the fit) | 308k / 370k / 432k | 0.851 / 0.865 / 0.870 |

Honest slope: **about +0.009 within per doubling of item clicks** (day 2 -> day 4: +0.0106). The leaky rows are not a
ceiling estimate; they show how item-sparse the data is (5 clicks per item at day 4: one extra click of the scored user
moves the vector enough to add +0.06). Eval has 1.75x the item clicks of day 4 and about 1.6x the user events, which is
where the +0.0134 val -> board offset comes from.

User side (users with a full 20-click history, n = 11,724, day-4 vectors): last 1 / 2 / 3 / 5 / 10 / 20 clicks give
within 0.694 / 0.737 / 0.761 / 0.784 / 0.806 / 0.818: **+0.012 per doubling at 10 -> 20, still steep**. Newest 5 vs
oldest 5 clicks: 0.7837 vs 0.7791; newest 10 vs oldest 10: 0.8063 vs 0.8030 (a +0.003 to +0.005 recency edge,
consistent with the sampler's click reaction, not with taste drift; hour-decay was already dead, Q8).

Reading for the ceiling question: a +0.002 board step is about +0.004 within, i.e. about 40 % more clicks on one
side. The sphere projection (+0.015 within) was worth two doublings; nothing since has been worth a fifth of one.

### 1d. Format and data facts (`fmt.py`), checked today

- Both files are sorted by event timestamp; the 10 rows of an event are contiguous; event ids are not in file order;
  eval rowids are not in lexical order. Within an event the clicked row's file position is uniform (0.0993-0.1005 per
  slot) and the clicked item's id-rank in the slate is uniform. No duplicate items in a slate.
- Timestamps are whole minutes; minute-of-hour is uniform (max/min 1.06 in train). **Event rate by time bucket is
  1 : 2 : 3 : 4** (11.4k / 22.9k / 34.3k / 45.8k events per hour in the four 6-hour blocks); eval's hourly shape
  differs because it is a first-event selection. Has-click by bucket is flat (5b T8).
- Histories: timestamps whole minutes, non-decreasing, 0.15 % same-minute ties; 76 % of train histories (67 % eval)
  contain a repeated item; hours since the last history click: median 8.5 h (train) vs 42.6 h (eval), because eval
  histories stop at the cutoff and the eval event is 0-168 h later (delay quantiles 3.7 / 8.6 / 16.8 / 37.8 / 70.2 h at
  10/25/50/75/90 %).
- 50,000 items, 54,456 users. Nothing in the format carries a label (hashes: round 1).

### 1e. Re-shown items (`uirec.py`): a tiny, already-covered effect

2.6 % of rows re-show an item the user has seen. After exactly one skipped show the CTR is 0.0685 (fresh items
0.0592) and falls with the gap since that show: 0.091 (< 1 h), 0.079 (1-6 h), 0.073 (6-24 h), 0.068 (24-72 h),
0.063 (72 h+), SE 0.002-0.009: an exposure-intensity signature (users re-shown an item within an hour are heavy in
that group), already carried by `ex_cos` / `ui_imp`. After a clicked show the CTR is flat at 0.29 at every gap (static
replay). On 1 % of rows this is < +0.0001 global.

---

## 2. Answers

### Q1. Is 0.833 a Bayes ceiling, and where does the remaining gap live?

Not a Bayes ceiling (the twin's true-probability AUC is 0.906 and real clicks are at least as structured), but
plausibly the **achievable ceiling at eval volume** for a correctly specified estimator of this generator:
- Between-event: the pool's P(any) is above the static-c_u ceiling in every evidence cohort (1b); the remaining
  has-click headroom is slate attractiveness, which is the same estimation problem as the shares. Twin: perfect P(any)
  is worth +0.008 global at most; recalibration in any form is -0.0002 to -0.002 (Q41, my lambda scan).
- Within-event: the taste score is at 0.7905 within at day 4 with slopes of +0.009 (items) and +0.012 (users) per
  doubling of clicks (1c); users are at their Bayes limit given their clicks (5b T2), items gain at most +0.011 cos
  even with perfect users (T3), about +0.004 global (T4).
- Pool vs leaders: 0.8309 vs 0.8331 on the board = about +0.0022 val = about +0.004 within = roughly 40 % more
  effective click data. Realistic ceiling for our pipeline at eval volume: about 0.8175 + 0.004 (items, perfect users)
  + 0.001 (slate attractiveness) = 0.822 val = about 0.835 board. The ten teams at 0.833 are inside that band.
  **A common ceiling is a sufficient explanation of the flatness**; it does not require a shared file, though round 1's
  H2 (shared files) explains the *timing* better. Both predict the same private-board picture.

### Q2. What single trick could ten teams find in 36 h that gives +0.003 to +0.005 over a strong GBDT?

Quantitative candidates, in order of fit to the jump size:
1. **Adding the history clicks (warm-up, 58 % of all known clicks) to the item-factor fit.** One doubling of item
   click data is worth +0.009 within (1c), i.e. +0.004 to +0.008 global for a model that previously fitted factors on
   train clicks only. Russ-YANG's log shows exactly this shape (warm weight 0 -> 1: +0.009 standalone). This is the
   only trick I can find whose size matches, and it is cheap to discover from the README ("histories hold warm-up
   clicks"). **We already have it** (sphfit WARM_W 0.5, ft logw 0.3; Q36: weight 1 adds nothing; T9: warm clicks are as
   informative as logged ones). No lever for us, but it says the leaders are not ahead on data, only on estimator.
2. **Listwise / 11-way choice modelling with slate context** for a team that had a per-row GBDT (Russ-YANG choice head
   +0.0012, event aggregates +0.0008). We have it.
3. **Rank-blending a second lineage or another team's file** (round 1 H2): +0.0015 to +0.002 for a partner at rho
   0.90-0.96; our own rglgb rebuild gave +0.0014 on 1 Nov.
Checked and excluded today: no format or ordering leak (1d), no between-event recalibration gain (1a), no has-click
state beyond c_u and slate (1b), no re-show memory beyond exposure (1e). Nothing in the data supports a fourth trick.

### Q3. With compute free: what can move the board by >= +0.001?

Mechanism, cheap test, expected gain x probability. Ranked by expected value.

1. **ALS-population lineage grid (the rglgb mechanism, repeated).** Closed-form weighted ALS / eALS / logistic-ALS on
   the full impression matrix (every skip a weighted negative, every no-click slate included, warm-up clicks as
   positives), rank 6-16, skip confidence 100-1000, with and without the no-click slates; sphere8 + production GBDT
   recipe without the backbone on each; gate at standalone >= 0.811 and rho_within <= 0.93 vs the pool. ALS from a
   random init learns (Russ-YANG), unlike the box's SGD fine-tunes, which stay anchored to the SVD init (rho 0.97).
   Test: 2-min taste-score check (`scale.py` recipe) per factorisation before any GBDT. Gain +0.0005 to +0.0010
   held-out for two or three members, P 0.5; carry about 1x (rglgb carried 1:1).
2. **H1 rinse inside rglgb** (exposure columns + choice head on their frame): +0.0004 to +0.0008, P 0.6 (round 2 H1).
3. **Big-net bag**: MNL slate nets with exposure branch, 10-20 seeds x K 14/16/20/24 x two widths at the final cutoff,
   averaged before blending (seed averaging is worth +0.0002 per family, rho to the GBDT 0.978). +0.0003, P 0.6.
4. **No-click slates in the production fine-tune ('oo', box A1): +0.0010 within standalone at day 4.** Not a new
   lineage (rho 0.972) but a stronger backbone for *every* family if it reaches the GBDT; the Q19 precedent says it may
   not. Test: swap the vectors in one K14 family, gate. +0.0002, P 0.3.
5. **Per-item utility scale with shrinkage** (round 1 H5, never run): `sphere_fit` with a penalised per-item log-scale,
   split-half reliability of the scales against a null. +0.0003 within if real, P 0.25.
Not worth building (measured today or earlier): any cross-event recalibration (1a, Q41), has-click models (1b, T6,
r14), tie-breaking, slot/format features (1d), re-show recency (1e), vector averaging (+0.0007 within -> +0.0003),
K/seed/HP grids, cohort weights, self-training (+0.0001). Realistic total if 1-3 land: +0.0008 to +0.0015 held-out,
board about 0.8317-0.8324. Pick the final file by held-out team score, not by the public number.

## 3. Server tests, ranked

1. ALS grid taste-score pre-test (CPU, 2 min each): WALS rank 6/9/12/16 x confidence 100/300/1000 x {all slates,
   all + warm-up}; report within and rho_within vs sphere8(FT K14) on the 30,157 clicked day-4 first events.
   Build GBDT families only for cells with within >= 0.785 and rho <= 0.93.
2. GBDT recipe on the passing cells; `box/gate.py` against the r6_rg pool; keep at >= +0.00015.
3. rglgb + exposure columns + choice head (round 2 H1), gate.
4. MNL exposure nets: seeds x K at the final cutoff, average, gate.
5. 'oo' vectors swapped into one K14 family, gate (decides idea 4 in one run).
6. Per-item scale fit (idea 5), split-half reliability first, family only if it passes.
