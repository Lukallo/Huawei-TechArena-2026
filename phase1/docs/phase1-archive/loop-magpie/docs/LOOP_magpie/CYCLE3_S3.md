# CYCLE 3 / S3: cohort columns through the order-only read-out (oproj) over calibrated combo9 (laptop, 3 Nov 2026)

**Verdict: FAIL.** No arm reaches the bar (oproj global >= +0.00010, 4/4). Best oproj global is +0.00002 (2/4); zero
oproj rows are 4/4 out of 54 (9 arms x R250/R500 x 3 splits). Nothing near the +0.0003 flag. Over combo9 the cohort
columns' within-event order gain is itself ~0 and split-unstable, so there is nothing for the identity to convert.

## Setup
- `tools/loop/mg_c2_pretest.py` (uncommitted edit), BASE=combo9, SEED 0, residual GBDT (lr 0.01, 7 leaves, min_data 2000)
  on the 4-fold calibrated combo9 logit B0 (probit-rank LR, OOF); R250 / R500.
- Splits: hash(ev) % 4 (FSALT 0), random event folds FSALT 1 and FSALT 2.
- `oproj(z1)` exactly as CYCLE3_FABLE S3: per event, the 10 calibrated base values p0 = sig(B0) sorted descending and
  reassigned to the rows in z1's order (z1 = B0 + residual raw score). `assert np.allclose(oproj(B0), p0)` passes; the
  per-event multiset of values is unchanged, so no-click events and between-event scale are untouched by construction.
- Also run: `osoft` lam 0.5 / 2, `oguard` tau 0.25 / 0.5 (oproj then flatten by tau x (1 - within Spearman(B0, z1))),
  clicked-row promotions/demotions, and `oproj` of the repeat / off-top w=1 segment mixes (hash split).
- "within all" = mean per-event AUC over the 30,145 single-click events (identical for plain / proj / oproj: same order).
- Log: `work_c2/pretest_c3_s3.log`; summary script `work_c2/s3_summ.py`. Control: calibrated combo9 0.81897 (hash),
  within-all 0.80669. Wall time ~9 min total, single process.

## Table (global residual AUC vs calibrated combo9; splits FSALT 0 / 1 / 2)

| arm | R | plain global | proj global | oproj global | oproj folds>0 | within-all delta |
|---|---|---|---|---|---|---|
| NB | R250 | +0.00004/-0.00002/+0.00001 | +0.00006/+0.00000/+0.00001 | +0.00001/-0.00000/+0.00001 | 2/2/3 | +0.00026/+0.00015/+0.00004 |
| NB | R500 | +0.00000/-0.00008/-0.00005 | +0.00004/-0.00004/-0.00002 | +0.00000/-0.00005/-0.00002 | 3/2/1 | +0.00032/-0.00002/-0.00003 |
| cc | R250 | +0.00000/+0.00004/+0.00002 | +0.00000/+0.00003/+0.00001 | +0.00001/+0.00001/+0.00002 | 3/2/3 | -0.00006/-0.00006/+0.00011 |
| cc | R500 | -0.00008/-0.00004/-0.00005 | -0.00008/-0.00003/-0.00005 | -0.00000/+0.00000/-0.00003 | 1/3/2 | -0.00018/-0.00004/-0.00000 |
| K | R250 | -0.00005/-0.00011/-0.00014 | -0.00005/-0.00010/-0.00013 | +0.00001/-0.00002/-0.00003 | 3/0/0 | +0.00006/-0.00023/-0.00029 |
| K | R500 | -0.00012/-0.00022/-0.00026 | -0.00011/-0.00020/-0.00024 | -0.00002/-0.00004/-0.00008 | 2/0/0 | -0.00007/-0.00019/-0.00040 |
| Kk | R250 | -0.00003/-0.00013/-0.00013 | -0.00003/-0.00012/-0.00012 | +0.00001/-0.00001/-0.00001 | 2/2/2 | +0.00018/-0.00007/-0.00006 |
| Kk | R500 | -0.00009/-0.00023/-0.00024 | -0.00008/-0.00021/-0.00022 | -0.00000/-0.00003/-0.00005 | 2/1/1 | +0.00013/-0.00008/-0.00025 |
| NB+cc | R250 | +0.00008/+0.00006/+0.00007 | +0.00007/+0.00006/+0.00007 | +0.00001/+0.00002/-0.00000 | 2/2/2 | +0.00007/+0.00010/+0.00001 |
| NB+cc | R500 | +0.00003/+0.00002/+0.00003 | +0.00004/+0.00004/+0.00004 | +0.00001/-0.00000/-0.00000 | 3/2/2 | +0.00026/+0.00013/+0.00006 |
| cc+N | R250 | +0.00004/+0.00004/+0.00008 | +0.00003/+0.00004/+0.00008 | +0.00001/-0.00001/-0.00001 | 2/0/2 | +0.00004/-0.00003/+0.00005 |
| cc+N | R500 | -0.00000/-0.00002/+0.00006 | -0.00000/+0.00000/+0.00006 | -0.00004/-0.00006/-0.00002 | 0/0/1 | -0.00000/-0.00013/+0.00008 |
| N | R250 | -0.00001/-0.00001/+0.00001 | -0.00001/+0.00001/+0.00002 | +0.00000/+0.00000/-0.00001 | 2/2/1 | +0.00014/+0.00019/-0.00001 |
| N | R500 | -0.00005/-0.00007/-0.00003 | -0.00004/-0.00004/-0.00002 | -0.00001/-0.00002/-0.00000 | 1/1/1 | +0.00024/+0.00014/+0.00009 |
| P | R250 | -0.00006/-0.00006/-0.00009 | -0.00005/-0.00004/-0.00006 | -0.00001/+0.00000/-0.00002 | 2/2/1 | -0.00011/-0.00012/-0.00017 |
| P | R500 | -0.00014/-0.00012/-0.00017 | -0.00011/-0.00009/-0.00012 | -0.00001/+0.00001/-0.00003 | 2/3/1 | -0.00019/-0.00010/-0.00026 |
| S | R250 | -0.00002/-0.00006/-0.00004 | -0.00001/-0.00003/-0.00003 | -0.00001/-0.00002/-0.00001 | 2/1/2 | -0.00004/-0.00016/+0.00004 |
| S | R500 | -0.00007/-0.00012/-0.00008 | -0.00003/-0.00008/-0.00006 | +0.00000/-0.00003/-0.00005 | 2/0/1 | +0.00010/-0.00022/-0.00012 |

Read-out aggregates over all 54 arm x R x split rows:

| read-out | mean global | max global | rows 4/4 | corr(global, within) | slope d global / d within |
|---|---|---|---|---|---|
| plain | -0.00005 | +0.00008 (NB+cc R250, hash) | 3 | +0.66 | 0.36 |
| proj | -0.00004 | +0.00008 (cc+N R250, FSALT 2) | 5 | +0.68 | 0.34 |
| **oproj** | **-0.00001** | **+0.00002** | **0** | +0.62 | **0.08** |
| osoft 0.5 | +0.00000 | +0.00002 | 5 | +0.67 | 0.05 |
| osoft 2.0 | -0.00011 | -0.00000 | 0 | +0.74 | 0.18 |
| oguard 0.25 | -0.00001 | +0.00002 | 0 | +0.59 | 0.08 |
| oguard 0.5 | -0.00002 | +0.00002 | 0 | +0.58 | 0.08 |

Segment mixes, hash split: repeat w1 -0.00003 -> oproj -0.00001 (within -0.00002); off-top w1 -0.00116 -> oproj
-0.00041 (within -0.00114, 0/4).

## Identity check
- Holds qualitatively: oproj global tracks the within-clicked delta in sign (corr +0.62), no-click events add nothing,
  and oproj removes the magnitude damage of plain/proj (K R500: plain -0.00012..-0.00026 -> oproj -0.00002..-0.00008).
- Conversion is small for marginal re-rankings: slope 0.08 on these arms (mean |rank move| of the clicked row 0.04-0.08;
  promotions and demotions nearly balanced, e.g. NB R500 hash +1003/-929, K R500 FSALT 2 +970/-1072). The one large
  move (off-top mix, within -0.00114) converts at 0.36, inside FABLE's 0.3-0.7 band. Adjacent swaps between near-equal
  base values cross few negatives in other events, so they barely move global AUC.
- The cohort gains are real only inside the cohort: rare-clicked within is +0.0025..+0.0055 for cc / K / Kk on every split
  (rare promotions ~2:1, e.g. Kk R500 hash +142/-64), but rare events are 1,870 of 30,145 clicked events and the arms lose
  as much on light / common events. Over combo9 the overall within-all delta is ~0 (best +0.00032 NB R500 hash, which goes
  to -0.00002 / -0.00003 on the random splits). The cycle-2b +0.0003..+0.0005 within gains were over combo6 / combo8
  and have mostly been absorbed by combo9.

## Implication for S1/S2
FABLE's branch "flat global with promotions > demotions" does not apply cleanly here: promotions are not consistently
greater than demotions, so the binding constraint is these columns' order skill over combo9, not the base's value profile.
S3 neither proves nor kills the identity at scale. The conversion it shows (0.08 for small moves, 0.36 for a large one)
means S1/S2 need a within source with within-all >= +0.001 over combo9 to reach +0.0003 global. The rare-cohort order is
the only consistent signal; it could be an S2 member gated to rare-clicked-candidate events, worth at most ~+0.00002.
