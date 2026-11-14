# Issue #100 results: capped appeal blend across 3 splits (run after PREREG.md)

Script: eval_cap.py (lane A seeds 0,1,2; ~3 min, <1 GB). Raw output: RESULT.txt. Inputs: conc/mk, conc/ex (fit 6 Jan),
cap/cut67 -> wt-appeal prepare.py -> cap/mk67, cap/ex67 (fit 6-7 Jan). S3 reproduces conc/ exactly (c10 +0.0203,
c5 +0.0127, uncapped -0.0053).

## Verdict by the pre-registered bar: DEAD
No setting is positive on all three splits. Pre-registered c* = 30% (best mean dV); it is negative on S3. The issue's
10% cap is negative on S1 (6 -> 7 Jan). No patch written (the patch was conditional on every split being positive).

## dV vs alpha 0 (realised test-day CTR of offers), +- two-way (user x item) bootstrap SE, (user-only SE)
V(a0): S1 0.145, S2 0.129, S3 0.095.

| setting | S1 fit6->7 | S2 fit6-7->8 | S3 fit6->8 | pooled | z | P(dV>0) | -2SE |
|---|---|---|---|---|---|---|---|
| a1 dctr uncapped | +0.022 +- 0.066 | +0.076 +- 0.052 | -0.005 +- 0.059 | +0.031 +- 0.034 | 0.90 | 0.76 | -0.037 |
| a1 dctr cap 5% | -0.020 +- 0.033 | +0.003 +- 0.018 | +0.013 +- 0.032 | -0.001 +- 0.016 | -0.09 | 0.48 | -0.033 |
| a1 dctr cap 10% | -0.022 +- 0.030 | +0.019 +- 0.021 | +0.020 +- 0.030 | +0.006 +- 0.014 | 0.39 | 0.66 | -0.023 |
| a1 dctr cap 15% | -0.026 +- 0.038 | +0.031 +- 0.032 | +0.008 +- 0.042 | +0.004 +- 0.020 | 0.21 | 0.60 | -0.036 |
| a1 dctr cap 20% | -0.013 +- 0.040 | +0.050 +- 0.036 | -0.013 +- 0.041 | +0.008 +- 0.022 | 0.38 | 0.64 | -0.035 |
| **a1 dctr cap 30% (c*)** | +0.014 +- 0.045 | +0.068 +- 0.048 | **-0.023** +- 0.041 | +0.020 +- 0.025 | 0.77 | 0.76 | -0.031 |
| a1 plain cap 30% | +0.013 +- 0.046 | +0.005 +- 0.040 | -0.019 +- 0.044 | -0.000 +- 0.026 | -0.01 | 0.50 | -0.052 |
| a0.5 dctr cap 30% | +0.013 +- 0.045 | +0.040 +- 0.032 | -0.023 +- 0.041 | +0.010 +- 0.022 | 0.45 | 0.66 | -0.035 |

(Plain and alpha 0.5 at every cap are in RESULT.txt; none is positive on all splits. Uncapped: 5% of two-way reps are
undefined because all 3 offered items drew weight 0; those reps are dropped.)

- The two-way SE on S3 is ~1.8x the user-only SE (0.030 vs 0.016 at 10%): item noise dominates, as the issue suspected.
- Cap sweep is not monotone or stable: S1 favours loose caps, S3 favours tight caps, S2 favours loose. The ranking of
  caps flips between splits, which is what noise looks like.
- c* was picked on these same splits, so its pooled +0.020 is optimistic; even so it fails the per-split condition.
- Pattern worth noting (not a gate): S2, the only split with 2 fit days, is positive at every dctr cap (+0.003 to +0.076).
  The two fit-6-only splits disagree with each other. One split cannot carry a bet.

## Item jackknife, S3 (6 -> 8 Jan)
- Cap 10%: dV +0.020 = sum of item contributions. Two items (6c9e..052d2c ctr8 0.20, 1f27..efdd66e ctr8 0.17, each
  given 10% of rows vs <1% under a0) contribute +0.035; moving rows off a0's 71ee..20e9b17e (ctr8 0.18) costs -0.016.
  Eval-drop jackknife over 182 items: SE 0.023 (vs two-way 0.030), single drops range +0.007..+0.033 (sign holds).
  Removing the top contributor from both candidate pools: +0.013; top 2: +0.008; top 3: +0.007. So about 60-65% of
  the +0.020 rests on two items.
- Cap 30%: dV -0.023; one item (7805..e1d9a3f8) given 30% of rows. A single eval-drop flips nothing to positive
  (range -0.042..-0.004).
