# Scenario sweep results

Grid: 2000 users, 1000 items, 1000 requests/round, 4 rounds.
Seeds [0, 1, 2, 3, 4, 5]. Cell = our expected choice share (sum of MNL probabilities with split credit / expected choices; skips earn nothing in typed worlds), mean over the 4 rounds and the seeds. **Bold** = best in the world. Paired: same worlds, users, rivals and noise for every policy.

| world | baseline | compete_mnl | learner | laneA | laneA_mask | laneA_2nd | laneA_pen.5 | laneA_mnlclone | laneA_L1 | laneA_fv.3 | laneA_fv1 | laneA_w |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B_offer_fatigue | 0.370 | 0.287 | 0.423 | 0.404 | **0.429** | 0.382 | 0.389 | 0.383 | 0.381 | 0.395 | 0.301 | 0.404 |
| B_click_fatigue | 0.349 | 0.280 | 0.385 | 0.388 | **0.393** | 0.365 | 0.376 | 0.366 | 0.365 | 0.387 | 0.348 | 0.388 |
| B_novelty | 0.402 | 0.292 | 0.427 | 0.432 | **0.436** | 0.394 | 0.396 | 0.396 | 0.387 | 0.422 | 0.308 | 0.432 |
| B_crowd_bots | 0.425 | 0.321 | 0.440 | 0.450 | **0.457** | 0.413 | 0.420 | 0.415 | 0.407 | 0.436 | 0.311 | 0.450 |
| B_crowd_clones | 0.308 | 0.353 | 0.351 | 0.321 | 0.350 | 0.349 | **0.353** | 0.349 | 0.351 | 0.316 | 0.278 | 0.321 |
| B_values | 0.407 | 0.300 | 0.432 | 0.438 | 0.442 | 0.403 | 0.403 | 0.404 | 0.397 | 0.427 | 0.315 | **0.645** |
| B_aclones | 0.307 | 0.330 | 0.346 | 0.333 | 0.346 | 0.338 | **0.348** | 0.338 | 0.340 | 0.328 | 0.281 | 0.333 |

## Ranking over worlds

| policy | median share | worst share (world) | median regret | worst regret (world) | worst vs baseline | round-1 median |
|---|---|---|---|---|---|---|
| laneA_mask | 0.429 | 0.346 (B_aclones) | +0.000 | -0.203 (B_values) | +0.032 | 0.402 |
| laneA_w | 0.404 | 0.321 (B_crowd_clones) | -0.007 | -0.032 (B_crowd_clones) | +0.013 | 0.402 |
| learner | 0.423 | 0.346 (B_aclones) | -0.008 | -0.213 (B_values) | +0.015 | 0.400 |
| laneA | 0.404 | 0.321 (B_crowd_clones) | -0.014 | -0.207 (B_values) | +0.013 | 0.402 |
| laneA_fv.3 | 0.395 | 0.316 (B_crowd_clones) | -0.021 | -0.218 (B_values) | +0.008 | 0.391 |
| laneA_pen.5 | 0.389 | 0.348 (B_aclones) | -0.037 | -0.242 (B_values) | -0.005 | 0.404 |
| laneA_mnlclone | 0.383 | 0.338 (B_aclones) | -0.040 | -0.241 (B_values) | -0.010 | 0.383 |
| laneA_2nd | 0.382 | 0.338 (B_aclones) | -0.041 | -0.242 (B_values) | -0.011 | 0.381 |
| baseline | 0.370 | 0.307 (B_aclones) | -0.044 | -0.238 (B_values) | +0.000 | 0.332 |
| laneA_L1 | 0.381 | 0.340 (B_aclones) | -0.047 | -0.248 (B_values) | -0.018 | 0.388 |
| laneA_fv1 | 0.308 | 0.278 (B_crowd_clones) | -0.128 | -0.330 (B_values) | -0.113 | 0.319 |
| compete_mnl | 0.300 | 0.280 (B_click_fatigue) | -0.135 | -0.345 (B_values) | -0.109 | 0.307 |

## Decision (rule pre-registered in `phase2/market/SWEEP_PREREG.md`)

- Eligible (never more than 0.010 below baseline in any world): baseline, learner, laneA, laneA_mask, laneA_pen.5, laneA_fv.3, laneA_w
- Within 0.005 of the best median regret (+0.000): laneA_mask
- **Chosen default: `laneA_mask`** (best worst-case regret among those).

## Clone rivals (H2): collision rate and 2nd-best / penalty vs lane A best

| world | laneA collision rate | learner - laneA (per seed; mean) | laneA_mask - laneA (per seed; mean) | laneA_2nd - laneA (per seed; mean) | laneA_pen.5 - laneA (per seed; mean) | laneA_mnlclone - laneA (per seed; mean) | laneA_L1 - laneA (per seed; mean) | laneA_fv.3 - laneA (per seed; mean) | laneA_fv1 - laneA (per seed; mean) | laneA_w - laneA (per seed; mean) |
|---|---|---|---|---|---|---|---|---|---|---|
| B_crowd_clones | 0.79 | +0.015 +0.027 +0.036 +0.038 +0.038 +0.028; +0.030 PASS | +0.016 +0.028 +0.033 +0.036 +0.035 +0.024; +0.029 PASS | +0.007 +0.019 +0.038 +0.048 +0.034 +0.019; +0.027 PASS | -0.007 +0.023 +0.057 +0.043 +0.063 +0.013; +0.032 | +0.007 +0.020 +0.039 +0.048 +0.034 +0.019; +0.028 PASS | -0.003 +0.023 +0.058 +0.051 +0.035 +0.014; +0.030 | -0.009 -0.010 +0.000 -0.006 -0.000 -0.006; -0.005 | -0.047 -0.062 -0.049 -0.033 -0.000 -0.066; -0.043 | +0.000 +0.000 +0.000 +0.000 +0.000 +0.000; +0.000 |
| B_aclones | 0.65 | +0.002 +0.015 +0.016 +0.017 +0.020 +0.005; +0.012 PASS | +0.003 +0.015 +0.016 +0.016 +0.018 +0.006; +0.013 PASS | -0.014 +0.007 +0.011 +0.015 +0.015 -0.005; +0.005 | -0.019 +0.018 +0.028 +0.020 +0.030 +0.009; +0.014 | -0.013 +0.007 +0.012 +0.015 +0.015 -0.005; +0.005 | -0.022 +0.009 +0.023 +0.018 +0.016 -0.005; +0.007 | -0.010 -0.008 +0.000 -0.007 -0.000 -0.007; -0.005 | -0.066 -0.061 -0.053 -0.047 -0.016 -0.072; -0.053 | +0.000 +0.000 +0.000 +0.000 +0.000 +0.000; +0.000 |

PASS = pre-registered clone rule: positive on every seed and mean >= 2 SE (SE over seeds).

Collision rate of each policy (share of our offers that some rival also offered), mean over rounds:

| world | baseline | compete_mnl | learner | laneA | laneA_mask | laneA_2nd | laneA_pen.5 | laneA_mnlclone | laneA_L1 | laneA_fv.3 | laneA_fv1 | laneA_w |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B_offer_fatigue | 0.04 | 0.91 | 0.11 | 0.11 | 0.10 | 0.13 | 0.15 | 0.13 | 0.15 | 0.09 | 0.03 | 0.11 |
| B_click_fatigue | 0.05 | 0.91 | 0.12 | 0.11 | 0.11 | 0.13 | 0.15 | 0.13 | 0.15 | 0.10 | 0.03 | 0.11 |
| B_novelty | 0.04 | 0.91 | 0.11 | 0.11 | 0.10 | 0.13 | 0.15 | 0.13 | 0.15 | 0.09 | 0.03 | 0.11 |
| B_crowd_bots | 0.03 | 0.91 | 0.12 | 0.10 | 0.10 | 0.13 | 0.15 | 0.13 | 0.15 | 0.09 | 0.03 | 0.10 |
| B_crowd_clones | 0.69 | 0.08 | 0.58 | 0.79 | 0.63 | 0.34 | 0.32 | 0.35 | 0.23 | 0.70 | 0.03 | 0.79 |
| B_values | 0.05 | 0.91 | 0.11 | 0.11 | 0.10 | 0.13 | 0.15 | 0.13 | 0.15 | 0.09 | 0.03 | 0.06 |
| B_aclones | 0.63 | 0.08 | 0.54 | 0.65 | 0.57 | 0.30 | 0.26 | 0.31 | 0.20 | 0.59 | 0.04 | 0.65 |

## Best policy per world (input for the switch rules)

- B_offer_fatigue: laneA_mask 0.429, learner 0.423, laneA 0.404; chosen default laneA_mask 0.429
- B_click_fatigue: laneA_mask 0.393, laneA 0.388, laneA_w 0.388; chosen default laneA_mask 0.393
- B_novelty: laneA_mask 0.436, laneA 0.432, laneA_w 0.432; chosen default laneA_mask 0.436
- B_crowd_bots: laneA_mask 0.457, laneA 0.450, laneA_w 0.450; chosen default laneA_mask 0.457
- B_crowd_clones: laneA_pen.5 0.353, compete_mnl 0.353, learner 0.351; chosen default laneA_mask 0.350
- B_values: laneA_w 0.645, laneA_mask 0.442, laneA 0.438; chosen default laneA_mask 0.442
- B_aclones: laneA_pen.5 0.348, laneA_mask 0.346, learner 0.346; chosen default laneA_mask 0.346

## Grid B mechanics: paired differences (per seed; mean)

| world | baseline - laneA | laneA_fv1 - laneA | laneA_fv.3 - laneA | laneA_w - laneA | laneA_L1 - laneA | laneA_2nd - laneA | learner - laneA |
|---|---|---|---|---|---|---|---|
| B_offer_fatigue | -0.047 -0.037 -0.047 -0.013 -0.014 -0.042; -0.033 | -0.096 -0.111 -0.102 -0.094 -0.087 -0.125; -0.103 | -0.017 -0.015 +0.000 -0.010 -0.000 -0.012; -0.009 | +0.000 +0.000 +0.000 +0.000 +0.000 +0.000; +0.000 | -0.038 -0.015 -0.012 -0.013 -0.022 -0.035; -0.022 | -0.033 -0.014 -0.022 -0.008 -0.024 -0.029; -0.022 | +0.006 +0.032 +0.018 +0.027 +0.017 +0.014; +0.019 |
| B_click_fatigue | -0.057 -0.041 -0.047 -0.025 -0.014 -0.049; -0.039 | -0.038 -0.048 -0.042 -0.034 -0.013 -0.066; -0.040 | +0.005 -0.005 +0.000 -0.000 +0.000 -0.007; -0.001 | -0.000 +0.000 +0.000 +0.000 +0.000 +0.000; -0.000 | -0.038 -0.016 -0.010 -0.017 -0.025 -0.034; -0.023 | -0.033 -0.016 -0.021 -0.015 -0.027 -0.029; -0.023 | -0.015 +0.005 -0.010 +0.005 +0.000 -0.005; -0.003 |
| B_novelty | -0.043 -0.033 -0.046 -0.012 -0.015 -0.036; -0.031 | -0.118 -0.132 -0.125 -0.115 -0.110 -0.145; -0.124 | -0.023 -0.018 +0.000 -0.010 -0.000 -0.013; -0.011 | -0.000 +0.000 +0.000 -0.000 +0.000 +0.000; -0.000 | -0.060 -0.038 -0.037 -0.036 -0.048 -0.054; -0.045 | -0.047 -0.030 -0.039 -0.023 -0.050 -0.039; -0.038 | -0.032 +0.010 -0.000 -0.010 -0.003 +0.001; -0.006 |
| B_crowd_bots | -0.041 -0.032 -0.029 -0.002 -0.013 -0.034; -0.025 | -0.124 -0.159 -0.137 -0.131 -0.120 -0.160; -0.139 | -0.027 -0.023 +0.000 -0.017 -0.000 -0.016; -0.014 | +0.000 -0.000 +0.000 +0.000 +0.000 -0.000; -0.000 | -0.056 -0.038 -0.024 -0.035 -0.048 -0.056; -0.043 | -0.041 -0.032 -0.028 -0.025 -0.052 -0.041; -0.037 | -0.028 -0.009 -0.016 +0.007 -0.002 -0.015; -0.010 |
| B_crowd_clones | -0.004 -0.025 -0.050 -0.004 -0.003 +0.007; -0.013 | -0.047 -0.062 -0.049 -0.033 -0.000 -0.066; -0.043 | -0.009 -0.010 +0.000 -0.006 -0.000 -0.006; -0.005 | +0.000 +0.000 +0.000 +0.000 +0.000 +0.000; +0.000 | -0.003 +0.023 +0.058 +0.051 +0.035 +0.014; +0.030 | +0.007 +0.019 +0.038 +0.048 +0.034 +0.019; +0.027 | +0.015 +0.027 +0.036 +0.038 +0.038 +0.028; +0.030 |
| B_values | -0.049 -0.038 -0.034 -0.001 -0.014 -0.047; -0.031 | -0.128 -0.133 -0.120 -0.107 -0.104 -0.142; -0.122 | -0.027 -0.021 +0.000 -0.004 -0.000 -0.011; -0.011 | +0.201 +0.184 +0.239 +0.222 +0.194 +0.204; +0.207 | -0.065 -0.028 -0.019 -0.032 -0.047 -0.051; -0.040 | -0.054 -0.023 -0.025 -0.015 -0.051 -0.040; -0.035 | -0.039 +0.009 +0.006 -0.007 -0.002 +0.002; -0.005 |
| B_aclones | -0.016 -0.033 -0.043 -0.020 -0.008 -0.035; -0.026 | -0.066 -0.061 -0.053 -0.047 -0.016 -0.072; -0.053 | -0.010 -0.008 +0.000 -0.007 -0.000 -0.007; -0.005 | +0.000 +0.000 +0.000 +0.000 +0.000 +0.000; +0.000 | -0.022 +0.009 +0.023 +0.018 +0.016 -0.005; +0.007 | -0.014 +0.007 +0.011 +0.015 +0.015 -0.005; +0.005 | +0.002 +0.015 +0.016 +0.017 +0.020 +0.005; +0.012 |

`baseline - laneA`: re-offer recent favourite vs lane A best; `laneA_fv1 - laneA`: future value (fv 1.0) vs myopic lane A; `laneA_fv.3 - laneA`: future value (fv 0.3) vs myopic lane A; `laneA_w - laneA`: value-weighted objective vs unweighted; `laneA_L1 - laneA`: level-1 best response vs lane A best; `laneA_2nd - laneA`: 2nd-best vs best; `learner - laneA`: stateless learner vs lane A best.
