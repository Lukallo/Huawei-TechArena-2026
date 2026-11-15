# Scenario sweep results

Grid: 1000 users, 400 items, 400 requests/round, 4 rounds.
Seeds [0, 1, 2]. Cell = our expected choice share (sum of MNL probabilities with split credit / expected choices; skips earn nothing in typed worlds), mean over the 4 rounds and the seeds. **Bold** = best in the world. Paired: same worlds, users, rivals and noise for every policy.

| world | baseline | compete_mnl | learner | laneA | laneA_mask | laneA_2nd | laneA_pen.5 | laneA_mnlclone | laneA_L1 | laneA_fv.3 | laneA_fv1 | laneA_w |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B_offer_fatigue | 0.359 | 0.317 | 0.421 | 0.401 | **0.423** | 0.389 | 0.371 | 0.390 | 0.389 | 0.343 | 0.251 | 0.401 |
| B_click_fatigue | 0.337 | 0.307 | 0.382 | 0.377 | **0.383** | 0.365 | 0.360 | 0.365 | 0.366 | 0.350 | 0.302 | 0.377 |
| B_novelty | 0.387 | 0.322 | 0.430 | 0.427 | **0.433** | 0.394 | 0.376 | 0.395 | 0.393 | 0.362 | 0.258 | 0.427 |
| B_crowd_bots | 0.420 | 0.354 | 0.460 | 0.454 | **0.462** | 0.423 | 0.420 | 0.424 | 0.427 | 0.388 | 0.284 | 0.454 |
| B_crowd_clones | 0.307 | 0.347 | **0.351** | 0.333 | 0.350 | 0.341 | 0.336 | 0.341 | 0.343 | 0.284 | 0.234 | 0.333 |
| B_values | 0.401 | 0.339 | 0.442 | 0.440 | 0.445 | 0.414 | 0.393 | 0.415 | 0.410 | 0.377 | 0.271 | **0.616** |
| B_aclones | 0.297 | 0.332 | **0.339** | 0.331 | 0.337 | 0.329 | 0.325 | 0.329 | 0.331 | 0.287 | 0.225 | 0.331 |

## Ranking over worlds

| policy | median share | worst share (world) | median regret | worst regret (world) | worst vs baseline | round-1 median |
|---|---|---|---|---|---|---|
| laneA_mask | 0.423 | 0.337 (B_aclones) | +0.000 | -0.171 (B_values) | +0.040 | 0.396 |
| learner | 0.421 | 0.339 (B_aclones) | -0.002 | -0.174 (B_values) | +0.040 | 0.393 |
| laneA_w | 0.401 | 0.331 (B_aclones) | -0.008 | -0.022 (B_offer_fatigue) | +0.026 | 0.396 |
| laneA | 0.401 | 0.331 (B_aclones) | -0.009 | -0.176 (B_values) | +0.026 | 0.396 |
| laneA_mnlclone | 0.390 | 0.329 (B_aclones) | -0.033 | -0.202 (B_values) | +0.004 | 0.379 |
| laneA_2nd | 0.389 | 0.329 (B_aclones) | -0.034 | -0.202 (B_values) | +0.004 | 0.379 |
| laneA_L1 | 0.389 | 0.331 (B_aclones) | -0.034 | -0.206 (B_values) | +0.006 | 0.381 |
| laneA_pen.5 | 0.371 | 0.325 (B_aclones) | -0.042 | -0.223 (B_values) | -0.011 | 0.389 |
| baseline | 0.359 | 0.297 (B_aclones) | -0.046 | -0.216 (B_values) | +0.000 | 0.326 |
| laneA_fv.3 | 0.350 | 0.284 (B_crowd_clones) | -0.070 | -0.239 (B_values) | -0.032 | 0.349 |
| compete_mnl | 0.332 | 0.307 (B_click_fatigue) | -0.106 | -0.278 (B_values) | -0.066 | 0.345 |
| laneA_fv1 | 0.258 | 0.225 (B_aclones) | -0.172 | -0.345 (B_values) | -0.136 | 0.266 |

## Decision (rule pre-registered in `phase2/market/SWEEP_PREREG.md`)

- Eligible (never more than 0.010 below baseline in any world): baseline, learner, laneA, laneA_mask, laneA_2nd, laneA_mnlclone, laneA_L1, laneA_w
- Within 0.005 of the best median regret (+0.000): learner, laneA_mask
- **Chosen default: `laneA_mask`** (best worst-case regret among those).

## Clone rivals (H2): collision rate and 2nd-best / penalty vs lane A best

| world | laneA collision rate | learner - laneA (per seed; mean) | laneA_mask - laneA (per seed; mean) | laneA_2nd - laneA (per seed; mean) | laneA_pen.5 - laneA (per seed; mean) | laneA_mnlclone - laneA (per seed; mean) | laneA_L1 - laneA (per seed; mean) | laneA_fv.3 - laneA (per seed; mean) | laneA_fv1 - laneA (per seed; mean) | laneA_w - laneA (per seed; mean) |
|---|---|---|---|---|---|---|---|---|---|---|
| B_crowd_clones | 0.69 | +0.007 +0.031 +0.016; +0.018 PASS | +0.010 +0.030 +0.013; +0.017 PASS | -0.026 +0.036 +0.014; +0.008 | -0.034 +0.037 +0.007; +0.003 | -0.026 +0.036 +0.014; +0.008 | -0.026 +0.041 +0.015; +0.010 | -0.122 -0.016 -0.009; -0.049 | -0.138 -0.049 -0.107; -0.098 | +0.000 +0.000 +0.000; +0.000 |
| B_aclones | 0.61 | +0.005 +0.014 +0.005; +0.008 PASS | +0.006 +0.012 +0.002; +0.007 PASS | -0.024 +0.013 +0.006; -0.002 | -0.028 +0.014 -0.003; -0.006 | -0.024 +0.013 +0.006; -0.001 | -0.024 +0.017 +0.006; -0.000 | -0.104 -0.019 -0.007; -0.043 | -0.121 -0.075 -0.122; -0.106 | +0.000 +0.000 +0.000; +0.000 |

PASS = pre-registered clone rule: positive on every seed and mean >= 2 SE (SE over seeds).

Collision rate of each policy (share of our offers that some rival also offered), mean over rounds:

| world | baseline | compete_mnl | learner | laneA | laneA_mask | laneA_2nd | laneA_pen.5 | laneA_mnlclone | laneA_L1 | laneA_fv.3 | laneA_fv1 | laneA_w |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B_offer_fatigue | 0.04 | 0.87 | 0.11 | 0.10 | 0.11 | 0.17 | 0.15 | 0.17 | 0.16 | 0.08 | 0.04 | 0.10 |
| B_click_fatigue | 0.04 | 0.86 | 0.11 | 0.10 | 0.11 | 0.17 | 0.15 | 0.17 | 0.17 | 0.08 | 0.04 | 0.10 |
| B_novelty | 0.04 | 0.87 | 0.11 | 0.10 | 0.11 | 0.17 | 0.15 | 0.17 | 0.16 | 0.08 | 0.04 | 0.10 |
| B_crowd_bots | 0.03 | 0.86 | 0.11 | 0.10 | 0.11 | 0.17 | 0.15 | 0.17 | 0.17 | 0.08 | 0.04 | 0.10 |
| B_crowd_clones | 0.61 | 0.15 | 0.56 | 0.69 | 0.57 | 0.32 | 0.26 | 0.32 | 0.27 | 0.48 | 0.00 | 0.69 |
| B_values | 0.04 | 0.86 | 0.10 | 0.10 | 0.11 | 0.17 | 0.15 | 0.17 | 0.16 | 0.08 | 0.04 | 0.05 |
| B_aclones | 0.59 | 0.13 | 0.54 | 0.61 | 0.55 | 0.26 | 0.19 | 0.26 | 0.23 | 0.40 | 0.01 | 0.61 |

## Best policy per world (input for the switch rules)

- B_offer_fatigue: laneA_mask 0.423, learner 0.421, laneA 0.401; chosen default laneA_mask 0.423
- B_click_fatigue: laneA_mask 0.383, learner 0.382, laneA 0.377; chosen default laneA_mask 0.383
- B_novelty: laneA_mask 0.433, learner 0.430, laneA 0.427; chosen default laneA_mask 0.433
- B_crowd_bots: laneA_mask 0.462, learner 0.460, laneA 0.454; chosen default laneA_mask 0.462
- B_crowd_clones: learner 0.351, laneA_mask 0.350, compete_mnl 0.347; chosen default laneA_mask 0.350
- B_values: laneA_w 0.616, laneA_mask 0.445, learner 0.442; chosen default laneA_mask 0.445
- B_aclones: learner 0.339, laneA_mask 0.337, compete_mnl 0.332; chosen default laneA_mask 0.337

## Grid B mechanics: paired differences (per seed; mean)

| world | baseline - laneA | laneA_fv1 - laneA | laneA_fv.3 - laneA | laneA_w - laneA | laneA_L1 - laneA | laneA_2nd - laneA | learner - laneA |
|---|---|---|---|---|---|---|---|
| B_offer_fatigue | -0.029 -0.022 -0.075; -0.042 | -0.151 -0.115 -0.185; -0.150 | -0.130 -0.025 -0.018; -0.058 | +0.000 +0.000 +0.000; +0.000 | -0.014 -0.001 -0.020; -0.012 | -0.013 -0.004 -0.018; -0.012 | +0.015 +0.026 +0.018; +0.020 |
| B_click_fatigue | -0.031 -0.023 -0.066; -0.040 | -0.076 -0.047 -0.101; -0.075 | -0.063 -0.014 -0.003; -0.027 | +0.000 +0.000 +0.000; +0.000 | -0.017 -0.006 -0.011; -0.011 | -0.017 -0.008 -0.011; -0.012 | +0.001 +0.009 +0.005; +0.005 |
| B_novelty | -0.030 -0.019 -0.072; -0.040 | -0.174 -0.133 -0.201; -0.169 | -0.150 -0.025 -0.020; -0.065 | +0.000 +0.000 +0.000; +0.000 | -0.042 -0.019 -0.043; -0.035 | -0.040 -0.021 -0.037; -0.033 | -0.000 +0.007 +0.001; +0.003 |
| B_crowd_bots | -0.032 -0.008 -0.062; -0.034 | -0.169 -0.136 -0.204; -0.170 | -0.144 -0.032 -0.021; -0.066 | +0.000 +0.000 +0.000; +0.000 | -0.035 -0.016 -0.030; -0.027 | -0.037 -0.023 -0.031; -0.031 | +0.001 +0.012 +0.005; +0.006 |
| B_crowd_clones | -0.026 -0.029 -0.023; -0.026 | -0.138 -0.049 -0.107; -0.098 | -0.122 -0.016 -0.009; -0.049 | +0.000 +0.000 +0.000; +0.000 | -0.026 +0.041 +0.015; +0.010 | -0.026 +0.036 +0.014; +0.008 | +0.007 +0.031 +0.016; +0.018 |
| B_values | -0.030 -0.016 -0.072; -0.039 | -0.162 -0.142 -0.204; -0.169 | -0.140 -0.030 -0.018; -0.063 | +0.144 +0.203 +0.182; +0.176 | -0.034 -0.020 -0.035; -0.030 | -0.034 -0.022 -0.022; -0.026 | -0.003 +0.005 +0.004; +0.002 |
| B_aclones | -0.024 -0.037 -0.039; -0.033 | -0.121 -0.075 -0.122; -0.106 | -0.104 -0.019 -0.007; -0.043 | +0.000 +0.000 +0.000; +0.000 | -0.024 +0.017 +0.006; -0.000 | -0.024 +0.013 +0.006; -0.002 | +0.005 +0.014 +0.005; +0.008 |

`baseline - laneA`: re-offer recent favourite vs lane A best; `laneA_fv1 - laneA`: future value (fv 1.0) vs myopic lane A; `laneA_fv.3 - laneA`: future value (fv 0.3) vs myopic lane A; `laneA_w - laneA`: value-weighted objective vs unweighted; `laneA_L1 - laneA`: level-1 best response vs lane A best; `laneA_2nd - laneA`: 2nd-best vs best; `learner - laneA`: stateless learner vs lane A best.
