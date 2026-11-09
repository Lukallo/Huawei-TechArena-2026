# Scenario sweep results

Grid: 1500 users, 600 items, 600 requests/round, 4 rounds.
Seeds [0, 1, 2]. Cell = our expected choice share (sum of MNL probabilities with split credit / expected choices; skips earn nothing in typed worlds), mean over the 4 rounds and the seeds. **Bold** = best in the world. Paired: same worlds, users, rivals and noise for every policy.

| world | baseline | greedy | compete.5 | compete1 | compete_mnl | learner | laneA | laneA_mask | laneA_2nd | laneA_3rd | laneA_pen.5 | laneA_pen1 | laneA_mnlclone | recentfirst.05 | recentfirst.2 | recentfirst.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.257 | 0.289 | 0.293 | 0.293 | 0.294 | 0.313 | 0.311 | 0.313 | 0.309 | 0.311 | 0.318 | **0.322** | 0.308 | 0.311 | 0.311 | 0.311 |
| beta_lo | 0.257 | 0.289 | 0.293 | 0.293 | 0.294 | 0.313 | 0.311 | 0.313 | 0.309 | 0.311 | 0.318 | **0.322** | 0.308 | 0.311 | 0.311 | 0.311 |
| beta_hi | 0.257 | 0.289 | 0.293 | 0.293 | 0.294 | 0.313 | 0.311 | 0.313 | 0.309 | 0.311 | 0.318 | **0.322** | 0.308 | 0.311 | 0.311 | 0.311 |
| gamma_lo | 0.257 | 0.289 | 0.293 | 0.293 | 0.294 | 0.313 | 0.311 | 0.313 | 0.309 | 0.311 | 0.318 | **0.322** | 0.308 | 0.311 | 0.311 | 0.311 |
| gamma_hi | 0.257 | 0.289 | 0.293 | 0.293 | 0.294 | 0.313 | 0.311 | 0.313 | 0.309 | 0.311 | 0.318 | **0.322** | 0.308 | 0.311 | 0.311 | 0.311 |
| c0_lo | 0.257 | 0.289 | 0.293 | 0.293 | 0.294 | 0.313 | 0.311 | 0.313 | 0.309 | 0.311 | 0.318 | **0.322** | 0.308 | 0.311 | 0.311 | 0.311 |
| c0_hi | 0.257 | 0.289 | 0.293 | 0.293 | 0.294 | 0.313 | 0.311 | 0.313 | 0.309 | 0.311 | 0.318 | **0.322** | 0.308 | 0.311 | 0.311 | 0.311 |
| popbias | 0.257 | 0.289 | 0.293 | 0.293 | 0.293 | 0.313 | 0.311 | 0.313 | 0.309 | 0.311 | 0.318 | **0.322** | 0.308 | 0.311 | 0.311 | 0.311 |
| novelty | 0.220 | 0.323 | 0.325 | 0.325 | 0.327 | 0.347 | 0.345 | 0.348 | 0.343 | 0.345 | 0.353 | **0.357** | 0.343 | 0.345 | 0.345 | 0.345 |
| hist_short | 0.257 | 0.289 | 0.293 | 0.293 | 0.294 | 0.313 | 0.311 | 0.313 | 0.309 | 0.311 | 0.318 | **0.322** | 0.308 | 0.311 | 0.311 | 0.311 |
| hist_long | 0.257 | 0.289 | 0.293 | 0.293 | 0.294 | 0.313 | 0.311 | 0.313 | 0.309 | 0.311 | 0.318 | **0.322** | 0.308 | 0.311 | 0.311 | 0.311 |
| cold20 | 0.257 | 0.289 | 0.293 | 0.293 | 0.294 | 0.313 | 0.311 | 0.313 | 0.309 | 0.311 | 0.318 | **0.322** | 0.308 | 0.311 | 0.311 | 0.311 |
| cold50 | 0.257 | 0.289 | 0.293 | 0.293 | 0.294 | 0.313 | 0.311 | 0.313 | 0.309 | 0.311 | 0.318 | **0.322** | 0.308 | 0.311 | 0.311 | 0.311 |
| h3_bots | **0.342** | 0.223 | 0.291 | 0.291 | 0.262 | 0.326 | 0.323 | 0.324 | 0.323 | 0.325 | 0.333 | 0.337 | 0.320 | 0.323 | 0.323 | 0.323 |
| h2_clones | **0.388** | 0.347 | 0.349 | 0.349 | 0.349 | 0.312 | 0.298 | 0.311 | 0.338 | 0.351 | 0.316 | 0.325 | 0.308 | 0.298 | 0.298 | 0.298 |
| h2_twin | **0.454** | 0.416 | 0.417 | 0.416 | 0.418 | 0.335 | 0.302 | 0.332 | 0.419 | 0.431 | 0.339 | 0.355 | 0.358 | 0.302 | 0.302 | 0.302 |
| h2_mix | 0.242 | 0.264 | 0.268 | 0.268 | 0.268 | 0.245 | 0.232 | 0.243 | 0.263 | **0.273** | 0.245 | 0.253 | 0.240 | 0.232 | 0.232 | 0.232 |
| release_all | 0.257 | 0.289 | 0.294 | 0.294 | 0.291 | 0.313 | 0.311 | 0.313 | 0.309 | 0.311 | 0.318 | **0.322** | 0.308 | 0.311 | 0.311 | 0.311 |
| v3_typed | 0.258 | 0.292 | 0.295 | 0.295 | 0.297 | 0.316 | 0.314 | 0.316 | 0.311 | 0.313 | 0.321 | **0.325** | 0.311 | 0.314 | 0.314 | 0.314 |
| v3_full | 0.233 | 0.307 | 0.312 | 0.312 | 0.311 | 0.333 | 0.331 | 0.333 | 0.332 | 0.332 | 0.338 | **0.341** | 0.329 | 0.331 | 0.331 | 0.331 |
| h2_v3 | 0.339 | 0.343 | 0.344 | 0.344 | 0.344 | 0.305 | 0.293 | 0.301 | 0.337 | **0.348** | 0.311 | 0.319 | 0.305 | 0.293 | 0.293 | 0.293 |
| kuai_weak | 0.257 | 0.289 | 0.293 | 0.293 | 0.294 | 0.313 | 0.311 | 0.313 | 0.309 | 0.311 | 0.318 | **0.322** | 0.308 | 0.311 | 0.311 | 0.311 |
| kuai_repeat | 0.257 | 0.289 | 0.293 | 0.293 | 0.293 | 0.313 | 0.311 | 0.313 | 0.309 | 0.311 | 0.318 | **0.322** | 0.308 | 0.311 | 0.311 | 0.311 |

## Ranking over worlds

| policy | median share | worst share (world) | median regret | worst regret (world) | worst vs baseline | round-1 median |
|---|---|---|---|---|---|---|
| laneA_pen1 | 0.322 | 0.253 (h2_mix) | +0.000 | -0.099 (h2_twin) | -0.099 | 0.349 |
| laneA_pen.5 | 0.318 | 0.245 (h2_mix) | -0.004 | -0.115 (h2_twin) | -0.115 | 0.345 |
| learner | 0.313 | 0.245 (h2_mix) | -0.009 | -0.119 (h2_twin) | -0.119 | 0.335 |
| laneA_mask | 0.313 | 0.243 (h2_mix) | -0.010 | -0.122 (h2_twin) | -0.122 | 0.336 |
| laneA | 0.311 | 0.232 (h2_mix) | -0.012 | -0.152 (h2_twin) | -0.152 | 0.336 |
| recentfirst.05 | 0.311 | 0.232 (h2_mix) | -0.012 | -0.152 (h2_twin) | -0.152 | 0.336 |
| recentfirst.2 | 0.311 | 0.232 (h2_mix) | -0.012 | -0.152 (h2_twin) | -0.152 | 0.336 |
| recentfirst.5 | 0.311 | 0.232 (h2_mix) | -0.012 | -0.152 (h2_twin) | -0.152 | 0.336 |
| laneA_3rd | 0.311 | 0.273 (h2_mix) | -0.012 | -0.037 (h2_clones) | -0.037 | 0.340 |
| laneA_2nd | 0.309 | 0.263 (h2_mix) | -0.014 | -0.050 (h2_clones) | -0.050 | 0.333 |
| laneA_mnlclone | 0.308 | 0.240 (h2_mix) | -0.014 | -0.096 (h2_twin) | -0.096 | 0.334 |
| compete_mnl | 0.294 | 0.262 (h3_bots) | -0.029 | -0.080 (h3_bots) | -0.080 | 0.324 |
| compete1 | 0.293 | 0.268 (h2_mix) | -0.029 | -0.051 (h3_bots) | -0.051 | 0.326 |
| compete.5 | 0.293 | 0.268 (h2_mix) | -0.029 | -0.051 (h3_bots) | -0.051 | 0.326 |
| greedy | 0.289 | 0.223 (h3_bots) | -0.034 | -0.119 (h3_bots) | -0.119 | 0.322 |
| baseline | 0.257 | 0.220 (novelty) | -0.065 | -0.137 (novelty) | +0.000 | 0.237 |

## Decision (rule pre-registered in `phase2/market/SWEEP_PREREG.md`)

- Eligible (never more than 0.010 below baseline in any world): baseline
- Within 0.005 of the best median regret (-0.065): baseline
- **Chosen default: `baseline`** (best worst-case regret among those).

## Clone rivals (H2): collision rate and 2nd-best / penalty vs lane A best

| world | laneA collision rate | learner - laneA (per seed; mean) | laneA_mask - laneA (per seed; mean) | laneA_2nd - laneA (per seed; mean) | laneA_3rd - laneA (per seed; mean) | laneA_pen.5 - laneA (per seed; mean) | laneA_pen1 - laneA (per seed; mean) | laneA_mnlclone - laneA (per seed; mean) |
|---|---|---|---|---|---|---|---|---|
| h2_clones | 0.70 | +0.014 +0.014 +0.015; +0.014 PASS | +0.012 +0.012 +0.014; +0.013 PASS | +0.038 +0.043 +0.038; +0.040 PASS | +0.051 +0.051 +0.056; +0.053 PASS | +0.018 +0.019 +0.019; +0.018 PASS | +0.026 +0.028 +0.027; +0.027 PASS | +0.010 +0.011 +0.009; +0.010 PASS |
| h2_twin | 1.00 | +0.034 +0.035 +0.033; +0.034 PASS | +0.030 +0.032 +0.031; +0.031 PASS | +0.115 +0.121 +0.117; +0.117 PASS | +0.127 +0.130 +0.130; +0.129 PASS | +0.036 +0.039 +0.037; +0.037 PASS | +0.049 +0.056 +0.054; +0.053 PASS | +0.053 +0.059 +0.057; +0.056 PASS |
| h2_mix | 0.64 | +0.012 +0.017 +0.009; +0.013 PASS | +0.011 +0.011 +0.010; +0.011 PASS | +0.032 +0.034 +0.026; +0.031 PASS | +0.040 +0.045 +0.037; +0.040 PASS | +0.011 +0.016 +0.011; +0.013 PASS | +0.018 +0.025 +0.019; +0.021 PASS | +0.009 +0.011 +0.004; +0.008 PASS |
| h2_v3 | 0.69 | +0.018 +0.008 +0.009; +0.012 PASS | +0.008 +0.008 +0.009; +0.008 PASS | +0.049 +0.042 +0.040; +0.044 PASS | +0.056 +0.055 +0.053; +0.054 PASS | +0.019 +0.017 +0.018; +0.018 PASS | +0.027 +0.025 +0.025; +0.026 PASS | +0.013 +0.012 +0.010; +0.012 PASS |

PASS = pre-registered clone rule: positive on every seed and mean >= 2 SE (SE over seeds).

Collision rate of each policy (share of our offers that some rival also offered), mean over rounds:

| world | baseline | greedy | compete.5 | compete1 | compete_mnl | learner | laneA | laneA_mask | laneA_2nd | laneA_3rd | laneA_pen.5 | laneA_pen1 | laneA_mnlclone | recentfirst.05 | recentfirst.2 | recentfirst.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.06 | 0.05 | 0.05 | 0.04 | 0.04 | 0.04 | 0.03 | 0.05 | 0.05 | 0.05 | 0.05 |
| beta_lo | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.06 | 0.05 | 0.05 | 0.04 | 0.04 | 0.04 | 0.03 | 0.05 | 0.05 | 0.05 | 0.05 |
| beta_hi | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.06 | 0.05 | 0.05 | 0.04 | 0.04 | 0.04 | 0.03 | 0.05 | 0.05 | 0.05 | 0.05 |
| gamma_lo | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.06 | 0.05 | 0.05 | 0.04 | 0.04 | 0.04 | 0.03 | 0.05 | 0.05 | 0.05 | 0.05 |
| gamma_hi | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.06 | 0.05 | 0.05 | 0.04 | 0.04 | 0.04 | 0.03 | 0.05 | 0.05 | 0.05 | 0.05 |
| c0_lo | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.06 | 0.05 | 0.05 | 0.04 | 0.04 | 0.04 | 0.03 | 0.05 | 0.05 | 0.05 | 0.05 |
| c0_hi | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.06 | 0.05 | 0.05 | 0.04 | 0.04 | 0.04 | 0.03 | 0.05 | 0.05 | 0.05 | 0.05 |
| popbias | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.06 | 0.05 | 0.05 | 0.04 | 0.04 | 0.04 | 0.03 | 0.05 | 0.05 | 0.05 | 0.05 |
| novelty | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.06 | 0.05 | 0.05 | 0.04 | 0.04 | 0.04 | 0.03 | 0.05 | 0.05 | 0.05 | 0.05 |
| hist_short | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.06 | 0.05 | 0.05 | 0.04 | 0.04 | 0.04 | 0.03 | 0.05 | 0.05 | 0.05 | 0.05 |
| hist_long | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.06 | 0.05 | 0.05 | 0.04 | 0.04 | 0.04 | 0.03 | 0.05 | 0.05 | 0.05 | 0.05 |
| cold20 | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.06 | 0.05 | 0.05 | 0.04 | 0.04 | 0.04 | 0.03 | 0.05 | 0.05 | 0.05 | 0.05 |
| cold50 | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.06 | 0.05 | 0.05 | 0.04 | 0.04 | 0.04 | 0.03 | 0.05 | 0.05 | 0.05 | 0.05 |
| h3_bots | 0.03 | 1.00 | 0.25 | 0.25 | 0.62 | 0.10 | 0.12 | 0.11 | 0.07 | 0.06 | 0.07 | 0.05 | 0.11 | 0.12 | 0.12 | 0.12 |
| h2_clones | 0.00 | 0.13 | 0.05 | 0.05 | 0.11 | 0.57 | 0.70 | 0.58 | 0.27 | 0.16 | 0.60 | 0.53 | 0.55 | 0.70 | 0.70 | 0.70 |
| h2_twin | 0.00 | 0.10 | 0.05 | 0.05 | 0.09 | 0.80 | 1.00 | 0.82 | 0.18 | 0.08 | 0.82 | 0.74 | 0.58 | 1.00 | 1.00 | 1.00 |
| h2_mix | 0.68 | 0.10 | 0.03 | 0.03 | 0.07 | 0.52 | 0.64 | 0.53 | 0.19 | 0.09 | 0.56 | 0.49 | 0.49 | 0.64 | 0.64 | 0.64 |
| release_all | 0.69 | 0.13 | 0.04 | 0.04 | 0.12 | 0.06 | 0.05 | 0.05 | 0.04 | 0.04 | 0.04 | 0.03 | 0.05 | 0.05 | 0.05 | 0.05 |
| v3_typed | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.06 | 0.05 | 0.05 | 0.04 | 0.04 | 0.04 | 0.03 | 0.05 | 0.05 | 0.05 | 0.05 |
| v3_full | 0.69 | 0.14 | 0.04 | 0.04 | 0.10 | 0.06 | 0.05 | 0.05 | 0.04 | 0.04 | 0.04 | 0.03 | 0.05 | 0.05 | 0.05 | 0.05 |
| h2_v3 | 0.00 | 0.14 | 0.06 | 0.06 | 0.12 | 0.60 | 0.69 | 0.62 | 0.26 | 0.15 | 0.60 | 0.54 | 0.54 | 0.69 | 0.69 | 0.69 |
| kuai_weak | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.06 | 0.05 | 0.05 | 0.04 | 0.04 | 0.04 | 0.03 | 0.05 | 0.05 | 0.05 | 0.05 |
| kuai_repeat | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.06 | 0.05 | 0.05 | 0.04 | 0.04 | 0.04 | 0.03 | 0.05 | 0.05 | 0.05 | 0.05 |

## Best policy per world (input for the switch rules)

- base: laneA_pen1 0.322, laneA_pen.5 0.318, learner 0.313; chosen default baseline 0.257
- beta_lo: laneA_pen1 0.322, laneA_pen.5 0.318, learner 0.313; chosen default baseline 0.257
- beta_hi: laneA_pen1 0.322, laneA_pen.5 0.318, learner 0.313; chosen default baseline 0.257
- gamma_lo: laneA_pen1 0.322, laneA_pen.5 0.318, learner 0.313; chosen default baseline 0.257
- gamma_hi: laneA_pen1 0.322, laneA_pen.5 0.318, learner 0.313; chosen default baseline 0.257
- c0_lo: laneA_pen1 0.322, laneA_pen.5 0.318, learner 0.313; chosen default baseline 0.257
- c0_hi: laneA_pen1 0.322, laneA_pen.5 0.318, learner 0.313; chosen default baseline 0.257
- popbias: laneA_pen1 0.322, laneA_pen.5 0.318, learner 0.313; chosen default baseline 0.257
- novelty: laneA_pen1 0.357, laneA_pen.5 0.353, laneA_mask 0.348; chosen default baseline 0.220
- hist_short: laneA_pen1 0.322, laneA_pen.5 0.318, learner 0.313; chosen default baseline 0.257
- hist_long: laneA_pen1 0.322, laneA_pen.5 0.318, learner 0.313; chosen default baseline 0.257
- cold20: laneA_pen1 0.322, laneA_pen.5 0.318, learner 0.313; chosen default baseline 0.257
- cold50: laneA_pen1 0.322, laneA_pen.5 0.318, learner 0.313; chosen default baseline 0.257
- h3_bots: baseline 0.342, laneA_pen1 0.337, laneA_pen.5 0.333; chosen default baseline 0.342
- h2_clones: baseline 0.388, laneA_3rd 0.351, compete1 0.349; chosen default baseline 0.388
- h2_twin: baseline 0.454, laneA_3rd 0.431, laneA_2nd 0.419; chosen default baseline 0.454
- h2_mix: laneA_3rd 0.273, compete_mnl 0.268, compete1 0.268; chosen default baseline 0.242
- release_all: laneA_pen1 0.322, laneA_pen.5 0.318, learner 0.313; chosen default baseline 0.257
- v3_typed: laneA_pen1 0.325, laneA_pen.5 0.321, learner 0.316; chosen default baseline 0.258
- v3_full: laneA_pen1 0.341, laneA_pen.5 0.338, learner 0.333; chosen default baseline 0.233
- h2_v3: laneA_3rd 0.348, compete_mnl 0.344, compete.5 0.344; chosen default baseline 0.339
- kuai_weak: laneA_pen1 0.322, laneA_pen.5 0.318, learner 0.313; chosen default baseline 0.257
- kuai_repeat: laneA_pen1 0.322, laneA_pen.5 0.318, learner 0.313; chosen default baseline 0.257
