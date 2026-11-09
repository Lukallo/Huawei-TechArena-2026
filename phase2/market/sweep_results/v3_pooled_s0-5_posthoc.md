# Scenario sweep results: POOLED seeds 0-5 (POST HOC, not pre-registered; 9 policies shared by both halves)

Grid: 1500 users, 600 items, 600 requests/round, 4 rounds.
Seeds [0, 1, 2, 3, 4, 5]. Cell = our expected choice share (sum of MNL probabilities with split credit / expected choices; skips earn nothing in typed worlds), mean over the 4 rounds and the seeds. **Bold** = best in the world. Paired: same worlds, users, rivals and noise for every policy.

| world | baseline | learner | laneA | laneA_mask | laneA_2nd | laneA_3rd | laneA_pen.5 | laneA_pen1 | laneA_mnlclone |
|---|---|---|---|---|---|---|---|---|---|
| base | 0.326 | 0.418 | 0.417 | **0.419** | 0.392 | 0.374 | 0.398 | 0.390 | 0.393 |
| beta_lo | 0.273 | 0.301 | 0.296 | **0.302** | 0.296 | 0.295 | 0.297 | 0.292 | 0.296 |
| beta_hi | 0.349 | 0.483 | 0.482 | **0.485** | 0.451 | 0.425 | 0.457 | 0.444 | 0.453 |
| gamma_lo | 0.316 | 0.399 | 0.394 | **0.399** | 0.376 | 0.363 | 0.384 | 0.378 | 0.376 |
| gamma_hi | 0.333 | 0.419 | 0.414 | **0.420** | 0.396 | 0.378 | 0.399 | 0.392 | 0.396 |
| c0_lo | 0.324 | 0.436 | 0.432 | **0.437** | 0.412 | 0.396 | 0.416 | 0.407 | 0.412 |
| c0_hi | 0.329 | 0.365 | 0.359 | **0.366** | 0.344 | 0.330 | 0.348 | 0.342 | 0.347 |
| popbias | 0.281 | 0.430 | **0.437** | 0.433 | 0.368 | 0.335 | 0.396 | 0.362 | 0.398 |
| novelty | 0.228 | 0.382 | 0.369 | 0.384 | 0.376 | 0.381 | 0.397 | **0.399** | 0.376 |
| hist_short | 0.337 | **0.355** | 0.343 | 0.355 | 0.328 | 0.317 | 0.307 | 0.305 | 0.329 |
| hist_long | 0.322 | 0.476 | **0.481** | 0.479 | 0.453 | 0.435 | 0.460 | 0.450 | 0.453 |
| cold20 | 0.315 | 0.395 | 0.385 | **0.396** | 0.373 | 0.356 | 0.373 | 0.365 | 0.373 |
| cold50 | 0.293 | 0.342 | 0.336 | **0.346** | 0.313 | 0.308 | 0.324 | 0.315 | 0.315 |
| h3_bots | 0.389 | 0.433 | 0.432 | **0.434** | 0.401 | 0.378 | 0.401 | 0.390 | 0.403 |
| h2_clones | 0.297 | 0.339 | 0.322 | **0.339** | 0.337 | 0.332 | 0.332 | 0.332 | 0.338 |
| h2_twin | 0.348 | 0.347 | 0.305 | 0.346 | 0.388 | 0.377 | 0.339 | 0.344 | **0.388** |
| h2_mix | 0.255 | 0.324 | 0.311 | **0.325** | 0.321 | 0.311 | 0.319 | 0.318 | 0.321 |
| release_all | 0.326 | 0.418 | 0.417 | **0.419** | 0.392 | 0.374 | 0.398 | 0.390 | 0.393 |
| v3_typed | 0.329 | 0.422 | 0.422 | **0.424** | 0.396 | 0.377 | 0.402 | 0.394 | 0.397 |
| v3_full | 0.304 | 0.396 | 0.397 | **0.400** | 0.380 | 0.365 | 0.391 | 0.385 | 0.380 |
| h2_v3 | 0.320 | 0.359 | 0.331 | **0.360** | 0.358 | 0.358 | 0.351 | 0.351 | 0.358 |

## Ranking over worlds

| policy | median share | worst share (world) | median regret | worst regret (world) | worst vs baseline | round-1 median |
|---|---|---|---|---|---|---|
| laneA_mask | 0.399 | 0.302 (beta_lo) | +0.000 | -0.043 (h2_twin) | -0.003 | 0.417 |
| learner | 0.396 | 0.301 (beta_lo) | -0.001 | -0.041 (h2_twin) | -0.002 | 0.413 |
| laneA | 0.394 | 0.296 (beta_lo) | -0.006 | -0.084 (h2_twin) | -0.044 | 0.417 |
| laneA_pen.5 | 0.391 | 0.297 (beta_lo) | -0.021 | -0.049 (h2_twin) | -0.030 | 0.424 |
| laneA_mnlclone | 0.380 | 0.296 (beta_lo) | -0.024 | -0.039 (popbias) | -0.008 | 0.403 |
| laneA_2nd | 0.376 | 0.296 (beta_lo) | -0.024 | -0.069 (popbias) | -0.009 | 0.400 |
| laneA_pen1 | 0.378 | 0.292 (beta_lo) | -0.029 | -0.075 (popbias) | -0.033 | 0.411 |
| laneA_3rd | 0.365 | 0.295 (beta_lo) | -0.039 | -0.102 (popbias) | -0.021 | 0.387 |
| baseline | 0.322 | 0.228 (novelty) | -0.083 | -0.170 (novelty) | +0.000 | 0.300 |

## Decision (rule pre-registered in `phase2/market/SWEEP_PREREG.md`)

- Eligible (never more than 0.010 below baseline in any world): baseline, learner, laneA_mask, laneA_2nd, laneA_mnlclone
- Within 0.005 of the best median regret (+0.000): learner, laneA_mask
- **Chosen default: `learner`** (best worst-case regret among those).

## Clone rivals (H2): collision rate and 2nd-best / penalty vs lane A best

| world | laneA collision rate | learner - laneA (per seed; mean) | laneA_mask - laneA (per seed; mean) | laneA_2nd - laneA (per seed; mean) | laneA_3rd - laneA (per seed; mean) | laneA_pen.5 - laneA (per seed; mean) | laneA_pen1 - laneA (per seed; mean) | laneA_mnlclone - laneA (per seed; mean) |
|---|---|---|---|---|---|---|---|---|
| h2_clones | 0.75 | +0.014 +0.021 +0.019 +0.016 +0.012 +0.018; +0.017 PASS | +0.016 +0.021 +0.019 +0.016 +0.012 +0.018; +0.017 PASS | +0.008 +0.025 +0.033 +0.010 -0.004 +0.020; +0.015 | +0.010 +0.017 +0.022 +0.004 -0.010 +0.014; +0.010 | -0.002 +0.012 +0.006 +0.014 +0.003 +0.030; +0.010 | -0.002 +0.013 +0.007 +0.012 +0.003 +0.029; +0.010 | +0.008 +0.025 +0.033 +0.011 -0.005 +0.021; +0.016 |
| h2_twin | 1.00 | +0.047 +0.040 +0.049 +0.041 +0.037 +0.039; +0.042 PASS | +0.047 +0.038 +0.045 +0.040 +0.035 +0.040; +0.041 PASS | +0.093 +0.077 +0.110 +0.073 +0.070 +0.076; +0.083 PASS | +0.096 +0.062 +0.091 +0.062 +0.059 +0.062; +0.072 PASS | +0.018 +0.048 +0.025 +0.045 +0.022 +0.049; +0.034 PASS | +0.028 +0.052 +0.033 +0.044 +0.027 +0.052; +0.039 PASS | +0.093 +0.078 +0.110 +0.074 +0.069 +0.076; +0.084 PASS |
| h2_mix | 0.71 | +0.011 +0.014 +0.018 +0.012 +0.009 +0.009; +0.012 PASS | +0.014 +0.013 +0.019 +0.012 +0.010 +0.011; +0.013 PASS | +0.004 +0.018 +0.029 +0.004 -0.005 +0.006; +0.009 | +0.003 +0.001 +0.016 -0.003 -0.015 -0.002; +0.000 | -0.006 +0.020 +0.004 +0.013 -0.001 +0.018; +0.008 | -0.008 +0.019 +0.003 +0.009 -0.002 +0.015; +0.006 | +0.004 +0.018 +0.029 +0.005 -0.004 +0.007; +0.010 |
| h2_v3 | 0.76 | +0.024 +0.029 +0.028 +0.025 +0.028 +0.036; +0.029 PASS | +0.024 +0.030 +0.027 +0.025 +0.028 +0.039; +0.029 PASS | +0.028 +0.028 +0.040 +0.017 +0.017 +0.033; +0.027 PASS | +0.040 +0.032 +0.042 +0.006 +0.015 +0.027; +0.027 PASS | -0.008 +0.037 +0.009 +0.019 +0.023 +0.044; +0.021 | -0.004 +0.035 +0.011 +0.016 +0.023 +0.042; +0.021 | +0.029 +0.028 +0.040 +0.018 +0.017 +0.033; +0.027 PASS |

PASS = pre-registered clone rule: positive on every seed and mean >= 2 SE (SE over seeds).

Collision rate of each policy (share of our offers that some rival also offered), mean over rounds:

| world | baseline | learner | laneA | laneA_mask | laneA_2nd | laneA_3rd | laneA_pen.5 | laneA_pen1 | laneA_mnlclone |
|---|---|---|---|---|---|---|---|---|---|
| base | 0.71 | 0.27 | 0.27 | 0.27 | 0.21 | 0.17 | 0.08 | 0.05 | 0.21 |
| beta_lo | 0.72 | 0.22 | 0.24 | 0.22 | 0.17 | 0.15 | 0.05 | 0.04 | 0.17 |
| beta_hi | 0.71 | 0.34 | 0.33 | 0.34 | 0.22 | 0.16 | 0.07 | 0.04 | 0.23 |
| gamma_lo | 0.71 | 0.28 | 0.29 | 0.28 | 0.17 | 0.15 | 0.06 | 0.04 | 0.17 |
| gamma_hi | 0.71 | 0.33 | 0.36 | 0.33 | 0.18 | 0.15 | 0.07 | 0.05 | 0.18 |
| c0_lo | 0.71 | 0.30 | 0.29 | 0.30 | 0.19 | 0.15 | 0.05 | 0.03 | 0.19 |
| c0_hi | 0.72 | 0.32 | 0.37 | 0.32 | 0.22 | 0.18 | 0.13 | 0.09 | 0.24 |
| popbias | 0.74 | 0.45 | 0.47 | 0.46 | 0.27 | 0.20 | 0.18 | 0.07 | 0.35 |
| novelty | 0.71 | 0.13 | 0.15 | 0.13 | 0.08 | 0.07 | 0.02 | 0.02 | 0.08 |
| hist_short | 0.72 | 0.44 | 0.47 | 0.42 | 0.22 | 0.18 | 0.06 | 0.05 | 0.22 |
| hist_long | 0.71 | 0.25 | 0.26 | 0.26 | 0.19 | 0.14 | 0.04 | 0.02 | 0.19 |
| cold20 | 0.72 | 0.29 | 0.32 | 0.29 | 0.16 | 0.14 | 0.07 | 0.04 | 0.16 |
| cold50 | 0.74 | 0.25 | 0.27 | 0.27 | 0.19 | 0.13 | 0.10 | 0.04 | 0.20 |
| h3_bots | 0.04 | 0.13 | 0.14 | 0.13 | 0.15 | 0.14 | 0.16 | 0.14 | 0.15 |
| h2_clones | 0.64 | 0.63 | 0.75 | 0.64 | 0.37 | 0.21 | 0.41 | 0.32 | 0.38 |
| h2_twin | 0.43 | 0.76 | 1.00 | 0.78 | 0.20 | 0.09 | 0.53 | 0.42 | 0.21 |
| h2_mix | 0.81 | 0.59 | 0.71 | 0.59 | 0.33 | 0.21 | 0.38 | 0.30 | 0.34 |
| release_all | 0.71 | 0.27 | 0.27 | 0.27 | 0.21 | 0.17 | 0.08 | 0.05 | 0.21 |
| v3_typed | 0.71 | 0.27 | 0.27 | 0.27 | 0.21 | 0.17 | 0.08 | 0.05 | 0.21 |
| v3_full | 0.71 | 0.19 | 0.29 | 0.21 | 0.21 | 0.17 | 0.08 | 0.05 | 0.21 |
| h2_v3 | 0.53 | 0.54 | 0.76 | 0.55 | 0.37 | 0.20 | 0.42 | 0.33 | 0.38 |

## Best policy per world (input for the switch rules)

- base: laneA_mask 0.419, learner 0.418, laneA 0.417; chosen default learner 0.418
- beta_lo: laneA_mask 0.302, learner 0.301, laneA_pen.5 0.297; chosen default learner 0.301
- beta_hi: laneA_mask 0.485, learner 0.483, laneA 0.482; chosen default learner 0.483
- gamma_lo: laneA_mask 0.399, learner 0.399, laneA 0.394; chosen default learner 0.399
- gamma_hi: laneA_mask 0.420, learner 0.419, laneA 0.414; chosen default learner 0.419
- c0_lo: laneA_mask 0.437, learner 0.436, laneA 0.432; chosen default learner 0.436
- c0_hi: laneA_mask 0.366, learner 0.365, laneA 0.359; chosen default learner 0.365
- popbias: laneA 0.437, laneA_mask 0.433, learner 0.430; chosen default learner 0.430
- novelty: laneA_pen1 0.399, laneA_pen.5 0.397, laneA_mask 0.384; chosen default learner 0.382
- hist_short: learner 0.355, laneA_mask 0.355, laneA 0.343; chosen default learner 0.355
- hist_long: laneA 0.481, laneA_mask 0.479, learner 0.476; chosen default learner 0.476
- cold20: laneA_mask 0.396, learner 0.395, laneA 0.385; chosen default learner 0.395
- cold50: laneA_mask 0.346, learner 0.342, laneA 0.336; chosen default learner 0.342
- h3_bots: laneA_mask 0.434, learner 0.433, laneA 0.432; chosen default learner 0.433
- h2_clones: laneA_mask 0.339, learner 0.339, laneA_mnlclone 0.338; chosen default learner 0.339
- h2_twin: laneA_mnlclone 0.388, laneA_2nd 0.388, laneA_3rd 0.377; chosen default learner 0.347
- h2_mix: laneA_mask 0.325, learner 0.324, laneA_mnlclone 0.321; chosen default learner 0.324
- release_all: laneA_mask 0.419, learner 0.418, laneA 0.417; chosen default learner 0.418
- v3_typed: laneA_mask 0.424, learner 0.422, laneA 0.422; chosen default learner 0.422
- v3_full: laneA_mask 0.400, laneA 0.397, learner 0.396; chosen default learner 0.396
- h2_v3: laneA_mask 0.360, learner 0.359, laneA_mnlclone 0.358; chosen default learner 0.359
