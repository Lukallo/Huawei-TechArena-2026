# Scenario sweep results

Grid: 1500 users, 600 items, 600 requests/round, 4 rounds.
Seeds [3, 4, 5]. Cell = our expected choice share (sum of MNL probabilities with split credit / expected choices; skips earn nothing in typed worlds), mean over the 4 rounds and the seeds. **Bold** = best in the world. Paired: same worlds, users, rivals and noise for every policy.

| world | baseline | learner | laneA | laneA_mask | laneA_2nd | laneA_3rd | laneA_pen.5 | laneA_pen1 | laneA_mnlclone | recentfirst.05 | recentfirst.2 | recentfirst.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.320 | 0.422 | **0.424** | 0.424 | 0.392 | 0.373 | 0.402 | 0.394 | 0.393 | 0.411 | 0.396 | 0.389 |
| beta_lo | 0.271 | 0.299 | 0.294 | **0.300** | 0.295 | 0.294 | 0.295 | 0.290 | 0.295 | 0.293 | 0.290 | 0.289 |
| beta_hi | 0.350 | 0.485 | 0.484 | **0.487** | 0.450 | 0.425 | 0.456 | 0.439 | 0.452 | 0.478 | 0.457 | 0.440 |
| gamma_lo | 0.312 | 0.404 | 0.397 | **0.404** | 0.380 | 0.369 | 0.385 | 0.380 | 0.380 | 0.389 | 0.380 | 0.378 |
| gamma_hi | 0.330 | 0.421 | 0.418 | **0.422** | 0.396 | 0.381 | 0.400 | 0.393 | 0.397 | 0.413 | 0.403 | 0.396 |
| c0_lo | 0.323 | 0.432 | 0.427 | **0.433** | 0.410 | 0.399 | 0.412 | 0.405 | 0.410 | 0.427 | 0.413 | 0.402 |
| c0_hi | 0.328 | 0.367 | 0.361 | **0.369** | 0.350 | 0.339 | 0.354 | 0.351 | 0.352 | 0.360 | 0.360 | 0.358 |
| popbias | 0.284 | 0.429 | **0.434** | 0.431 | 0.370 | 0.334 | 0.387 | 0.356 | 0.394 | 0.433 | 0.421 | 0.399 |
| novelty | 0.226 | 0.374 | 0.357 | 0.376 | 0.375 | 0.385 | 0.401 | **0.401** | 0.375 | 0.345 | 0.310 | 0.296 |
| hist_short | 0.338 | 0.353 | 0.343 | **0.354** | 0.327 | 0.310 | 0.294 | 0.293 | 0.327 | 0.347 | 0.348 | 0.348 |
| hist_long | 0.322 | 0.474 | 0.479 | 0.475 | 0.451 | 0.436 | 0.460 | 0.449 | 0.451 | **0.479** | 0.467 | 0.445 |
| cold20 | 0.315 | 0.396 | 0.386 | **0.397** | 0.376 | 0.357 | 0.373 | 0.367 | 0.377 | 0.382 | 0.373 | 0.368 |
| cold50 | 0.293 | 0.343 | 0.334 | **0.343** | 0.314 | 0.306 | 0.324 | 0.313 | 0.317 | 0.334 | 0.328 | 0.329 |
| h3_bots | 0.387 | 0.438 | **0.440** | 0.440 | 0.400 | 0.380 | 0.404 | 0.394 | 0.402 | 0.434 | 0.424 | 0.418 |
| h2_clones | 0.301 | 0.352 | 0.337 | **0.353** | 0.346 | 0.340 | 0.353 | 0.352 | 0.346 | 0.320 | 0.311 | 0.309 |
| h2_twin | 0.326 | 0.342 | 0.303 | 0.341 | 0.376 | 0.364 | 0.342 | 0.344 | **0.377** | 0.314 | 0.323 | 0.327 |
| h2_mix | 0.250 | 0.331 | 0.321 | **0.332** | 0.323 | 0.315 | 0.331 | 0.329 | 0.324 | 0.307 | 0.297 | 0.295 |
| release_all | 0.320 | 0.422 | **0.424** | 0.424 | 0.392 | 0.373 | 0.402 | 0.394 | 0.393 | 0.411 | 0.396 | 0.389 |
| v3_typed | 0.323 | 0.427 | **0.429** | 0.429 | 0.394 | 0.375 | 0.406 | 0.398 | 0.395 | 0.416 | 0.399 | 0.391 |
| v3_full | 0.301 | 0.401 | 0.399 | **0.403** | 0.378 | 0.361 | 0.392 | 0.385 | 0.378 | 0.384 | 0.371 | 0.363 |
| h2_v3 | 0.304 | 0.365 | 0.335 | **0.366** | 0.358 | 0.351 | 0.364 | 0.362 | 0.358 | 0.318 | 0.309 | 0.309 |
| kuai_weak | 0.260 | 0.286 | 0.273 | 0.285 | **0.292** | 0.290 | 0.284 | 0.281 | **0.292** | 0.271 | 0.269 | 0.269 |
| kuai_repeat | 0.347 | 0.363 | 0.348 | 0.363 | 0.368 | 0.354 | 0.365 | 0.351 | **0.371** | 0.348 | 0.348 | 0.348 |

## Ranking over worlds

| policy | median share | worst share (world) | median regret | worst regret (world) | worst vs baseline | round-1 median |
|---|---|---|---|---|---|---|
| laneA_mask | 0.397 | 0.285 (kuai_weak) | +0.000 | -0.035 (h2_twin) | +0.015 | 0.407 |
| learner | 0.396 | 0.286 (kuai_weak) | -0.002 | -0.034 (h2_twin) | +0.015 | 0.404 |
| laneA | 0.386 | 0.273 (kuai_weak) | -0.008 | -0.073 (h2_twin) | -0.023 | 0.407 |
| recentfirst.05 | 0.382 | 0.271 (kuai_weak) | -0.013 | -0.062 (h2_twin) | -0.012 | 0.397 |
| laneA_pen.5 | 0.385 | 0.284 (kuai_weak) | -0.020 | -0.060 (hist_short) | -0.044 | 0.422 |
| recentfirst.2 | 0.371 | 0.269 (kuai_weak) | -0.024 | -0.091 (novelty) | -0.003 | 0.383 |
| laneA_mnlclone | 0.377 | 0.292 (kuai_weak) | -0.025 | -0.040 (popbias) | -0.011 | 0.397 |
| laneA_2nd | 0.376 | 0.292 (kuai_weak) | -0.025 | -0.064 (popbias) | -0.011 | 0.397 |
| laneA_pen1 | 0.367 | 0.281 (kuai_weak) | -0.029 | -0.079 (popbias) | -0.045 | 0.406 |
| recentfirst.5 | 0.363 | 0.269 (kuai_weak) | -0.034 | -0.105 (novelty) | +0.001 | 0.375 |
| laneA_3rd | 0.361 | 0.290 (kuai_weak) | -0.038 | -0.101 (popbias) | -0.028 | 0.378 |
| baseline | 0.320 | 0.226 (novelty) | -0.082 | -0.175 (novelty) | +0.000 | 0.295 |

## Decision (rule pre-registered in `phase2/market/SWEEP_PREREG.md`)

- Eligible (never more than 0.010 below baseline in any world): baseline, learner, laneA_mask, recentfirst.2, recentfirst.5
- Within 0.005 of the best median regret (+0.000): learner, laneA_mask
- **Chosen default: `learner`** (best worst-case regret among those).

## Clone rivals (H2): collision rate and 2nd-best / penalty vs lane A best

| world | laneA collision rate | learner - laneA (per seed; mean) | laneA_mask - laneA (per seed; mean) | laneA_2nd - laneA (per seed; mean) | laneA_3rd - laneA (per seed; mean) | laneA_pen.5 - laneA (per seed; mean) | laneA_pen1 - laneA (per seed; mean) | laneA_mnlclone - laneA (per seed; mean) |
|---|---|---|---|---|---|---|---|---|
| h2_clones | 0.75 | +0.016 +0.012 +0.018; +0.015 PASS | +0.016 +0.012 +0.018; +0.016 PASS | +0.010 -0.004 +0.020; +0.009 | +0.004 -0.010 +0.014; +0.003 | +0.014 +0.003 +0.030; +0.015 | +0.012 +0.003 +0.029; +0.014 | +0.011 -0.005 +0.021; +0.009 |
| h2_twin | 1.00 | +0.041 +0.037 +0.039; +0.039 PASS | +0.040 +0.035 +0.040; +0.038 PASS | +0.073 +0.070 +0.076; +0.073 PASS | +0.062 +0.059 +0.062; +0.061 PASS | +0.045 +0.022 +0.049; +0.039 PASS | +0.044 +0.027 +0.052; +0.041 PASS | +0.074 +0.069 +0.076; +0.073 PASS |
| h2_mix | 0.70 | +0.012 +0.009 +0.009; +0.010 PASS | +0.012 +0.010 +0.011; +0.011 PASS | +0.004 -0.005 +0.006; +0.002 | -0.003 -0.015 -0.002; -0.007 | +0.013 -0.001 +0.018; +0.010 | +0.009 -0.002 +0.015; +0.008 | +0.005 -0.004 +0.007; +0.003 |
| h2_v3 | 0.75 | +0.025 +0.028 +0.036; +0.030 PASS | +0.025 +0.028 +0.039; +0.031 PASS | +0.017 +0.017 +0.033; +0.022 PASS | +0.006 +0.015 +0.027; +0.016 PASS | +0.019 +0.023 +0.044; +0.029 PASS | +0.016 +0.023 +0.042; +0.027 PASS | +0.018 +0.017 +0.033; +0.023 PASS |

PASS = pre-registered clone rule: positive on every seed and mean >= 2 SE (SE over seeds).

Collision rate of each policy (share of our offers that some rival also offered), mean over rounds:

| world | baseline | learner | laneA | laneA_mask | laneA_2nd | laneA_3rd | laneA_pen.5 | laneA_pen1 | laneA_mnlclone | recentfirst.05 | recentfirst.2 | recentfirst.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.71 | 0.28 | 0.29 | 0.28 | 0.21 | 0.17 | 0.08 | 0.05 | 0.22 | 0.35 | 0.39 | 0.40 |
| beta_lo | 0.72 | 0.26 | 0.29 | 0.26 | 0.20 | 0.16 | 0.06 | 0.03 | 0.20 | 0.35 | 0.40 | 0.40 |
| beta_hi | 0.71 | 0.35 | 0.35 | 0.36 | 0.22 | 0.15 | 0.06 | 0.04 | 0.23 | 0.38 | 0.42 | 0.43 |
| gamma_lo | 0.71 | 0.35 | 0.39 | 0.35 | 0.18 | 0.15 | 0.06 | 0.05 | 0.18 | 0.42 | 0.44 | 0.45 |
| gamma_hi | 0.71 | 0.36 | 0.39 | 0.36 | 0.19 | 0.15 | 0.07 | 0.05 | 0.19 | 0.43 | 0.45 | 0.46 |
| c0_lo | 0.71 | 0.28 | 0.27 | 0.28 | 0.18 | 0.15 | 0.04 | 0.03 | 0.18 | 0.33 | 0.39 | 0.40 |
| c0_hi | 0.72 | 0.29 | 0.30 | 0.29 | 0.25 | 0.20 | 0.14 | 0.10 | 0.28 | 0.34 | 0.38 | 0.39 |
| popbias | 0.74 | 0.44 | 0.45 | 0.44 | 0.27 | 0.19 | 0.14 | 0.06 | 0.32 | 0.47 | 0.47 | 0.48 |
| novelty | 0.71 | 0.19 | 0.22 | 0.18 | 0.09 | 0.08 | 0.02 | 0.02 | 0.09 | 0.28 | 0.37 | 0.40 |
| hist_short | 0.72 | 0.42 | 0.48 | 0.43 | 0.20 | 0.18 | 0.03 | 0.03 | 0.20 | 0.54 | 0.54 | 0.54 |
| hist_long | 0.71 | 0.23 | 0.23 | 0.23 | 0.17 | 0.13 | 0.04 | 0.03 | 0.17 | 0.30 | 0.36 | 0.39 |
| cold20 | 0.73 | 0.25 | 0.27 | 0.25 | 0.14 | 0.14 | 0.07 | 0.04 | 0.14 | 0.31 | 0.35 | 0.36 |
| cold50 | 0.73 | 0.25 | 0.26 | 0.25 | 0.14 | 0.11 | 0.10 | 0.03 | 0.16 | 0.29 | 0.31 | 0.31 |
| h3_bots | 0.04 | 0.13 | 0.14 | 0.13 | 0.14 | 0.14 | 0.16 | 0.14 | 0.14 | 0.11 | 0.08 | 0.07 |
| h2_clones | 0.62 | 0.64 | 0.75 | 0.65 | 0.36 | 0.20 | 0.34 | 0.26 | 0.37 | 0.83 | 0.80 | 0.78 |
| h2_twin | 0.51 | 0.76 | 1.00 | 0.77 | 0.19 | 0.09 | 0.46 | 0.37 | 0.20 | 0.89 | 0.78 | 0.73 |
| h2_mix | 0.83 | 0.58 | 0.70 | 0.59 | 0.31 | 0.20 | 0.31 | 0.24 | 0.32 | 0.75 | 0.73 | 0.70 |
| release_all | 0.71 | 0.28 | 0.29 | 0.28 | 0.21 | 0.17 | 0.08 | 0.05 | 0.22 | 0.35 | 0.39 | 0.40 |
| v3_typed | 0.71 | 0.27 | 0.29 | 0.27 | 0.21 | 0.18 | 0.08 | 0.05 | 0.22 | 0.35 | 0.38 | 0.39 |
| v3_full | 0.72 | 0.21 | 0.31 | 0.21 | 0.21 | 0.17 | 0.08 | 0.05 | 0.21 | 0.36 | 0.40 | 0.41 |
| h2_v3 | 0.62 | 0.50 | 0.75 | 0.52 | 0.36 | 0.20 | 0.32 | 0.24 | 0.37 | 0.82 | 0.80 | 0.77 |
| kuai_weak | 0.72 | 0.39 | 0.51 | 0.40 | 0.20 | 0.15 | 0.06 | 0.05 | 0.20 | 0.57 | 0.57 | 0.57 |
| kuai_repeat | 0.72 | 0.53 | 0.69 | 0.54 | 0.12 | 0.12 | 0.08 | 0.06 | 0.13 | 0.69 | 0.69 | 0.69 |

## Best policy per world (input for the switch rules)

- base: laneA 0.424, laneA_mask 0.424, learner 0.422; chosen default learner 0.422
- beta_lo: laneA_mask 0.300, learner 0.299, laneA_pen.5 0.295; chosen default learner 0.299
- beta_hi: laneA_mask 0.487, learner 0.485, laneA 0.484; chosen default learner 0.485
- gamma_lo: laneA_mask 0.404, learner 0.404, laneA 0.397; chosen default learner 0.404
- gamma_hi: laneA_mask 0.422, learner 0.421, laneA 0.418; chosen default learner 0.421
- c0_lo: laneA_mask 0.433, learner 0.432, laneA 0.427; chosen default learner 0.432
- c0_hi: laneA_mask 0.369, learner 0.367, laneA 0.361; chosen default learner 0.367
- popbias: laneA 0.434, recentfirst.05 0.433, laneA_mask 0.431; chosen default learner 0.429
- novelty: laneA_pen1 0.401, laneA_pen.5 0.401, laneA_3rd 0.385; chosen default learner 0.374
- hist_short: laneA_mask 0.354, learner 0.353, recentfirst.5 0.348; chosen default learner 0.353
- hist_long: recentfirst.05 0.479, laneA 0.479, laneA_mask 0.475; chosen default learner 0.474
- cold20: laneA_mask 0.397, learner 0.396, laneA 0.386; chosen default learner 0.396
- cold50: laneA_mask 0.343, learner 0.343, recentfirst.05 0.334; chosen default learner 0.343
- h3_bots: laneA 0.440, laneA_mask 0.440, learner 0.438; chosen default learner 0.438
- h2_clones: laneA_mask 0.353, laneA_pen.5 0.353, learner 0.352; chosen default learner 0.352
- h2_twin: laneA_mnlclone 0.377, laneA_2nd 0.376, laneA_3rd 0.364; chosen default learner 0.342
- h2_mix: laneA_mask 0.332, laneA_pen.5 0.331, learner 0.331; chosen default learner 0.331
- release_all: laneA 0.424, laneA_mask 0.424, learner 0.422; chosen default learner 0.422
- v3_typed: laneA 0.429, laneA_mask 0.429, learner 0.427; chosen default learner 0.427
- v3_full: laneA_mask 0.403, learner 0.401, laneA 0.399; chosen default learner 0.401
- h2_v3: laneA_mask 0.366, learner 0.365, laneA_pen.5 0.364; chosen default learner 0.365
- kuai_weak: laneA_2nd 0.292, laneA_mnlclone 0.292, laneA_3rd 0.290; chosen default learner 0.286
- kuai_repeat: laneA_mnlclone 0.371, laneA_2nd 0.368, laneA_pen.5 0.365; chosen default learner 0.363
