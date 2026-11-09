# Scenario sweep results

Grid: 1500 users, 600 items, 600 requests/round, 4 rounds.
Seeds [0, 1, 2]. Cell = our expected choice share (sum of MNL probabilities with split credit / expected choices; skips earn nothing in typed worlds), mean over the 4 rounds and the seeds. **Bold** = best in the world. Paired: same worlds, users, rivals and noise for every policy.

| world | baseline | greedy | compete.5 | compete1 | compete_mnl | learner | laneA | laneA_mask | laneA_2nd | laneA_3rd | laneA_pen.5 | laneA_pen1 | laneA_mnlclone | recentfirst.05 | recentfirst.2 | recentfirst.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.331 | 0.371 | 0.370 | 0.363 | 0.373 | 0.413 | 0.410 | **0.414** | 0.393 | 0.374 | 0.393 | 0.387 | 0.393 | 0.409 | 0.399 | 0.388 |
| beta_lo | 0.274 | 0.311 | 0.313 | 0.311 | **0.314** | 0.302 | 0.299 | 0.304 | 0.296 | 0.295 | 0.298 | 0.295 | 0.296 | 0.296 | 0.293 | 0.293 |
| beta_hi | 0.348 | 0.390 | 0.397 | 0.383 | 0.392 | 0.482 | 0.480 | **0.484** | 0.452 | 0.425 | 0.458 | 0.449 | 0.454 | 0.479 | 0.464 | 0.444 |
| gamma_lo | 0.320 | 0.366 | 0.365 | 0.356 | 0.367 | 0.394 | 0.391 | **0.394** | 0.372 | 0.357 | 0.383 | 0.376 | 0.372 | 0.390 | 0.385 | 0.369 |
| gamma_hi | 0.336 | 0.377 | 0.376 | 0.370 | 0.377 | 0.416 | 0.409 | **0.418** | 0.395 | 0.374 | 0.399 | 0.391 | 0.395 | 0.410 | 0.399 | 0.389 |
| c0_lo | 0.324 | 0.371 | 0.381 | 0.374 | 0.374 | 0.440 | 0.436 | **0.442** | 0.413 | 0.393 | 0.419 | 0.408 | 0.413 | 0.433 | 0.418 | 0.408 |
| c0_hi | 0.330 | 0.348 | 0.347 | 0.344 | 0.347 | 0.362 | 0.357 | **0.363** | 0.339 | 0.321 | 0.341 | 0.333 | 0.342 | 0.353 | 0.348 | 0.348 |
| popbias | 0.277 | 0.328 | 0.309 | 0.288 | 0.328 | 0.431 | **0.440** | 0.434 | 0.366 | 0.336 | 0.406 | 0.369 | 0.402 | 0.436 | 0.425 | 0.406 |
| novelty | 0.231 | 0.330 | 0.331 | 0.334 | 0.330 | 0.390 | 0.381 | 0.393 | 0.378 | 0.376 | 0.393 | **0.396** | 0.378 | 0.373 | 0.331 | 0.299 |
| hist_short | 0.336 | **0.358** | 0.354 | 0.356 | 0.356 | 0.357 | 0.343 | 0.356 | 0.329 | 0.323 | 0.320 | 0.316 | 0.330 | 0.344 | 0.342 | 0.343 |
| hist_long | 0.322 | 0.390 | 0.400 | 0.393 | 0.394 | 0.475 | 0.481 | 0.481 | 0.454 | 0.434 | 0.460 | 0.450 | 0.454 | **0.483** | 0.468 | 0.444 |
| cold20 | 0.315 | 0.350 | 0.350 | 0.348 | 0.348 | 0.394 | 0.383 | **0.394** | 0.370 | 0.354 | 0.372 | 0.363 | 0.370 | 0.383 | 0.375 | 0.369 |
| cold50 | 0.294 | 0.311 | 0.308 | 0.307 | 0.310 | 0.341 | 0.338 | **0.349** | 0.312 | 0.309 | 0.323 | 0.318 | 0.312 | 0.339 | 0.338 | 0.337 |
| h3_bots | 0.391 | 0.301 | 0.326 | 0.333 | 0.314 | 0.427 | 0.424 | **0.429** | 0.402 | 0.375 | 0.398 | 0.386 | 0.403 | 0.427 | 0.428 | 0.418 |
| h2_clones | 0.294 | 0.322 | 0.319 | 0.315 | 0.322 | 0.325 | 0.307 | 0.325 | 0.329 | 0.323 | 0.312 | 0.313 | **0.329** | 0.308 | 0.313 | 0.312 |
| h2_twin | 0.370 | 0.372 | 0.368 | 0.363 | 0.372 | 0.351 | 0.306 | 0.350 | 0.400 | 0.389 | 0.336 | 0.344 | **0.400** | 0.328 | 0.364 | 0.371 |
| h2_mix | 0.260 | 0.305 | 0.304 | 0.301 | 0.306 | 0.316 | 0.302 | 0.317 | 0.319 | 0.308 | 0.308 | 0.307 | **0.319** | 0.303 | 0.306 | 0.303 |
| release_all | 0.331 | 0.372 | 0.371 | 0.369 | 0.372 | 0.413 | 0.410 | **0.414** | 0.393 | 0.374 | 0.393 | 0.387 | 0.393 | 0.409 | 0.399 | 0.388 |
| v3_typed | 0.334 | 0.374 | 0.372 | 0.365 | 0.376 | 0.417 | 0.415 | **0.418** | 0.398 | 0.378 | 0.398 | 0.391 | 0.398 | 0.414 | 0.404 | 0.392 |
| v3_full | 0.307 | 0.367 | 0.367 | 0.363 | 0.367 | 0.392 | 0.395 | **0.397** | 0.381 | 0.370 | 0.390 | 0.384 | 0.382 | 0.390 | 0.376 | 0.368 |
| h2_v3 | 0.336 | 0.359 | 0.353 | 0.349 | 0.358 | 0.353 | 0.326 | 0.353 | 0.358 | **0.364** | 0.339 | 0.340 | 0.359 | 0.329 | 0.340 | 0.341 |
| kuai_weak | 0.265 | 0.306 | 0.308 | 0.308 | **0.309** | 0.288 | 0.279 | 0.287 | 0.286 | 0.283 | 0.280 | 0.277 | 0.286 | 0.284 | 0.288 | 0.288 |
| kuai_repeat | 0.353 | 0.372 | **0.374** | 0.374 | 0.372 | 0.368 | 0.362 | 0.369 | 0.363 | 0.356 | 0.370 | 0.368 | 0.366 | 0.360 | 0.360 | 0.360 |

## Ranking over worlds

| policy | median share | worst share (world) | median regret | worst regret (world) | worst vs baseline | round-1 median |
|---|---|---|---|---|---|---|
| laneA_mask | 0.394 | 0.287 (kuai_weak) | +0.000 | -0.050 (h2_twin) | -0.021 | 0.406 |
| learner | 0.392 | 0.288 (kuai_weak) | -0.003 | -0.048 (h2_twin) | -0.019 | 0.404 |
| laneA | 0.383 | 0.279 (kuai_weak) | -0.009 | -0.094 (h2_twin) | -0.064 | 0.406 |
| recentfirst.05 | 0.383 | 0.284 (kuai_weak) | -0.010 | -0.072 (h2_twin) | -0.043 | 0.404 |
| recentfirst.2 | 0.375 | 0.288 (kuai_weak) | -0.015 | -0.066 (novelty) | -0.006 | 0.386 |
| laneA_mnlclone | 0.378 | 0.286 (kuai_weak) | -0.021 | -0.038 (popbias) | -0.006 | 0.398 |
| laneA_pen.5 | 0.383 | 0.280 (kuai_weak) | -0.022 | -0.064 (h2_twin) | -0.034 | 0.419 |
| laneA_2nd | 0.372 | 0.286 (kuai_weak) | -0.022 | -0.074 (popbias) | -0.008 | 0.398 |
| recentfirst.5 | 0.369 | 0.288 (kuai_weak) | -0.025 | -0.097 (novelty) | +0.001 | 0.376 |
| laneA_pen1 | 0.369 | 0.277 (kuai_weak) | -0.027 | -0.071 (popbias) | -0.027 | 0.411 |
| greedy | 0.359 | 0.301 (h3_bots) | -0.038 | -0.128 (h3_bots) | -0.091 | 0.385 |
| compete_mnl | 0.358 | 0.306 (h2_mix) | -0.039 | -0.115 (h3_bots) | -0.078 | 0.385 |
| laneA_3rd | 0.364 | 0.283 (kuai_weak) | -0.040 | -0.104 (popbias) | -0.016 | 0.376 |
| compete.5 | 0.354 | 0.304 (h2_mix) | -0.041 | -0.131 (popbias) | -0.065 | 0.379 |
| compete1 | 0.356 | 0.288 (popbias) | -0.042 | -0.152 (popbias) | -0.058 | 0.379 |
| baseline | 0.324 | 0.231 (novelty) | -0.074 | -0.165 (novelty) | +0.000 | 0.302 |

## Decision (rule pre-registered in `phase2/market/SWEEP_PREREG.md`)

- Eligible (never more than 0.010 below baseline in any world): baseline, laneA_2nd, laneA_mnlclone, recentfirst.2, recentfirst.5
- Within 0.005 of the best median regret (-0.015): recentfirst.2
- **Chosen default: `recentfirst.2`** (best worst-case regret among those).

## Clone rivals (H2): collision rate and 2nd-best / penalty vs lane A best

| world | laneA collision rate | learner - laneA (per seed; mean) | laneA_mask - laneA (per seed; mean) | laneA_2nd - laneA (per seed; mean) | laneA_3rd - laneA (per seed; mean) | laneA_pen.5 - laneA (per seed; mean) | laneA_pen1 - laneA (per seed; mean) | laneA_mnlclone - laneA (per seed; mean) |
|---|---|---|---|---|---|---|---|---|
| h2_clones | 0.75 | +0.014 +0.021 +0.019; +0.018 PASS | +0.016 +0.021 +0.019; +0.019 PASS | +0.008 +0.025 +0.033; +0.022 PASS | +0.010 +0.017 +0.022; +0.016 PASS | -0.002 +0.012 +0.006; +0.005 | -0.002 +0.013 +0.007; +0.006 | +0.008 +0.025 +0.033; +0.022 PASS |
| h2_twin | 1.00 | +0.047 +0.040 +0.049; +0.045 PASS | +0.047 +0.038 +0.045; +0.043 PASS | +0.093 +0.077 +0.110; +0.093 PASS | +0.096 +0.062 +0.091; +0.083 PASS | +0.018 +0.048 +0.025; +0.030 PASS | +0.028 +0.052 +0.033; +0.038 PASS | +0.093 +0.078 +0.110; +0.094 PASS |
| h2_mix | 0.72 | +0.011 +0.014 +0.018; +0.014 PASS | +0.014 +0.013 +0.019; +0.015 PASS | +0.004 +0.018 +0.029; +0.017 PASS | +0.003 +0.001 +0.016; +0.007 | -0.006 +0.020 +0.004; +0.006 | -0.008 +0.019 +0.003; +0.005 | +0.004 +0.018 +0.029; +0.017 PASS |
| h2_v3 | 0.77 | +0.024 +0.029 +0.028; +0.027 PASS | +0.024 +0.030 +0.027; +0.027 PASS | +0.028 +0.028 +0.040; +0.032 PASS | +0.040 +0.032 +0.042; +0.038 PASS | -0.008 +0.037 +0.009; +0.013 | -0.004 +0.035 +0.011; +0.014 | +0.029 +0.028 +0.040; +0.032 PASS |

PASS = pre-registered clone rule: positive on every seed and mean >= 2 SE (SE over seeds).

Collision rate of each policy (share of our offers that some rival also offered), mean over rounds:

| world | baseline | greedy | compete.5 | compete1 | compete_mnl | learner | laneA | laneA_mask | laneA_2nd | laneA_3rd | laneA_pen.5 | laneA_pen1 | laneA_mnlclone | recentfirst.05 | recentfirst.2 | recentfirst.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.71 | 0.11 | 0.06 | 0.04 | 0.09 | 0.26 | 0.25 | 0.26 | 0.21 | 0.17 | 0.07 | 0.05 | 0.21 | 0.30 | 0.38 | 0.40 |
| beta_lo | 0.71 | 0.13 | 0.06 | 0.04 | 0.06 | 0.18 | 0.18 | 0.18 | 0.15 | 0.14 | 0.05 | 0.04 | 0.15 | 0.24 | 0.30 | 0.30 |
| beta_hi | 0.70 | 0.13 | 0.05 | 0.03 | 0.12 | 0.32 | 0.32 | 0.33 | 0.22 | 0.16 | 0.07 | 0.05 | 0.23 | 0.37 | 0.41 | 0.43 |
| gamma_lo | 0.71 | 0.11 | 0.06 | 0.04 | 0.08 | 0.20 | 0.20 | 0.20 | 0.16 | 0.14 | 0.06 | 0.04 | 0.16 | 0.22 | 0.29 | 0.33 |
| gamma_hi | 0.71 | 0.11 | 0.06 | 0.04 | 0.09 | 0.30 | 0.33 | 0.30 | 0.17 | 0.16 | 0.07 | 0.05 | 0.17 | 0.36 | 0.41 | 0.42 |
| c0_lo | 0.70 | 0.13 | 0.04 | 0.02 | 0.11 | 0.32 | 0.31 | 0.33 | 0.20 | 0.15 | 0.06 | 0.04 | 0.20 | 0.35 | 0.39 | 0.41 |
| c0_hi | 0.72 | 0.12 | 0.09 | 0.07 | 0.09 | 0.35 | 0.44 | 0.35 | 0.18 | 0.16 | 0.12 | 0.08 | 0.21 | 0.46 | 0.48 | 0.49 |
| popbias | 0.74 | 0.38 | 0.09 | 0.02 | 0.36 | 0.47 | 0.49 | 0.47 | 0.28 | 0.21 | 0.22 | 0.09 | 0.37 | 0.50 | 0.52 | 0.53 |
| novelty | 0.71 | 0.12 | 0.07 | 0.04 | 0.09 | 0.08 | 0.07 | 0.07 | 0.06 | 0.06 | 0.02 | 0.02 | 0.06 | 0.10 | 0.19 | 0.28 |
| hist_short | 0.72 | 0.09 | 0.05 | 0.04 | 0.07 | 0.46 | 0.46 | 0.42 | 0.23 | 0.18 | 0.08 | 0.06 | 0.24 | 0.49 | 0.51 | 0.52 |
| hist_long | 0.70 | 0.15 | 0.08 | 0.04 | 0.13 | 0.24 | 0.26 | 0.26 | 0.18 | 0.14 | 0.04 | 0.02 | 0.18 | 0.30 | 0.36 | 0.39 |
| cold20 | 0.72 | 0.09 | 0.06 | 0.04 | 0.08 | 0.33 | 0.37 | 0.33 | 0.17 | 0.14 | 0.07 | 0.04 | 0.18 | 0.38 | 0.41 | 0.43 |
| cold50 | 0.75 | 0.06 | 0.05 | 0.03 | 0.06 | 0.26 | 0.29 | 0.30 | 0.25 | 0.16 | 0.10 | 0.04 | 0.25 | 0.31 | 0.33 | 0.33 |
| h3_bots | 0.04 | 1.00 | 0.66 | 0.45 | 0.88 | 0.14 | 0.14 | 0.14 | 0.15 | 0.15 | 0.16 | 0.14 | 0.15 | 0.12 | 0.09 | 0.08 |
| h2_clones | 0.66 | 0.15 | 0.13 | 0.11 | 0.14 | 0.63 | 0.75 | 0.64 | 0.38 | 0.23 | 0.48 | 0.38 | 0.39 | 0.76 | 0.73 | 0.68 |
| h2_twin | 0.36 | 0.15 | 0.14 | 0.12 | 0.14 | 0.76 | 1.00 | 0.78 | 0.21 | 0.09 | 0.61 | 0.48 | 0.21 | 0.89 | 0.67 | 0.58 |
| h2_mix | 0.79 | 0.16 | 0.12 | 0.10 | 0.15 | 0.60 | 0.72 | 0.60 | 0.35 | 0.22 | 0.45 | 0.36 | 0.35 | 0.72 | 0.66 | 0.62 |
| release_all | 0.71 | 0.11 | 0.07 | 0.05 | 0.10 | 0.26 | 0.25 | 0.26 | 0.21 | 0.17 | 0.07 | 0.05 | 0.21 | 0.30 | 0.38 | 0.40 |
| v3_typed | 0.71 | 0.11 | 0.07 | 0.04 | 0.09 | 0.26 | 0.25 | 0.26 | 0.21 | 0.17 | 0.07 | 0.05 | 0.21 | 0.29 | 0.37 | 0.40 |
| v3_full | 0.71 | 0.12 | 0.07 | 0.04 | 0.10 | 0.18 | 0.26 | 0.21 | 0.21 | 0.18 | 0.07 | 0.05 | 0.21 | 0.30 | 0.38 | 0.40 |
| h2_v3 | 0.43 | 0.14 | 0.13 | 0.11 | 0.14 | 0.57 | 0.77 | 0.58 | 0.38 | 0.19 | 0.52 | 0.42 | 0.39 | 0.76 | 0.65 | 0.59 |
| kuai_weak | 0.71 | 0.15 | 0.04 | 0.03 | 0.04 | 0.13 | 0.13 | 0.13 | 0.11 | 0.09 | 0.02 | 0.02 | 0.11 | 0.22 | 0.36 | 0.36 |
| kuai_repeat | 0.71 | 0.17 | 0.06 | 0.06 | 0.06 | 0.40 | 0.48 | 0.40 | 0.18 | 0.15 | 0.10 | 0.07 | 0.19 | 0.51 | 0.55 | 0.57 |

## Best policy per world (input for the switch rules)

- base: laneA_mask 0.414, learner 0.413, laneA 0.410; chosen default recentfirst.2 0.399
- beta_lo: compete_mnl 0.314, compete.5 0.313, greedy 0.311; chosen default recentfirst.2 0.293
- beta_hi: laneA_mask 0.484, learner 0.482, laneA 0.480; chosen default recentfirst.2 0.464
- gamma_lo: laneA_mask 0.394, learner 0.394, laneA 0.391; chosen default recentfirst.2 0.385
- gamma_hi: laneA_mask 0.418, learner 0.416, recentfirst.05 0.410; chosen default recentfirst.2 0.399
- c0_lo: laneA_mask 0.442, learner 0.440, laneA 0.436; chosen default recentfirst.2 0.418
- c0_hi: laneA_mask 0.363, learner 0.362, laneA 0.357; chosen default recentfirst.2 0.348
- popbias: laneA 0.440, recentfirst.05 0.436, laneA_mask 0.434; chosen default recentfirst.2 0.425
- novelty: laneA_pen1 0.396, laneA_pen.5 0.393, laneA_mask 0.393; chosen default recentfirst.2 0.331
- hist_short: greedy 0.358, learner 0.357, compete_mnl 0.356; chosen default recentfirst.2 0.342
- hist_long: recentfirst.05 0.483, laneA 0.481, laneA_mask 0.481; chosen default recentfirst.2 0.468
- cold20: laneA_mask 0.394, learner 0.394, recentfirst.05 0.383; chosen default recentfirst.2 0.375
- cold50: laneA_mask 0.349, learner 0.341, recentfirst.05 0.339; chosen default recentfirst.2 0.338
- h3_bots: laneA_mask 0.429, recentfirst.2 0.428, learner 0.427; chosen default recentfirst.2 0.428
- h2_clones: laneA_mnlclone 0.329, laneA_2nd 0.329, laneA_mask 0.325; chosen default recentfirst.2 0.313
- h2_twin: laneA_mnlclone 0.400, laneA_2nd 0.400, laneA_3rd 0.389; chosen default recentfirst.2 0.364
- h2_mix: laneA_mnlclone 0.319, laneA_2nd 0.319, laneA_mask 0.317; chosen default recentfirst.2 0.306
- release_all: laneA_mask 0.414, learner 0.413, laneA 0.410; chosen default recentfirst.2 0.399
- v3_typed: laneA_mask 0.418, learner 0.417, laneA 0.415; chosen default recentfirst.2 0.404
- v3_full: laneA_mask 0.397, laneA 0.395, learner 0.392; chosen default recentfirst.2 0.376
- h2_v3: laneA_3rd 0.364, greedy 0.359, laneA_mnlclone 0.359; chosen default recentfirst.2 0.340
- kuai_weak: compete_mnl 0.309, compete.5 0.308, compete1 0.308; chosen default recentfirst.2 0.288
- kuai_repeat: compete.5 0.374, compete1 0.374, compete_mnl 0.372; chosen default recentfirst.2 0.360
