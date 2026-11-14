# Scenario sweep results

Grid: 1500 users, 600 items, 600 requests/round, 4 rounds.
Seeds [0, 1, 2]. Cell = our expected choice share (sum of MNL probabilities with split credit / expected choices; skips earn nothing in typed worlds), mean over the 4 rounds and the seeds. **Bold** = best in the world. Paired: same worlds, users, rivals and noise for every policy.

| world | baseline | greedy | compete.5 | compete1 | compete_mnl | learner | laneA | laneA_mask | laneA_2nd | laneA_3rd | laneA_pen.5 | laneA_pen1 | laneA_mnlclone |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.331 | 0.371 | 0.370 | 0.363 | 0.373 | 0.413 | 0.410 | **0.414** | 0.393 | 0.374 | 0.393 | 0.387 | 0.393 |
| beta_lo | 0.274 | 0.170 | 0.170 | 0.170 | 0.169 | 0.302 | 0.299 | **0.304** | 0.296 | 0.295 | 0.298 | 0.295 | 0.296 |
| beta_hi | 0.348 | 0.390 | 0.397 | 0.383 | 0.392 | 0.482 | 0.480 | **0.484** | 0.452 | 0.425 | 0.458 | 0.449 | 0.454 |
| gamma_lo | 0.320 | 0.366 | 0.365 | 0.356 | 0.367 | 0.394 | 0.391 | **0.394** | 0.372 | 0.357 | 0.383 | 0.376 | 0.372 |
| gamma_hi | 0.336 | 0.377 | 0.376 | 0.370 | 0.377 | 0.416 | 0.409 | **0.418** | 0.395 | 0.374 | 0.399 | 0.391 | 0.395 |
| c0_lo | 0.324 | 0.371 | 0.381 | 0.374 | 0.374 | 0.440 | 0.436 | **0.442** | 0.413 | 0.393 | 0.419 | 0.408 | 0.413 |
| c0_hi | 0.330 | 0.077 | 0.077 | 0.077 | 0.072 | 0.362 | 0.357 | **0.363** | 0.339 | 0.321 | 0.341 | 0.333 | 0.342 |
| popbias | 0.277 | 0.328 | 0.309 | 0.288 | 0.328 | 0.431 | **0.440** | 0.434 | 0.366 | 0.336 | 0.406 | 0.369 | 0.402 |
| novelty | 0.231 | 0.330 | 0.331 | 0.334 | 0.330 | 0.390 | 0.381 | 0.393 | 0.378 | 0.376 | 0.393 | **0.396** | 0.378 |
| hist_short | 0.336 | **0.358** | 0.354 | 0.356 | 0.356 | 0.357 | 0.343 | 0.356 | 0.329 | 0.323 | 0.320 | 0.316 | 0.330 |
| hist_long | 0.322 | 0.390 | 0.400 | 0.393 | 0.394 | 0.475 | **0.481** | 0.481 | 0.454 | 0.434 | 0.460 | 0.450 | 0.454 |
| cold20 | 0.315 | 0.350 | 0.350 | 0.348 | 0.348 | 0.394 | 0.383 | **0.394** | 0.370 | 0.354 | 0.372 | 0.363 | 0.370 |
| cold50 | 0.294 | 0.311 | 0.308 | 0.307 | 0.310 | 0.341 | 0.338 | **0.349** | 0.312 | 0.309 | 0.323 | 0.318 | 0.312 |
| h3_bots | 0.391 | 0.301 | 0.326 | 0.333 | 0.314 | 0.427 | 0.424 | **0.429** | 0.402 | 0.375 | 0.398 | 0.386 | 0.403 |
| h2_clones | 0.294 | 0.322 | 0.319 | 0.315 | 0.322 | 0.325 | 0.307 | 0.325 | 0.329 | 0.323 | 0.312 | 0.313 | **0.329** |
| h2_twin | 0.370 | 0.372 | 0.368 | 0.363 | 0.372 | 0.351 | 0.306 | 0.350 | 0.400 | 0.389 | 0.336 | 0.344 | **0.400** |
| h2_mix | 0.260 | 0.305 | 0.304 | 0.301 | 0.306 | 0.316 | 0.302 | 0.317 | 0.319 | 0.308 | 0.308 | 0.307 | **0.319** |
| release_all | 0.331 | 0.372 | 0.371 | 0.369 | 0.372 | 0.413 | 0.410 | **0.414** | 0.393 | 0.374 | 0.393 | 0.387 | 0.393 |
| v3_typed | 0.334 | 0.374 | 0.372 | 0.365 | 0.376 | 0.417 | 0.415 | **0.418** | 0.398 | 0.378 | 0.398 | 0.391 | 0.398 |
| v3_full | 0.307 | 0.367 | 0.367 | 0.363 | 0.367 | 0.392 | 0.395 | **0.397** | 0.381 | 0.370 | 0.390 | 0.384 | 0.382 |
| h2_v3 | 0.336 | 0.359 | 0.353 | 0.349 | 0.358 | 0.353 | 0.326 | 0.353 | 0.358 | **0.364** | 0.339 | 0.340 | 0.359 |

## Ranking over worlds

| policy | median share | worst share (world) | median regret | worst regret (world) | worst vs baseline | round-1 median |
|---|---|---|---|---|---|---|
| laneA_mask | 0.394 | 0.304 (beta_lo) | +0.000 | -0.050 (h2_twin) | -0.021 | 0.421 |
| learner | 0.394 | 0.302 (beta_lo) | -0.002 | -0.048 (h2_twin) | -0.019 | 0.418 |
| laneA | 0.391 | 0.299 (beta_lo) | -0.006 | -0.094 (h2_twin) | -0.064 | 0.421 |
| laneA_mnlclone | 0.382 | 0.296 (beta_lo) | -0.021 | -0.038 (popbias) | -0.006 | 0.399 |
| laneA_pen.5 | 0.390 | 0.298 (beta_lo) | -0.021 | -0.064 (h2_twin) | -0.034 | 0.421 |
| laneA_2nd | 0.378 | 0.296 (beta_lo) | -0.022 | -0.074 (popbias) | -0.008 | 0.399 |
| laneA_pen1 | 0.376 | 0.295 (beta_lo) | -0.027 | -0.071 (popbias) | -0.027 | 0.416 |
| laneA_3rd | 0.370 | 0.295 (beta_lo) | -0.040 | -0.104 (popbias) | -0.016 | 0.391 |
| compete_mnl | 0.358 | 0.072 (c0_hi) | -0.042 | -0.291 (c0_hi) | -0.258 | 0.393 |
| greedy | 0.359 | 0.077 (c0_hi) | -0.043 | -0.286 (c0_hi) | -0.253 | 0.390 |
| compete.5 | 0.354 | 0.077 (c0_hi) | -0.044 | -0.286 (c0_hi) | -0.253 | 0.389 |
| compete1 | 0.356 | 0.077 (c0_hi) | -0.048 | -0.286 (c0_hi) | -0.253 | 0.383 |
| baseline | 0.324 | 0.231 (novelty) | -0.079 | -0.165 (novelty) | +0.000 | 0.302 |

## Decision (rule pre-registered in `phase2/market/SWEEP_PREREG.md`)

- Eligible (never more than 0.010 below baseline in any world): baseline, laneA_2nd, laneA_mnlclone
- Within 0.005 of the best median regret (-0.021): laneA_2nd, laneA_mnlclone
- **Chosen default: `laneA_mnlclone`** (best worst-case regret among those).

## Clone rivals (H2): collision rate and 2nd-best / penalty vs lane A best

| world | laneA collision rate | learner - laneA (per seed; mean) | laneA_mask - laneA (per seed; mean) | laneA_2nd - laneA (per seed; mean) | laneA_3rd - laneA (per seed; mean) | laneA_pen.5 - laneA (per seed; mean) | laneA_pen1 - laneA (per seed; mean) | laneA_mnlclone - laneA (per seed; mean) |
|---|---|---|---|---|---|---|---|---|
| h2_clones | 0.75 | +0.014 +0.021 +0.019; +0.018 PASS | +0.016 +0.021 +0.019; +0.019 PASS | +0.008 +0.025 +0.033; +0.022 PASS | +0.010 +0.017 +0.022; +0.016 PASS | -0.002 +0.012 +0.006; +0.005 | -0.002 +0.013 +0.007; +0.006 | +0.008 +0.025 +0.033; +0.022 PASS |
| h2_twin | 1.00 | +0.047 +0.040 +0.049; +0.045 PASS | +0.047 +0.038 +0.045; +0.043 PASS | +0.093 +0.077 +0.110; +0.093 PASS | +0.096 +0.062 +0.091; +0.083 PASS | +0.018 +0.048 +0.025; +0.030 PASS | +0.028 +0.052 +0.033; +0.038 PASS | +0.093 +0.078 +0.110; +0.094 PASS |
| h2_mix | 0.72 | +0.011 +0.014 +0.018; +0.014 PASS | +0.014 +0.013 +0.019; +0.015 PASS | +0.004 +0.018 +0.029; +0.017 PASS | +0.003 +0.001 +0.016; +0.007 | -0.006 +0.020 +0.004; +0.006 | -0.008 +0.019 +0.003; +0.005 | +0.004 +0.018 +0.029; +0.017 PASS |
| h2_v3 | 0.77 | +0.024 +0.029 +0.028; +0.027 PASS | +0.024 +0.030 +0.027; +0.027 PASS | +0.028 +0.028 +0.040; +0.032 PASS | +0.040 +0.032 +0.042; +0.038 PASS | -0.008 +0.037 +0.009; +0.013 | -0.004 +0.035 +0.011; +0.014 | +0.029 +0.028 +0.040; +0.032 PASS |

PASS = pre-registered clone rule: positive on every seed and mean >= 2 SE (SE over seeds).

Collision rate of each policy (share of our offers that some rival also offered), mean over rounds:

| world | baseline | greedy | compete.5 | compete1 | compete_mnl | learner | laneA | laneA_mask | laneA_2nd | laneA_3rd | laneA_pen.5 | laneA_pen1 | laneA_mnlclone |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.71 | 0.11 | 0.06 | 0.04 | 0.09 | 0.26 | 0.25 | 0.26 | 0.21 | 0.17 | 0.07 | 0.05 | 0.21 |
| beta_lo | 0.71 | 0.00 | 0.00 | 0.00 | 0.01 | 0.18 | 0.18 | 0.18 | 0.15 | 0.14 | 0.05 | 0.04 | 0.15 |
| beta_hi | 0.70 | 0.13 | 0.05 | 0.03 | 0.12 | 0.32 | 0.32 | 0.33 | 0.22 | 0.16 | 0.07 | 0.05 | 0.23 |
| gamma_lo | 0.71 | 0.11 | 0.06 | 0.04 | 0.08 | 0.20 | 0.20 | 0.20 | 0.16 | 0.14 | 0.06 | 0.04 | 0.16 |
| gamma_hi | 0.71 | 0.11 | 0.06 | 0.04 | 0.09 | 0.30 | 0.33 | 0.30 | 0.17 | 0.16 | 0.07 | 0.05 | 0.17 |
| c0_lo | 0.70 | 0.13 | 0.04 | 0.02 | 0.11 | 0.32 | 0.31 | 0.33 | 0.20 | 0.15 | 0.06 | 0.04 | 0.20 |
| c0_hi | 0.72 | 0.00 | 0.00 | 0.00 | 0.01 | 0.35 | 0.44 | 0.35 | 0.18 | 0.16 | 0.12 | 0.08 | 0.21 |
| popbias | 0.74 | 0.38 | 0.09 | 0.02 | 0.36 | 0.47 | 0.49 | 0.47 | 0.28 | 0.21 | 0.22 | 0.09 | 0.37 |
| novelty | 0.71 | 0.12 | 0.07 | 0.04 | 0.09 | 0.08 | 0.07 | 0.07 | 0.06 | 0.06 | 0.02 | 0.02 | 0.06 |
| hist_short | 0.72 | 0.09 | 0.05 | 0.04 | 0.07 | 0.46 | 0.46 | 0.42 | 0.23 | 0.18 | 0.08 | 0.06 | 0.24 |
| hist_long | 0.70 | 0.15 | 0.08 | 0.04 | 0.13 | 0.24 | 0.26 | 0.26 | 0.18 | 0.14 | 0.04 | 0.02 | 0.18 |
| cold20 | 0.72 | 0.09 | 0.06 | 0.04 | 0.08 | 0.33 | 0.37 | 0.33 | 0.17 | 0.14 | 0.07 | 0.04 | 0.18 |
| cold50 | 0.75 | 0.06 | 0.05 | 0.03 | 0.06 | 0.26 | 0.29 | 0.30 | 0.25 | 0.16 | 0.10 | 0.04 | 0.25 |
| h3_bots | 0.04 | 1.00 | 0.66 | 0.45 | 0.88 | 0.14 | 0.14 | 0.14 | 0.15 | 0.15 | 0.16 | 0.14 | 0.15 |
| h2_clones | 0.66 | 0.15 | 0.13 | 0.11 | 0.14 | 0.63 | 0.75 | 0.64 | 0.38 | 0.23 | 0.48 | 0.38 | 0.39 |
| h2_twin | 0.36 | 0.15 | 0.14 | 0.12 | 0.14 | 0.76 | 1.00 | 0.78 | 0.21 | 0.09 | 0.61 | 0.48 | 0.21 |
| h2_mix | 0.79 | 0.16 | 0.12 | 0.10 | 0.15 | 0.60 | 0.72 | 0.60 | 0.35 | 0.22 | 0.45 | 0.36 | 0.35 |
| release_all | 0.71 | 0.11 | 0.07 | 0.05 | 0.10 | 0.26 | 0.25 | 0.26 | 0.21 | 0.17 | 0.07 | 0.05 | 0.21 |
| v3_typed | 0.71 | 0.11 | 0.07 | 0.04 | 0.09 | 0.26 | 0.25 | 0.26 | 0.21 | 0.17 | 0.07 | 0.05 | 0.21 |
| v3_full | 0.71 | 0.12 | 0.07 | 0.04 | 0.10 | 0.18 | 0.26 | 0.21 | 0.21 | 0.18 | 0.07 | 0.05 | 0.21 |
| h2_v3 | 0.43 | 0.14 | 0.13 | 0.11 | 0.14 | 0.57 | 0.77 | 0.58 | 0.38 | 0.19 | 0.52 | 0.42 | 0.39 |

## Best policy per world (input for the switch rules)

- base: laneA_mask 0.414, learner 0.413, laneA 0.410; chosen default laneA_mnlclone 0.393
- beta_lo: laneA_mask 0.304, learner 0.302, laneA 0.299; chosen default laneA_mnlclone 0.296
- beta_hi: laneA_mask 0.484, learner 0.482, laneA 0.480; chosen default laneA_mnlclone 0.454
- gamma_lo: laneA_mask 0.394, learner 0.394, laneA 0.391; chosen default laneA_mnlclone 0.372
- gamma_hi: laneA_mask 0.418, learner 0.416, laneA 0.409; chosen default laneA_mnlclone 0.395
- c0_lo: laneA_mask 0.442, learner 0.440, laneA 0.436; chosen default laneA_mnlclone 0.413
- c0_hi: laneA_mask 0.363, learner 0.362, laneA 0.357; chosen default laneA_mnlclone 0.342
- popbias: laneA 0.440, laneA_mask 0.434, learner 0.431; chosen default laneA_mnlclone 0.402
- novelty: laneA_pen1 0.396, laneA_pen.5 0.393, laneA_mask 0.393; chosen default laneA_mnlclone 0.378
- hist_short: greedy 0.358, learner 0.357, compete_mnl 0.356; chosen default laneA_mnlclone 0.330
- hist_long: laneA 0.481, laneA_mask 0.481, learner 0.475; chosen default laneA_mnlclone 0.454
- cold20: laneA_mask 0.394, learner 0.394, laneA 0.383; chosen default laneA_mnlclone 0.370
- cold50: laneA_mask 0.349, learner 0.341, laneA 0.338; chosen default laneA_mnlclone 0.312
- h3_bots: laneA_mask 0.429, learner 0.427, laneA 0.424; chosen default laneA_mnlclone 0.403
- h2_clones: laneA_mnlclone 0.329, laneA_2nd 0.329, laneA_mask 0.325; chosen default laneA_mnlclone 0.329
- h2_twin: laneA_mnlclone 0.400, laneA_2nd 0.400, laneA_3rd 0.389; chosen default laneA_mnlclone 0.400
- h2_mix: laneA_mnlclone 0.319, laneA_2nd 0.319, laneA_mask 0.317; chosen default laneA_mnlclone 0.319
- release_all: laneA_mask 0.414, learner 0.413, laneA 0.410; chosen default laneA_mnlclone 0.393
- v3_typed: laneA_mask 0.418, learner 0.417, laneA 0.415; chosen default laneA_mnlclone 0.398
- v3_full: laneA_mask 0.397, laneA 0.395, learner 0.392; chosen default laneA_mnlclone 0.382
- h2_v3: laneA_3rd 0.364, greedy 0.359, laneA_mnlclone 0.359; chosen default laneA_mnlclone 0.359
