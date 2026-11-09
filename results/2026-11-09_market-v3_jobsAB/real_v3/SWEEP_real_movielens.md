# Scenario sweep results

Grid: 1500 users, 600 items, 600 requests/round, 4 rounds.
Seeds [0, 1, 2]. Cell = our expected choice share (sum of MNL probabilities with split credit / expected choices; skips earn nothing in typed worlds), mean over the 4 rounds and the seeds. **Bold** = best in the world. Paired: same worlds, users, rivals and noise for every policy.

| world | baseline | greedy | compete.5 | compete1 | compete_mnl | learner | laneA | laneA_mask | laneA_2nd | laneA_3rd | laneA_pen.5 | laneA_pen1 | laneA_mnlclone | recentfirst.05 | recentfirst.2 | recentfirst.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.263 | 0.270 | 0.281 | 0.282 | 0.280 | 0.317 | 0.315 | 0.318 | 0.316 | 0.315 | 0.319 | **0.321** | 0.315 | 0.315 | 0.315 | 0.315 |
| beta_lo | 0.263 | 0.270 | 0.281 | 0.281 | 0.280 | 0.317 | 0.315 | 0.318 | 0.316 | 0.315 | 0.319 | **0.321** | 0.315 | 0.315 | 0.315 | 0.315 |
| beta_hi | 0.263 | 0.270 | 0.281 | 0.281 | 0.281 | 0.317 | 0.315 | 0.318 | 0.316 | 0.315 | 0.319 | **0.321** | 0.315 | 0.315 | 0.315 | 0.315 |
| gamma_lo | 0.263 | 0.270 | 0.281 | 0.281 | 0.280 | 0.317 | 0.315 | 0.318 | 0.316 | 0.315 | 0.319 | **0.321** | 0.315 | 0.315 | 0.315 | 0.315 |
| gamma_hi | 0.263 | 0.270 | 0.281 | 0.281 | 0.280 | 0.317 | 0.315 | 0.318 | 0.316 | 0.315 | 0.319 | **0.321** | 0.315 | 0.315 | 0.315 | 0.315 |
| c0_lo | 0.263 | 0.270 | 0.282 | 0.282 | 0.281 | 0.317 | 0.315 | 0.318 | 0.316 | 0.315 | 0.319 | **0.321** | 0.315 | 0.315 | 0.315 | 0.315 |
| c0_hi | 0.263 | 0.270 | 0.282 | 0.281 | 0.280 | 0.317 | 0.315 | 0.318 | 0.316 | 0.315 | 0.319 | **0.321** | 0.315 | 0.315 | 0.315 | 0.315 |
| popbias | 0.263 | 0.270 | 0.281 | 0.281 | 0.280 | 0.317 | 0.315 | 0.318 | 0.316 | 0.315 | 0.319 | **0.321** | 0.315 | 0.315 | 0.315 | 0.315 |
| novelty | 0.226 | 0.303 | 0.315 | 0.315 | 0.314 | 0.353 | 0.351 | 0.354 | 0.351 | 0.350 | 0.354 | **0.356** | 0.350 | 0.351 | 0.351 | 0.351 |
| hist_short | 0.263 | 0.270 | 0.281 | 0.281 | 0.280 | 0.317 | 0.315 | 0.318 | 0.316 | 0.315 | 0.319 | **0.321** | 0.315 | 0.315 | 0.315 | 0.315 |
| hist_long | 0.263 | 0.270 | 0.281 | 0.281 | 0.280 | 0.317 | 0.315 | 0.318 | 0.316 | 0.315 | 0.319 | **0.321** | 0.315 | 0.315 | 0.315 | 0.315 |
| cold20 | 0.263 | 0.270 | 0.281 | 0.281 | 0.281 | 0.317 | 0.315 | 0.318 | 0.316 | 0.315 | 0.319 | **0.321** | 0.315 | 0.315 | 0.315 | 0.315 |
| cold50 | 0.263 | 0.270 | 0.282 | 0.281 | 0.280 | 0.317 | 0.315 | 0.318 | 0.316 | 0.315 | 0.319 | **0.321** | 0.315 | 0.315 | 0.315 | 0.315 |
| h3_bots | **0.352** | 0.211 | 0.292 | 0.292 | 0.261 | 0.341 | 0.339 | 0.341 | 0.340 | 0.339 | 0.344 | 0.347 | 0.338 | 0.339 | 0.339 | 0.339 |
| h2_clones | **0.399** | 0.333 | 0.340 | 0.340 | 0.338 | 0.323 | 0.308 | 0.322 | 0.350 | 0.359 | 0.317 | 0.324 | 0.324 | 0.308 | 0.308 | 0.308 |
| h2_twin | **0.448** | 0.382 | 0.386 | 0.386 | 0.387 | 0.328 | 0.295 | 0.324 | 0.411 | 0.416 | 0.315 | 0.326 | 0.359 | 0.295 | 0.295 | 0.295 |
| h2_mix | 0.245 | 0.248 | 0.254 | 0.254 | 0.253 | 0.250 | 0.239 | 0.249 | 0.268 | **0.273** | 0.245 | 0.250 | 0.250 | 0.239 | 0.239 | 0.239 |
| release_all | 0.263 | 0.270 | 0.281 | 0.281 | 0.274 | 0.317 | 0.315 | 0.318 | 0.316 | 0.315 | 0.319 | **0.321** | 0.315 | 0.315 | 0.315 | 0.315 |
| v3_typed | 0.264 | 0.273 | 0.283 | 0.283 | 0.283 | 0.320 | 0.318 | 0.320 | 0.318 | 0.317 | 0.321 | **0.323** | 0.318 | 0.318 | 0.318 | 0.318 |
| v3_full | 0.237 | 0.288 | 0.300 | 0.300 | 0.299 | 0.338 | 0.337 | 0.338 | 0.338 | 0.336 | 0.340 | **0.341** | 0.336 | 0.337 | 0.337 | 0.337 |
| h2_v3 | 0.349 | 0.333 | 0.341 | 0.341 | 0.338 | 0.318 | 0.309 | 0.317 | 0.349 | **0.355** | 0.317 | 0.323 | 0.321 | 0.309 | 0.309 | 0.309 |
| kuai_weak | 0.263 | 0.270 | 0.281 | 0.282 | 0.280 | 0.317 | 0.315 | 0.318 | 0.316 | 0.315 | 0.319 | **0.321** | 0.315 | 0.315 | 0.315 | 0.315 |
| kuai_repeat | 0.263 | 0.270 | 0.281 | 0.281 | 0.280 | 0.317 | 0.315 | 0.318 | 0.316 | 0.315 | 0.319 | **0.321** | 0.315 | 0.315 | 0.315 | 0.315 |

## Ranking over worlds

| policy | median share | worst share (world) | median regret | worst regret (world) | worst vs baseline | round-1 median |
|---|---|---|---|---|---|---|
| laneA_pen1 | 0.321 | 0.250 (h2_mix) | +0.000 | -0.122 (h2_twin) | -0.122 | 0.338 |
| laneA_pen.5 | 0.319 | 0.245 (h2_mix) | -0.002 | -0.133 (h2_twin) | -0.133 | 0.336 |
| laneA_mask | 0.318 | 0.249 (h2_mix) | -0.003 | -0.124 (h2_twin) | -0.124 | 0.333 |
| learner | 0.317 | 0.250 (h2_mix) | -0.003 | -0.120 (h2_twin) | -0.120 | 0.332 |
| laneA_2nd | 0.316 | 0.268 (h2_mix) | -0.005 | -0.049 (h2_clones) | -0.049 | 0.329 |
| laneA_mnlclone | 0.315 | 0.250 (h2_mix) | -0.005 | -0.089 (h2_twin) | -0.089 | 0.329 |
| laneA | 0.315 | 0.239 (h2_mix) | -0.005 | -0.153 (h2_twin) | -0.153 | 0.333 |
| recentfirst.05 | 0.315 | 0.239 (h2_mix) | -0.005 | -0.153 (h2_twin) | -0.153 | 0.333 |
| recentfirst.2 | 0.315 | 0.239 (h2_mix) | -0.005 | -0.153 (h2_twin) | -0.153 | 0.333 |
| recentfirst.5 | 0.315 | 0.239 (h2_mix) | -0.005 | -0.153 (h2_twin) | -0.153 | 0.333 |
| laneA_3rd | 0.315 | 0.273 (h2_mix) | -0.006 | -0.040 (h2_clones) | -0.040 | 0.331 |
| compete.5 | 0.281 | 0.254 (h2_mix) | -0.039 | -0.062 (h2_twin) | -0.062 | 0.307 |
| compete1 | 0.281 | 0.254 (h2_mix) | -0.039 | -0.062 (h2_twin) | -0.062 | 0.307 |
| compete_mnl | 0.280 | 0.253 (h2_mix) | -0.040 | -0.091 (h3_bots) | -0.091 | 0.300 |
| greedy | 0.270 | 0.211 (h3_bots) | -0.051 | -0.141 (h3_bots) | -0.141 | 0.287 |
| baseline | 0.263 | 0.226 (novelty) | -0.057 | -0.129 (novelty) | +0.000 | 0.241 |

## Decision (rule pre-registered in `phase2/market/SWEEP_PREREG.md`)

- Eligible (never more than 0.010 below baseline in any world): baseline
- Within 0.005 of the best median regret (-0.057): baseline
- **Chosen default: `baseline`** (best worst-case regret among those).

## Clone rivals (H2): collision rate and 2nd-best / penalty vs lane A best

| world | laneA collision rate | learner - laneA (per seed; mean) | laneA_mask - laneA (per seed; mean) | laneA_2nd - laneA (per seed; mean) | laneA_3rd - laneA (per seed; mean) | laneA_pen.5 - laneA (per seed; mean) | laneA_pen1 - laneA (per seed; mean) | laneA_mnlclone - laneA (per seed; mean) |
|---|---|---|---|---|---|---|---|---|
| h2_clones | 0.65 | +0.015 +0.017 +0.013; +0.015 PASS | +0.015 +0.015 +0.012; +0.014 PASS | +0.041 +0.045 +0.041; +0.042 PASS | +0.045 +0.056 +0.051; +0.051 PASS | +0.010 +0.008 +0.007; +0.008 PASS | +0.016 +0.015 +0.016; +0.016 PASS | +0.013 +0.017 +0.016; +0.015 PASS |
| h2_twin | 1.00 | +0.033 +0.033 +0.032; +0.033 PASS | +0.030 +0.029 +0.028; +0.029 PASS | +0.116 +0.116 +0.117; +0.116 PASS | +0.117 +0.125 +0.122; +0.121 PASS | +0.021 +0.019 +0.019; +0.020 PASS | +0.032 +0.030 +0.032; +0.031 PASS | +0.060 +0.065 +0.067; +0.064 PASS |
| h2_mix | 0.57 | +0.011 +0.010 +0.009; +0.010 PASS | +0.011 +0.010 +0.008; +0.010 PASS | +0.030 +0.028 +0.029; +0.029 PASS | +0.031 +0.032 +0.038; +0.034 PASS | +0.005 +0.004 +0.007; +0.005 PASS | +0.011 +0.008 +0.011; +0.010 PASS | +0.011 +0.009 +0.012; +0.010 PASS |
| h2_v3 | 0.64 | +0.009 +0.010 +0.008; +0.009 PASS | +0.009 +0.009 +0.008; +0.008 PASS | +0.039 +0.041 +0.041; +0.040 PASS | +0.045 +0.047 +0.048; +0.046 PASS | +0.008 +0.006 +0.011; +0.008 PASS | +0.014 +0.011 +0.018; +0.014 PASS | +0.011 +0.014 +0.013; +0.013 PASS |

PASS = pre-registered clone rule: positive on every seed and mean >= 2 SE (SE over seeds).

Collision rate of each policy (share of our offers that some rival also offered), mean over rounds:

| world | baseline | greedy | compete.5 | compete1 | compete_mnl | learner | laneA | laneA_mask | laneA_2nd | laneA_3rd | laneA_pen.5 | laneA_pen1 | laneA_mnlclone | recentfirst.05 | recentfirst.2 | recentfirst.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.04 | 0.03 | 0.03 | 0.02 | 0.03 | 0.02 | 0.01 | 0.03 | 0.03 | 0.03 | 0.03 |
| beta_lo | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.04 | 0.03 | 0.03 | 0.02 | 0.03 | 0.02 | 0.01 | 0.03 | 0.03 | 0.03 | 0.03 |
| beta_hi | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.04 | 0.03 | 0.03 | 0.02 | 0.03 | 0.02 | 0.01 | 0.03 | 0.03 | 0.03 | 0.03 |
| gamma_lo | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.04 | 0.03 | 0.03 | 0.02 | 0.03 | 0.02 | 0.01 | 0.03 | 0.03 | 0.03 | 0.03 |
| gamma_hi | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.04 | 0.03 | 0.03 | 0.02 | 0.03 | 0.02 | 0.01 | 0.03 | 0.03 | 0.03 | 0.03 |
| c0_lo | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.04 | 0.03 | 0.03 | 0.02 | 0.03 | 0.02 | 0.01 | 0.03 | 0.03 | 0.03 | 0.03 |
| c0_hi | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.04 | 0.03 | 0.03 | 0.02 | 0.03 | 0.02 | 0.01 | 0.03 | 0.03 | 0.03 | 0.03 |
| popbias | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.04 | 0.03 | 0.03 | 0.02 | 0.03 | 0.02 | 0.01 | 0.03 | 0.03 | 0.03 | 0.03 |
| novelty | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.04 | 0.03 | 0.03 | 0.02 | 0.03 | 0.02 | 0.01 | 0.03 | 0.03 | 0.03 | 0.03 |
| hist_short | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.04 | 0.03 | 0.03 | 0.02 | 0.03 | 0.02 | 0.01 | 0.03 | 0.03 | 0.03 | 0.03 |
| hist_long | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.04 | 0.03 | 0.03 | 0.02 | 0.03 | 0.02 | 0.01 | 0.03 | 0.03 | 0.03 | 0.03 |
| cold20 | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.04 | 0.03 | 0.03 | 0.02 | 0.03 | 0.02 | 0.01 | 0.03 | 0.03 | 0.03 | 0.03 |
| cold50 | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.04 | 0.03 | 0.03 | 0.02 | 0.03 | 0.02 | 0.01 | 0.03 | 0.03 | 0.03 | 0.03 |
| h3_bots | 0.03 | 1.00 | 0.22 | 0.22 | 0.60 | 0.08 | 0.09 | 0.08 | 0.05 | 0.06 | 0.05 | 0.03 | 0.08 | 0.09 | 0.09 | 0.09 |
| h2_clones | 0.00 | 0.12 | 0.04 | 0.04 | 0.11 | 0.55 | 0.65 | 0.56 | 0.27 | 0.16 | 0.59 | 0.54 | 0.51 | 0.65 | 0.65 | 0.65 |
| h2_twin | 0.00 | 0.09 | 0.04 | 0.04 | 0.08 | 0.81 | 1.00 | 0.83 | 0.17 | 0.09 | 0.87 | 0.81 | 0.53 | 1.00 | 1.00 | 1.00 |
| h2_mix | 0.68 | 0.09 | 0.02 | 0.02 | 0.06 | 0.47 | 0.57 | 0.47 | 0.17 | 0.11 | 0.53 | 0.48 | 0.41 | 0.57 | 0.57 | 0.57 |
| release_all | 0.69 | 0.13 | 0.04 | 0.04 | 0.12 | 0.04 | 0.03 | 0.03 | 0.02 | 0.03 | 0.02 | 0.01 | 0.03 | 0.03 | 0.03 | 0.03 |
| v3_typed | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.04 | 0.03 | 0.03 | 0.02 | 0.03 | 0.02 | 0.01 | 0.03 | 0.03 | 0.03 | 0.03 |
| v3_full | 0.69 | 0.14 | 0.04 | 0.04 | 0.10 | 0.04 | 0.03 | 0.03 | 0.03 | 0.03 | 0.02 | 0.01 | 0.03 | 0.03 | 0.03 | 0.03 |
| h2_v3 | 0.00 | 0.12 | 0.04 | 0.04 | 0.11 | 0.58 | 0.64 | 0.59 | 0.27 | 0.16 | 0.58 | 0.54 | 0.51 | 0.64 | 0.64 | 0.64 |
| kuai_weak | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.04 | 0.03 | 0.03 | 0.02 | 0.03 | 0.02 | 0.01 | 0.03 | 0.03 | 0.03 | 0.03 |
| kuai_repeat | 0.69 | 0.13 | 0.04 | 0.04 | 0.09 | 0.04 | 0.03 | 0.03 | 0.02 | 0.03 | 0.02 | 0.01 | 0.03 | 0.03 | 0.03 | 0.03 |

## Best policy per world (input for the switch rules)

- base: laneA_pen1 0.321, laneA_pen.5 0.319, laneA_mask 0.318; chosen default baseline 0.263
- beta_lo: laneA_pen1 0.321, laneA_pen.5 0.319, laneA_mask 0.318; chosen default baseline 0.263
- beta_hi: laneA_pen1 0.321, laneA_pen.5 0.319, laneA_mask 0.318; chosen default baseline 0.263
- gamma_lo: laneA_pen1 0.321, laneA_pen.5 0.319, laneA_mask 0.318; chosen default baseline 0.263
- gamma_hi: laneA_pen1 0.321, laneA_pen.5 0.319, laneA_mask 0.318; chosen default baseline 0.263
- c0_lo: laneA_pen1 0.321, laneA_pen.5 0.319, laneA_mask 0.318; chosen default baseline 0.263
- c0_hi: laneA_pen1 0.321, laneA_pen.5 0.319, laneA_mask 0.318; chosen default baseline 0.263
- popbias: laneA_pen1 0.321, laneA_pen.5 0.319, laneA_mask 0.318; chosen default baseline 0.263
- novelty: laneA_pen1 0.356, laneA_pen.5 0.354, laneA_mask 0.354; chosen default baseline 0.226
- hist_short: laneA_pen1 0.321, laneA_pen.5 0.319, laneA_mask 0.318; chosen default baseline 0.263
- hist_long: laneA_pen1 0.321, laneA_pen.5 0.319, laneA_mask 0.318; chosen default baseline 0.263
- cold20: laneA_pen1 0.321, laneA_pen.5 0.319, laneA_mask 0.318; chosen default baseline 0.263
- cold50: laneA_pen1 0.321, laneA_pen.5 0.319, laneA_mask 0.318; chosen default baseline 0.263
- h3_bots: baseline 0.352, laneA_pen1 0.347, laneA_pen.5 0.344; chosen default baseline 0.352
- h2_clones: baseline 0.399, laneA_3rd 0.359, laneA_2nd 0.350; chosen default baseline 0.399
- h2_twin: baseline 0.448, laneA_3rd 0.416, laneA_2nd 0.411; chosen default baseline 0.448
- h2_mix: laneA_3rd 0.273, laneA_2nd 0.268, compete1 0.254; chosen default baseline 0.245
- release_all: laneA_pen1 0.321, laneA_pen.5 0.319, laneA_mask 0.318; chosen default baseline 0.263
- v3_typed: laneA_pen1 0.323, laneA_pen.5 0.321, laneA_mask 0.320; chosen default baseline 0.264
- v3_full: laneA_pen1 0.341, laneA_pen.5 0.340, laneA_mask 0.338; chosen default baseline 0.237
- h2_v3: laneA_3rd 0.355, laneA_2nd 0.349, baseline 0.349; chosen default baseline 0.349
- kuai_weak: laneA_pen1 0.321, laneA_pen.5 0.319, laneA_mask 0.318; chosen default baseline 0.263
- kuai_repeat: laneA_pen1 0.321, laneA_pen.5 0.319, laneA_mask 0.318; chosen default baseline 0.263
