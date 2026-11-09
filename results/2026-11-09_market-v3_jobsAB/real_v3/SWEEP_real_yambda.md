# Scenario sweep results

Grid: 1500 users, 600 items, 600 requests/round, 4 rounds.
Seeds [0, 1, 2]. Cell = our expected choice share (sum of MNL probabilities with split credit / expected choices; skips earn nothing in typed worlds), mean over the 4 rounds and the seeds. **Bold** = best in the world. Paired: same worlds, users, rivals and noise for every policy.

| world | baseline | greedy | compete.5 | compete1 | compete_mnl | learner | laneA | laneA_mask | laneA_2nd | laneA_3rd | laneA_pen.5 | laneA_pen1 | laneA_mnlclone | recentfirst.05 | recentfirst.2 | recentfirst.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.270 | **0.322** | 0.319 | 0.318 | 0.322 | 0.311 | 0.307 | 0.311 | 0.310 | 0.304 | 0.313 | 0.312 | 0.311 | 0.306 | 0.303 | 0.298 |
| beta_lo | 0.270 | **0.322** | 0.319 | 0.318 | 0.322 | 0.311 | 0.307 | 0.311 | 0.310 | 0.304 | 0.313 | 0.312 | 0.311 | 0.306 | 0.303 | 0.298 |
| beta_hi | 0.270 | **0.322** | 0.319 | 0.318 | 0.321 | 0.311 | 0.307 | 0.311 | 0.310 | 0.304 | 0.313 | 0.312 | 0.311 | 0.306 | 0.303 | 0.298 |
| gamma_lo | 0.270 | **0.322** | 0.319 | 0.318 | 0.322 | 0.311 | 0.307 | 0.311 | 0.310 | 0.304 | 0.313 | 0.312 | 0.311 | 0.306 | 0.303 | 0.298 |
| gamma_hi | 0.270 | **0.322** | 0.319 | 0.318 | 0.322 | 0.311 | 0.307 | 0.311 | 0.310 | 0.304 | 0.313 | 0.312 | 0.311 | 0.306 | 0.303 | 0.298 |
| c0_lo | 0.270 | **0.322** | 0.319 | 0.318 | 0.322 | 0.311 | 0.307 | 0.311 | 0.310 | 0.304 | 0.313 | 0.312 | 0.311 | 0.306 | 0.303 | 0.298 |
| c0_hi | 0.270 | **0.322** | 0.319 | 0.318 | 0.322 | 0.311 | 0.307 | 0.311 | 0.310 | 0.304 | 0.313 | 0.312 | 0.311 | 0.306 | 0.303 | 0.298 |
| popbias | 0.270 | **0.322** | 0.319 | 0.318 | 0.321 | 0.311 | 0.307 | 0.311 | 0.310 | 0.304 | 0.313 | 0.312 | 0.311 | 0.306 | 0.303 | 0.298 |
| novelty | 0.232 | **0.324** | 0.323 | 0.322 | 0.323 | 0.301 | 0.292 | 0.301 | 0.315 | 0.317 | 0.311 | 0.317 | 0.298 | 0.286 | 0.277 | 0.260 |
| hist_short | 0.270 | **0.322** | 0.319 | 0.318 | 0.322 | 0.311 | 0.307 | 0.311 | 0.310 | 0.304 | 0.313 | 0.312 | 0.311 | 0.306 | 0.303 | 0.298 |
| hist_long | 0.270 | **0.322** | 0.319 | 0.318 | 0.321 | 0.311 | 0.307 | 0.311 | 0.310 | 0.304 | 0.313 | 0.312 | 0.311 | 0.306 | 0.303 | 0.298 |
| cold20 | 0.270 | **0.322** | 0.319 | 0.318 | 0.321 | 0.311 | 0.307 | 0.311 | 0.310 | 0.304 | 0.313 | 0.312 | 0.311 | 0.306 | 0.303 | 0.298 |
| cold50 | 0.270 | **0.322** | 0.319 | 0.318 | 0.322 | 0.311 | 0.307 | 0.311 | 0.310 | 0.304 | 0.313 | 0.312 | 0.311 | 0.306 | 0.303 | 0.298 |
| h3_bots | **0.326** | 0.241 | 0.302 | 0.301 | 0.243 | 0.312 | 0.308 | 0.313 | 0.309 | 0.301 | 0.306 | 0.306 | 0.311 | 0.310 | 0.315 | 0.322 |
| h2_clones | 0.366 | **0.385** | 0.380 | 0.379 | 0.385 | 0.317 | 0.300 | 0.317 | 0.357 | 0.364 | 0.326 | 0.335 | 0.318 | 0.304 | 0.317 | 0.343 |
| h2_twin | 0.430 | **0.442** | 0.436 | 0.435 | 0.442 | 0.330 | 0.302 | 0.328 | 0.429 | 0.427 | 0.349 | 0.364 | 0.371 | 0.314 | 0.339 | 0.390 |
| h2_mix | 0.250 | **0.305** | 0.304 | 0.303 | 0.305 | 0.253 | 0.239 | 0.253 | 0.281 | 0.285 | 0.260 | 0.265 | 0.254 | 0.240 | 0.248 | 0.261 |
| release_all | 0.270 | **0.322** | 0.320 | 0.319 | 0.322 | 0.311 | 0.307 | 0.311 | 0.310 | 0.304 | 0.313 | 0.312 | 0.311 | 0.306 | 0.303 | 0.298 |
| v3_typed | 0.270 | **0.322** | 0.320 | 0.320 | 0.322 | 0.312 | 0.309 | 0.312 | 0.311 | 0.305 | 0.313 | 0.312 | 0.313 | 0.308 | 0.304 | 0.298 |
| v3_full | 0.244 | 0.323 | **0.323** | 0.323 | 0.322 | 0.306 | 0.298 | 0.306 | 0.314 | 0.312 | 0.312 | 0.315 | 0.302 | 0.292 | 0.286 | 0.274 |
| h2_v3 | 0.357 | **0.412** | 0.410 | 0.409 | 0.412 | 0.341 | 0.310 | 0.340 | 0.391 | 0.399 | 0.359 | 0.372 | 0.334 | 0.308 | 0.319 | 0.333 |
| kuai_weak | 0.270 | **0.322** | 0.319 | 0.318 | 0.322 | 0.311 | 0.307 | 0.311 | 0.310 | 0.304 | 0.313 | 0.312 | 0.311 | 0.306 | 0.303 | 0.298 |
| kuai_repeat | 0.270 | **0.322** | 0.319 | 0.318 | 0.322 | 0.311 | 0.307 | 0.311 | 0.310 | 0.304 | 0.313 | 0.312 | 0.311 | 0.306 | 0.303 | 0.298 |

## Ranking over worlds

| policy | median share | worst share (world) | median regret | worst regret (world) | worst vs baseline | round-1 median |
|---|---|---|---|---|---|---|
| greedy | 0.322 | 0.241 (h3_bots) | +0.000 | -0.085 (h3_bots) | -0.085 | 0.331 |
| compete_mnl | 0.322 | 0.243 (h3_bots) | -0.000 | -0.084 (h3_bots) | -0.084 | 0.330 |
| compete.5 | 0.319 | 0.302 (h3_bots) | -0.003 | -0.024 (h3_bots) | -0.024 | 0.328 |
| compete1 | 0.318 | 0.301 (h3_bots) | -0.004 | -0.025 (h3_bots) | -0.025 | 0.327 |
| laneA_pen.5 | 0.313 | 0.260 (h2_mix) | -0.009 | -0.093 (h2_twin) | -0.081 | 0.324 |
| laneA_pen1 | 0.312 | 0.265 (h2_mix) | -0.010 | -0.078 (h2_twin) | -0.066 | 0.325 |
| laneA_mnlclone | 0.311 | 0.254 (h2_mix) | -0.011 | -0.078 (h2_v3) | -0.059 | 0.320 |
| laneA_mask | 0.311 | 0.253 (h2_mix) | -0.011 | -0.114 (h2_twin) | -0.102 | 0.317 |
| learner | 0.311 | 0.253 (h2_mix) | -0.011 | -0.112 (h2_twin) | -0.100 | 0.315 |
| laneA_2nd | 0.310 | 0.281 (h2_mix) | -0.012 | -0.027 (h2_clones) | -0.018 | 0.316 |
| laneA | 0.307 | 0.239 (h2_mix) | -0.015 | -0.140 (h2_twin) | -0.128 | 0.317 |
| recentfirst.05 | 0.306 | 0.240 (h2_mix) | -0.015 | -0.128 (h2_twin) | -0.116 | 0.312 |
| laneA_3rd | 0.304 | 0.285 (h2_mix) | -0.018 | -0.025 (h3_bots) | -0.025 | 0.307 |
| recentfirst.2 | 0.303 | 0.248 (h2_mix) | -0.019 | -0.103 (h2_twin) | -0.091 | 0.306 |
| recentfirst.5 | 0.298 | 0.260 (novelty) | -0.024 | -0.079 (h2_v3) | -0.040 | 0.298 |
| baseline | 0.270 | 0.232 (novelty) | -0.052 | -0.091 (novelty) | +0.000 | 0.253 |

## Decision (rule pre-registered in `phase2/market/SWEEP_PREREG.md`)

- Eligible (never more than 0.010 below baseline in any world): baseline
- Within 0.005 of the best median regret (-0.052): baseline
- **Chosen default: `baseline`** (best worst-case regret among those).

## Clone rivals (H2): collision rate and 2nd-best / penalty vs lane A best

| world | laneA collision rate | learner - laneA (per seed; mean) | laneA_mask - laneA (per seed; mean) | laneA_2nd - laneA (per seed; mean) | laneA_3rd - laneA (per seed; mean) | laneA_pen.5 - laneA (per seed; mean) | laneA_pen1 - laneA (per seed; mean) | laneA_mnlclone - laneA (per seed; mean) |
|---|---|---|---|---|---|---|---|---|
| h2_clones | 0.71 | +0.017 +0.017 +0.018; +0.017 PASS | +0.016 +0.017 +0.017; +0.017 PASS | +0.057 +0.056 +0.060; +0.057 PASS | +0.065 +0.062 +0.066; +0.064 PASS | +0.027 +0.024 +0.027; +0.026 PASS | +0.035 +0.034 +0.035; +0.035 PASS | +0.016 +0.018 +0.021; +0.018 PASS |
| h2_twin | 1.00 | +0.030 +0.027 +0.028; +0.028 PASS | +0.028 +0.024 +0.027; +0.026 PASS | +0.127 +0.125 +0.129; +0.127 PASS | +0.127 +0.121 +0.128; +0.125 PASS | +0.048 +0.044 +0.049; +0.047 PASS | +0.062 +0.060 +0.063; +0.062 PASS | +0.066 +0.069 +0.073; +0.069 PASS |
| h2_mix | 0.68 | +0.017 +0.012 +0.013; +0.014 PASS | +0.017 +0.012 +0.013; +0.014 PASS | +0.043 +0.041 +0.044; +0.043 PASS | +0.046 +0.043 +0.051; +0.046 PASS | +0.022 +0.018 +0.022; +0.021 PASS | +0.028 +0.024 +0.027; +0.027 PASS | +0.016 +0.015 +0.017; +0.016 PASS |
| h2_v3 | 0.73 | +0.032 +0.031 +0.029; +0.031 PASS | +0.030 +0.030 +0.028; +0.029 PASS | +0.081 +0.081 +0.080; +0.081 PASS | +0.091 +0.087 +0.089; +0.089 PASS | +0.050 +0.048 +0.048; +0.049 PASS | +0.062 +0.061 +0.061; +0.061 PASS | +0.020 +0.025 +0.025; +0.023 PASS |

PASS = pre-registered clone rule: positive on every seed and mean >= 2 SE (SE over seeds).

Collision rate of each policy (share of our offers that some rival also offered), mean over rounds:

| world | baseline | greedy | compete.5 | compete1 | compete_mnl | learner | laneA | laneA_mask | laneA_2nd | laneA_3rd | laneA_pen.5 | laneA_pen1 | laneA_mnlclone | recentfirst.05 | recentfirst.2 | recentfirst.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.69 | 0.09 | 0.03 | 0.03 | 0.08 | 0.16 | 0.14 | 0.15 | 0.12 | 0.10 | 0.06 | 0.05 | 0.14 | 0.18 | 0.25 | 0.36 |
| beta_lo | 0.69 | 0.09 | 0.03 | 0.03 | 0.08 | 0.16 | 0.14 | 0.15 | 0.12 | 0.10 | 0.06 | 0.05 | 0.14 | 0.18 | 0.25 | 0.36 |
| beta_hi | 0.69 | 0.09 | 0.03 | 0.03 | 0.08 | 0.16 | 0.14 | 0.15 | 0.12 | 0.10 | 0.06 | 0.05 | 0.14 | 0.18 | 0.25 | 0.36 |
| gamma_lo | 0.69 | 0.09 | 0.03 | 0.03 | 0.08 | 0.16 | 0.14 | 0.15 | 0.12 | 0.10 | 0.06 | 0.05 | 0.14 | 0.18 | 0.25 | 0.36 |
| gamma_hi | 0.69 | 0.09 | 0.03 | 0.03 | 0.08 | 0.16 | 0.14 | 0.15 | 0.12 | 0.10 | 0.06 | 0.05 | 0.14 | 0.18 | 0.25 | 0.36 |
| c0_lo | 0.69 | 0.09 | 0.03 | 0.03 | 0.08 | 0.16 | 0.14 | 0.15 | 0.12 | 0.10 | 0.06 | 0.05 | 0.14 | 0.18 | 0.25 | 0.36 |
| c0_hi | 0.69 | 0.09 | 0.03 | 0.03 | 0.08 | 0.16 | 0.14 | 0.15 | 0.12 | 0.10 | 0.06 | 0.05 | 0.14 | 0.18 | 0.25 | 0.36 |
| popbias | 0.69 | 0.09 | 0.03 | 0.03 | 0.08 | 0.16 | 0.14 | 0.15 | 0.12 | 0.10 | 0.06 | 0.05 | 0.14 | 0.18 | 0.25 | 0.36 |
| novelty | 0.69 | 0.09 | 0.03 | 0.03 | 0.08 | 0.14 | 0.13 | 0.14 | 0.11 | 0.10 | 0.06 | 0.05 | 0.12 | 0.16 | 0.24 | 0.35 |
| hist_short | 0.69 | 0.09 | 0.03 | 0.03 | 0.08 | 0.16 | 0.14 | 0.15 | 0.12 | 0.10 | 0.06 | 0.05 | 0.14 | 0.18 | 0.25 | 0.36 |
| hist_long | 0.69 | 0.09 | 0.03 | 0.03 | 0.08 | 0.16 | 0.14 | 0.15 | 0.12 | 0.10 | 0.06 | 0.05 | 0.14 | 0.18 | 0.25 | 0.36 |
| cold20 | 0.69 | 0.09 | 0.03 | 0.03 | 0.08 | 0.16 | 0.14 | 0.15 | 0.12 | 0.10 | 0.06 | 0.05 | 0.14 | 0.18 | 0.25 | 0.36 |
| cold50 | 0.69 | 0.09 | 0.03 | 0.03 | 0.08 | 0.16 | 0.14 | 0.15 | 0.12 | 0.10 | 0.06 | 0.05 | 0.14 | 0.18 | 0.25 | 0.36 |
| h3_bots | 0.07 | 1.00 | 0.23 | 0.23 | 0.99 | 0.10 | 0.11 | 0.10 | 0.12 | 0.11 | 0.10 | 0.09 | 0.10 | 0.09 | 0.08 | 0.07 |
| h2_clones | 0.30 | 0.11 | 0.04 | 0.04 | 0.11 | 0.61 | 0.71 | 0.62 | 0.26 | 0.12 | 0.49 | 0.41 | 0.59 | 0.71 | 0.63 | 0.45 |
| h2_twin | 0.21 | 0.09 | 0.03 | 0.03 | 0.09 | 0.85 | 1.00 | 0.87 | 0.16 | 0.05 | 0.69 | 0.61 | 0.54 | 0.94 | 0.80 | 0.51 |
| h2_mix | 0.72 | 0.10 | 0.03 | 0.03 | 0.10 | 0.56 | 0.68 | 0.57 | 0.22 | 0.11 | 0.46 | 0.39 | 0.54 | 0.68 | 0.63 | 0.54 |
| release_all | 0.69 | 0.09 | 0.03 | 0.03 | 0.08 | 0.16 | 0.14 | 0.15 | 0.12 | 0.10 | 0.06 | 0.05 | 0.14 | 0.18 | 0.25 | 0.36 |
| v3_typed | 0.69 | 0.09 | 0.03 | 0.03 | 0.09 | 0.15 | 0.14 | 0.15 | 0.12 | 0.10 | 0.06 | 0.05 | 0.13 | 0.18 | 0.25 | 0.36 |
| v3_full | 0.69 | 0.09 | 0.03 | 0.03 | 0.09 | 0.15 | 0.16 | 0.15 | 0.13 | 0.11 | 0.06 | 0.05 | 0.15 | 0.20 | 0.27 | 0.35 |
| h2_v3 | 0.33 | 0.10 | 0.04 | 0.04 | 0.11 | 0.61 | 0.73 | 0.62 | 0.26 | 0.16 | 0.48 | 0.41 | 0.60 | 0.74 | 0.67 | 0.54 |
| kuai_weak | 0.69 | 0.09 | 0.03 | 0.03 | 0.08 | 0.16 | 0.14 | 0.15 | 0.12 | 0.10 | 0.06 | 0.05 | 0.14 | 0.18 | 0.25 | 0.36 |
| kuai_repeat | 0.69 | 0.09 | 0.03 | 0.03 | 0.08 | 0.16 | 0.14 | 0.15 | 0.12 | 0.10 | 0.06 | 0.05 | 0.14 | 0.18 | 0.25 | 0.36 |

## Best policy per world (input for the switch rules)

- base: greedy 0.322, compete_mnl 0.322, compete.5 0.319; chosen default baseline 0.270
- beta_lo: greedy 0.322, compete_mnl 0.322, compete.5 0.319; chosen default baseline 0.270
- beta_hi: greedy 0.322, compete_mnl 0.321, compete.5 0.319; chosen default baseline 0.270
- gamma_lo: greedy 0.322, compete_mnl 0.322, compete.5 0.319; chosen default baseline 0.270
- gamma_hi: greedy 0.322, compete_mnl 0.322, compete.5 0.319; chosen default baseline 0.270
- c0_lo: greedy 0.322, compete_mnl 0.322, compete.5 0.319; chosen default baseline 0.270
- c0_hi: greedy 0.322, compete_mnl 0.322, compete.5 0.319; chosen default baseline 0.270
- popbias: greedy 0.322, compete_mnl 0.321, compete.5 0.319; chosen default baseline 0.270
- novelty: greedy 0.324, compete_mnl 0.323, compete.5 0.323; chosen default baseline 0.232
- hist_short: greedy 0.322, compete_mnl 0.322, compete.5 0.319; chosen default baseline 0.270
- hist_long: greedy 0.322, compete_mnl 0.321, compete.5 0.319; chosen default baseline 0.270
- cold20: greedy 0.322, compete_mnl 0.321, compete.5 0.319; chosen default baseline 0.270
- cold50: greedy 0.322, compete_mnl 0.322, compete.5 0.319; chosen default baseline 0.270
- h3_bots: baseline 0.326, recentfirst.5 0.322, recentfirst.2 0.315; chosen default baseline 0.326
- h2_clones: greedy 0.385, compete_mnl 0.385, compete.5 0.380; chosen default baseline 0.366
- h2_twin: greedy 0.442, compete_mnl 0.442, compete.5 0.436; chosen default baseline 0.430
- h2_mix: greedy 0.305, compete_mnl 0.305, compete.5 0.304; chosen default baseline 0.250
- release_all: greedy 0.322, compete_mnl 0.322, compete.5 0.320; chosen default baseline 0.270
- v3_typed: greedy 0.322, compete_mnl 0.322, compete.5 0.320; chosen default baseline 0.270
- v3_full: compete.5 0.323, greedy 0.323, compete1 0.323; chosen default baseline 0.244
- h2_v3: greedy 0.412, compete_mnl 0.412, compete.5 0.410; chosen default baseline 0.357
- kuai_weak: greedy 0.322, compete_mnl 0.322, compete.5 0.319; chosen default baseline 0.270
- kuai_repeat: greedy 0.322, compete_mnl 0.322, compete.5 0.319; chosen default baseline 0.270
