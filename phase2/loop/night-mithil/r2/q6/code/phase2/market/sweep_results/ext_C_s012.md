# Scenario sweep results

Grid: 1000 users, 400 items, 400 requests/round, 4 rounds.
Seeds [0, 1, 2]. Cell = our expected choice share (sum of MNL probabilities with split credit / expected choices; skips earn nothing in typed worlds), mean over the 4 rounds and the seeds. **Bold** = best in the world. Paired: same worlds, users, rivals and noise for every policy.

| world | baseline | compete_mnl | learner | laneA | laneA_mask | laneA_2nd | laneA_pen.5 | laneA_mnlclone | laneA_L1 | laneA_fv.3 | laneA_fv1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C_U1_bots_split | 0.386 | 0.322 | 0.429 | 0.427 | **0.432** | 0.394 | 0.376 | 0.395 | 0.393 | 0.362 | 0.258 |
| C_U1_bots_first | 0.386 | 0.323 | 0.431 | 0.426 | **0.433** | 0.395 | 0.377 | 0.396 | 0.395 | 0.363 | 0.258 |
| C_U1_bots_none | 0.377 | 0.065 | 0.403 | 0.402 | **0.405** | 0.348 | 0.335 | 0.349 | 0.348 | 0.343 | 0.252 |
| C_U1_bots_fastest | 0.391 | 0.306 | 0.403 | 0.402 | **0.405** | 0.348 | 0.335 | 0.349 | 0.348 | 0.343 | 0.252 |
| C_U1_clones_split | 0.300 | 0.341 | **0.346** | 0.330 | 0.346 | 0.336 | 0.329 | 0.336 | 0.337 | 0.283 | 0.234 |
| C_U1_clones_first | 0.301 | **0.345** | 0.343 | 0.328 | 0.343 | 0.339 | 0.327 | 0.339 | 0.339 | 0.283 | 0.234 |
| C_U1_clones_none | 0.124 | **0.308** | 0.182 | 0.131 | 0.177 | 0.259 | 0.270 | 0.259 | 0.271 | 0.144 | 0.233 |
| C_U1_clones_fastest | **0.559** | 0.380 | 0.343 | 0.328 | 0.343 | 0.339 | 0.327 | 0.339 | 0.339 | 0.283 | 0.234 |
| C_U2_bots_split | 0.573 | 0.351 | 0.630 | 0.601 | **0.634** | 0.458 | 0.366 | 0.458 | 0.446 | 0.448 | 0.169 |
| C_U2_bots_first | 0.572 | 0.351 | 0.631 | 0.602 | **0.634** | 0.459 | 0.369 | 0.460 | 0.450 | 0.450 | 0.168 |
| C_U2_bots_none | 0.562 | 0.075 | 0.601 | 0.574 | **0.607** | 0.406 | 0.322 | 0.406 | 0.393 | 0.427 | 0.166 |
| C_U2_bots_fastest | 0.576 | 0.330 | 0.601 | 0.574 | **0.607** | 0.406 | 0.322 | 0.406 | 0.393 | 0.427 | 0.166 |
| C_U2_clones_split | 0.357 | 0.227 | 0.405 | 0.373 | **0.409** | 0.235 | 0.209 | 0.235 | 0.230 | 0.242 | 0.088 |
| C_U2_clones_first | 0.360 | 0.230 | 0.407 | 0.372 | **0.412** | 0.242 | 0.209 | 0.243 | 0.236 | 0.245 | 0.089 |
| C_U2_clones_none | 0.130 | **0.203** | 0.184 | 0.141 | 0.184 | 0.172 | 0.164 | 0.172 | 0.180 | 0.081 | 0.088 |
| C_U2_clones_fastest | **0.688** | 0.256 | 0.407 | 0.372 | 0.412 | 0.242 | 0.209 | 0.243 | 0.236 | 0.245 | 0.089 |
| C_U3_bots_split | 0.498 | 0.339 | 0.547 | 0.520 | **0.550** | 0.431 | 0.372 | 0.432 | 0.422 | 0.407 | 0.203 |
| C_U3_bots_first | 0.497 | 0.333 | 0.548 | 0.521 | **0.551** | 0.434 | 0.377 | 0.435 | 0.427 | 0.409 | 0.203 |
| C_U3_bots_none | 0.487 | 0.070 | 0.519 | 0.494 | **0.523** | 0.382 | 0.329 | 0.383 | 0.371 | 0.388 | 0.200 |
| C_U3_bots_fastest | 0.503 | 0.312 | 0.519 | 0.494 | **0.523** | 0.382 | 0.329 | 0.383 | 0.371 | 0.388 | 0.200 |
| C_U3_clones_split | 0.331 | 0.294 | 0.379 | 0.346 | **0.381** | 0.288 | 0.267 | 0.289 | 0.287 | 0.262 | 0.156 |
| C_U3_clones_first | 0.333 | 0.297 | 0.382 | 0.347 | **0.385** | 0.295 | 0.266 | 0.295 | 0.293 | 0.265 | 0.157 |
| C_U3_clones_none | 0.119 | **0.266** | 0.175 | 0.128 | 0.171 | 0.216 | 0.218 | 0.216 | 0.228 | 0.110 | 0.156 |
| C_U3_clones_fastest | **0.645** | 0.328 | 0.382 | 0.347 | 0.385 | 0.295 | 0.266 | 0.295 | 0.293 | 0.265 | 0.157 |
| C_U4_bots_split | 0.386 | 0.329 | 0.428 | 0.427 | **0.431** | 0.394 | 0.374 | 0.394 | 0.392 | 0.362 | 0.257 |
| C_U4_bots_first | 0.386 | 0.333 | 0.430 | 0.426 | **0.432** | 0.396 | 0.376 | 0.397 | 0.395 | 0.362 | 0.257 |
| C_U4_bots_none | 0.376 | 0.066 | 0.400 | 0.399 | **0.402** | 0.345 | 0.331 | 0.346 | 0.344 | 0.341 | 0.251 |
| C_U4_bots_fastest | 0.390 | 0.312 | 0.400 | 0.399 | **0.402** | 0.345 | 0.331 | 0.346 | 0.344 | 0.341 | 0.251 |
| C_U4_clones_split | 0.303 | 0.333 | **0.344** | 0.334 | 0.344 | 0.330 | 0.323 | 0.331 | 0.332 | 0.284 | 0.227 |
| C_U4_clones_first | 0.306 | 0.338 | 0.341 | 0.331 | **0.342** | 0.336 | 0.321 | 0.336 | 0.334 | 0.284 | 0.227 |
| C_U4_clones_none | 0.115 | **0.297** | 0.162 | 0.122 | 0.158 | 0.250 | 0.260 | 0.250 | 0.262 | 0.138 | 0.227 |
| C_U4_clones_fastest | **0.583** | 0.376 | 0.341 | 0.331 | 0.342 | 0.336 | 0.321 | 0.336 | 0.334 | 0.284 | 0.227 |

## Ranking over worlds

| policy | median share | worst share (world) | median regret | worst regret (world) | worst vs baseline | round-1 median |
|---|---|---|---|---|---|---|
| laneA_mask | 0.405 | 0.158 (C_U4_clones_none) | +0.000 | -0.277 (C_U2_clones_fastest) | -0.277 | 0.350 |
| learner | 0.403 | 0.162 (C_U4_clones_none) | -0.003 | -0.282 (C_U2_clones_fastest) | -0.282 | 0.351 |
| laneA | 0.386 | 0.122 (C_U4_clones_none) | -0.031 | -0.316 (C_U2_clones_fastest) | -0.316 | 0.350 |
| baseline | 0.386 | 0.115 (C_U4_clones_none) | -0.045 | -0.184 (C_U1_clones_none) | +0.000 | 0.322 |
| laneA_mnlclone | 0.342 | 0.172 (C_U2_clones_none) | -0.073 | -0.445 (C_U2_clones_fastest) | -0.445 | 0.338 |
| laneA_2nd | 0.342 | 0.172 (C_U2_clones_none) | -0.074 | -0.446 (C_U2_clones_fastest) | -0.446 | 0.338 |
| laneA_L1 | 0.341 | 0.180 (C_U2_clones_none) | -0.075 | -0.453 (C_U2_clones_fastest) | -0.453 | 0.340 |
| laneA_pen.5 | 0.327 | 0.164 (C_U2_clones_none) | -0.093 | -0.479 (C_U2_clones_fastest) | -0.479 | 0.346 |
| laneA_fv.3 | 0.313 | 0.081 (C_U2_clones_none) | -0.135 | -0.444 (C_U2_clones_fastest) | -0.444 | 0.311 |
| compete_mnl | 0.317 | 0.065 (C_U1_bots_none) | -0.145 | -0.532 (C_U2_bots_none) | -0.487 | 0.339 |
| laneA_fv1 | 0.215 | 0.088 (C_U2_clones_none) | -0.200 | -0.600 (C_U2_clones_fastest) | -0.600 | 0.240 |

## Decision (rule pre-registered in `phase2/market/SWEEP_PREREG.md`)

- Eligible (never more than 0.010 below baseline in any world): baseline
- Within 0.005 of the best median regret (-0.045): baseline
- **Chosen default: `baseline`** (best worst-case regret among those).

## Clone rivals (H2): collision rate and 2nd-best / penalty vs lane A best

| world | laneA collision rate | learner - laneA (per seed; mean) | laneA_mask - laneA (per seed; mean) | laneA_2nd - laneA (per seed; mean) | laneA_pen.5 - laneA (per seed; mean) | laneA_mnlclone - laneA (per seed; mean) | laneA_L1 - laneA (per seed; mean) | laneA_fv.3 - laneA (per seed; mean) | laneA_fv1 - laneA (per seed; mean) |
|---|---|---|---|---|---|---|---|---|---|
| C_U1_clones_split | 0.70 | +0.005 +0.029 +0.014; +0.016 PASS | +0.008 +0.027 +0.011; +0.015 PASS | -0.031 +0.037 +0.010; +0.005 | -0.040 +0.034 +0.001; -0.002 | -0.031 +0.037 +0.010; +0.006 | -0.031 +0.041 +0.011; +0.007 | -0.117 -0.015 -0.009; -0.047 | -0.133 -0.051 -0.106; -0.097 |
| C_U1_clones_first | 0.70 | +0.009 +0.021 +0.014; +0.015 PASS | +0.010 +0.021 +0.013; +0.015 PASS | -0.025 +0.039 +0.018; +0.011 | -0.032 +0.029 -0.000; -0.001 | -0.025 +0.039 +0.019; +0.011 | -0.025 +0.035 +0.020; +0.010 | -0.118 -0.014 -0.004; -0.045 | -0.130 -0.053 -0.100; -0.095 |
| C_U1_clones_none | 0.70 | +0.015 +0.076 +0.061; +0.051 PASS | +0.018 +0.067 +0.053; +0.046 PASS | +0.025 +0.192 +0.167; +0.128 PASS | +0.038 +0.222 +0.155; +0.138 PASS | +0.025 +0.192 +0.165; +0.127 PASS | +0.024 +0.213 +0.181; +0.140 PASS | -0.012 +0.024 +0.025; +0.013 | -0.009 +0.173 +0.141; +0.102 |
| C_U1_clones_fastest | 0.70 | +0.009 +0.021 +0.014; +0.015 PASS | +0.010 +0.021 +0.013; +0.015 PASS | -0.025 +0.039 +0.018; +0.011 | -0.032 +0.029 -0.000; -0.001 | -0.025 +0.039 +0.019; +0.011 | -0.025 +0.035 +0.020; +0.010 | -0.118 -0.014 -0.004; -0.045 | -0.130 -0.053 -0.100; -0.095 |
| C_U2_clones_split | 0.70 | +0.012 +0.057 +0.026; +0.032 PASS | +0.020 +0.059 +0.029; +0.036 PASS | -0.182 -0.094 -0.139; -0.138 | -0.234 -0.101 -0.158; -0.164 | -0.182 -0.094 -0.137; -0.137 | -0.180 -0.100 -0.149; -0.143 | -0.326 -0.026 -0.041; -0.131 | -0.368 -0.203 -0.283; -0.285 |
| C_U2_clones_first | 0.70 | +0.016 +0.060 +0.028; +0.035 PASS | +0.021 +0.064 +0.034; +0.040 PASS | -0.174 -0.104 -0.112; -0.130 | -0.229 -0.113 -0.146; -0.163 | -0.174 -0.104 -0.110; -0.129 | -0.171 -0.114 -0.124; -0.136 | -0.331 -0.019 -0.033; -0.127 | -0.368 -0.212 -0.270; -0.283 |
| C_U2_clones_none | 0.70 | +0.020 +0.069 +0.039; +0.042 PASS | +0.028 +0.066 +0.034; +0.043 PASS | -0.081 +0.092 +0.082; +0.031 | -0.109 +0.113 +0.067; +0.023 | -0.081 +0.092 +0.082; +0.031 | -0.080 +0.108 +0.087; +0.038 | -0.184 +0.004 +0.001; -0.060 | -0.205 +0.038 +0.007; -0.053 |
| C_U2_clones_fastest | 0.70 | +0.016 +0.060 +0.028; +0.035 PASS | +0.021 +0.064 +0.034; +0.040 PASS | -0.174 -0.104 -0.112; -0.130 | -0.229 -0.113 -0.146; -0.163 | -0.174 -0.104 -0.110; -0.129 | -0.171 -0.114 -0.124; -0.136 | -0.331 -0.019 -0.033; -0.127 | -0.368 -0.212 -0.270; -0.283 |
| C_U3_clones_split | 0.70 | +0.021 +0.054 +0.023; +0.033 PASS | +0.024 +0.057 +0.025; +0.035 PASS | -0.106 -0.024 -0.043; -0.058 | -0.136 -0.046 -0.055; -0.079 | -0.106 -0.024 -0.041; -0.057 | -0.106 -0.023 -0.046; -0.058 | -0.211 -0.021 -0.020; -0.084 | -0.244 -0.138 -0.186; -0.189 |
| C_U3_clones_first | 0.70 | +0.022 +0.060 +0.024; +0.036 PASS | +0.025 +0.064 +0.027; +0.039 PASS | -0.090 -0.035 -0.031; -0.052 | -0.126 -0.060 -0.054; -0.080 | -0.090 -0.035 -0.029; -0.051 | -0.090 -0.038 -0.034; -0.054 | -0.211 -0.018 -0.015; -0.082 | -0.241 -0.150 -0.179; -0.190 |
| C_U3_clones_none | 0.70 | +0.029 +0.070 +0.042; +0.047 PASS | +0.034 +0.065 +0.032; +0.044 PASS | -0.025 +0.153 +0.139; +0.089 | -0.025 +0.158 +0.139; +0.090 | -0.025 +0.153 +0.139; +0.089 | -0.025 +0.172 +0.153; +0.100 | -0.081 +0.009 +0.019; -0.018 | -0.094 +0.096 +0.083; +0.028 |
| C_U3_clones_fastest | 0.70 | +0.022 +0.060 +0.024; +0.036 PASS | +0.025 +0.064 +0.027; +0.039 PASS | -0.090 -0.035 -0.031; -0.052 | -0.126 -0.060 -0.054; -0.080 | -0.090 -0.035 -0.029; -0.051 | -0.090 -0.038 -0.034; -0.054 | -0.211 -0.018 -0.015; -0.082 | -0.241 -0.150 -0.179; -0.190 |
| C_U4_clones_split | 0.70 | -0.000 +0.022 +0.009; +0.011 | +0.003 +0.021 +0.006; +0.010 | -0.032 +0.021 +0.001; -0.003 | -0.042 +0.017 -0.006; -0.010 | -0.032 +0.021 +0.002; -0.003 | -0.032 +0.025 +0.001; -0.002 | -0.121 -0.016 -0.012; -0.049 | -0.138 -0.062 -0.119; -0.106 |
| C_U4_clones_first | 0.70 | +0.004 +0.018 +0.007; +0.010 PASS | +0.006 +0.017 +0.008; +0.010 PASS | -0.020 +0.024 +0.010; +0.005 | -0.032 +0.010 -0.009; -0.010 | -0.020 +0.024 +0.011; +0.005 | -0.020 +0.020 +0.009; +0.003 | -0.120 -0.016 -0.006; -0.047 | -0.133 -0.065 -0.114; -0.104 |
| C_U4_clones_none | 0.70 | +0.006 +0.064 +0.048; +0.040 PASS | +0.010 +0.057 +0.040; +0.036 PASS | +0.033 +0.188 +0.163; +0.128 PASS | +0.047 +0.214 +0.154; +0.138 PASS | +0.033 +0.188 +0.162; +0.128 PASS | +0.032 +0.212 +0.176; +0.140 PASS | -0.003 +0.025 +0.024; +0.016 | -0.001 +0.175 +0.139; +0.104 |
| C_U4_clones_fastest | 0.70 | +0.004 +0.018 +0.007; +0.010 PASS | +0.006 +0.017 +0.008; +0.010 PASS | -0.020 +0.024 +0.010; +0.005 | -0.032 +0.010 -0.009; -0.010 | -0.020 +0.024 +0.011; +0.005 | -0.020 +0.020 +0.009; +0.003 | -0.120 -0.016 -0.006; -0.047 | -0.133 -0.065 -0.114; -0.104 |

PASS = pre-registered clone rule: positive on every seed and mean >= 2 SE (SE over seeds).

Collision rate of each policy (share of our offers that some rival also offered), mean over rounds:

| world | baseline | compete_mnl | learner | laneA | laneA_mask | laneA_2nd | laneA_pen.5 | laneA_mnlclone | laneA_L1 | laneA_fv.3 | laneA_fv1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C_U1_bots_split | 0.04 | 0.86 | 0.10 | 0.10 | 0.11 | 0.17 | 0.15 | 0.17 | 0.16 | 0.08 | 0.04 |
| C_U1_bots_first | 0.04 | 0.86 | 0.10 | 0.10 | 0.11 | 0.17 | 0.15 | 0.17 | 0.16 | 0.08 | 0.04 |
| C_U1_bots_none | 0.04 | 0.86 | 0.10 | 0.10 | 0.11 | 0.17 | 0.15 | 0.17 | 0.16 | 0.08 | 0.04 |
| C_U1_bots_fastest | 0.04 | 0.86 | 0.10 | 0.10 | 0.11 | 0.17 | 0.15 | 0.17 | 0.16 | 0.08 | 0.04 |
| C_U1_clones_split | 0.62 | 0.14 | 0.58 | 0.70 | 0.59 | 0.31 | 0.25 | 0.32 | 0.27 | 0.49 | 0.00 |
| C_U1_clones_first | 0.62 | 0.14 | 0.58 | 0.70 | 0.59 | 0.31 | 0.25 | 0.32 | 0.27 | 0.49 | 0.00 |
| C_U1_clones_none | 0.62 | 0.14 | 0.58 | 0.70 | 0.59 | 0.31 | 0.25 | 0.32 | 0.27 | 0.49 | 0.00 |
| C_U1_clones_fastest | 0.62 | 0.14 | 0.58 | 0.70 | 0.59 | 0.31 | 0.25 | 0.32 | 0.27 | 0.49 | 0.00 |
| C_U2_bots_split | 0.03 | 0.86 | 0.10 | 0.09 | 0.10 | 0.17 | 0.15 | 0.17 | 0.17 | 0.08 | 0.03 |
| C_U2_bots_first | 0.03 | 0.86 | 0.10 | 0.09 | 0.10 | 0.17 | 0.15 | 0.17 | 0.17 | 0.08 | 0.03 |
| C_U2_bots_none | 0.03 | 0.86 | 0.10 | 0.09 | 0.10 | 0.17 | 0.15 | 0.17 | 0.17 | 0.08 | 0.03 |
| C_U2_bots_fastest | 0.03 | 0.86 | 0.10 | 0.09 | 0.10 | 0.17 | 0.15 | 0.17 | 0.17 | 0.08 | 0.03 |
| C_U2_clones_split | 0.62 | 0.14 | 0.62 | 0.70 | 0.63 | 0.30 | 0.26 | 0.30 | 0.26 | 0.48 | 0.00 |
| C_U2_clones_first | 0.62 | 0.14 | 0.62 | 0.70 | 0.63 | 0.30 | 0.26 | 0.30 | 0.26 | 0.48 | 0.00 |
| C_U2_clones_none | 0.62 | 0.14 | 0.62 | 0.70 | 0.63 | 0.30 | 0.26 | 0.30 | 0.26 | 0.48 | 0.00 |
| C_U2_clones_fastest | 0.62 | 0.14 | 0.62 | 0.70 | 0.63 | 0.30 | 0.26 | 0.30 | 0.26 | 0.48 | 0.00 |
| C_U3_bots_split | 0.03 | 0.86 | 0.10 | 0.10 | 0.10 | 0.17 | 0.15 | 0.16 | 0.16 | 0.08 | 0.03 |
| C_U3_bots_first | 0.03 | 0.86 | 0.10 | 0.10 | 0.10 | 0.17 | 0.15 | 0.16 | 0.16 | 0.08 | 0.03 |
| C_U3_bots_none | 0.03 | 0.86 | 0.10 | 0.10 | 0.10 | 0.17 | 0.15 | 0.16 | 0.16 | 0.08 | 0.03 |
| C_U3_bots_fastest | 0.03 | 0.86 | 0.10 | 0.10 | 0.10 | 0.17 | 0.15 | 0.16 | 0.16 | 0.08 | 0.03 |
| C_U3_clones_split | 0.62 | 0.14 | 0.62 | 0.70 | 0.63 | 0.31 | 0.26 | 0.31 | 0.27 | 0.48 | 0.00 |
| C_U3_clones_first | 0.62 | 0.14 | 0.62 | 0.70 | 0.63 | 0.31 | 0.26 | 0.31 | 0.27 | 0.48 | 0.00 |
| C_U3_clones_none | 0.62 | 0.14 | 0.62 | 0.70 | 0.63 | 0.31 | 0.26 | 0.31 | 0.27 | 0.48 | 0.00 |
| C_U3_clones_fastest | 0.62 | 0.14 | 0.62 | 0.70 | 0.63 | 0.31 | 0.26 | 0.31 | 0.27 | 0.48 | 0.00 |
| C_U4_bots_split | 0.04 | 0.86 | 0.10 | 0.10 | 0.10 | 0.17 | 0.15 | 0.17 | 0.17 | 0.08 | 0.04 |
| C_U4_bots_first | 0.04 | 0.86 | 0.10 | 0.10 | 0.10 | 0.17 | 0.15 | 0.17 | 0.17 | 0.08 | 0.04 |
| C_U4_bots_none | 0.04 | 0.86 | 0.10 | 0.10 | 0.10 | 0.17 | 0.15 | 0.17 | 0.17 | 0.08 | 0.04 |
| C_U4_bots_fastest | 0.04 | 0.86 | 0.10 | 0.10 | 0.10 | 0.17 | 0.15 | 0.17 | 0.17 | 0.08 | 0.04 |
| C_U4_clones_split | 0.63 | 0.14 | 0.60 | 0.70 | 0.61 | 0.31 | 0.25 | 0.31 | 0.27 | 0.48 | 0.00 |
| C_U4_clones_first | 0.63 | 0.14 | 0.60 | 0.70 | 0.61 | 0.31 | 0.25 | 0.31 | 0.27 | 0.48 | 0.00 |
| C_U4_clones_none | 0.63 | 0.14 | 0.60 | 0.70 | 0.61 | 0.31 | 0.25 | 0.31 | 0.27 | 0.48 | 0.00 |
| C_U4_clones_fastest | 0.63 | 0.14 | 0.60 | 0.70 | 0.61 | 0.31 | 0.25 | 0.31 | 0.27 | 0.48 | 0.00 |

## Best policy per world (input for the switch rules)

- C_U1_bots_split: laneA_mask 0.432, learner 0.429, laneA 0.427; chosen default baseline 0.386
- C_U1_bots_first: laneA_mask 0.433, learner 0.431, laneA 0.426; chosen default baseline 0.386
- C_U1_bots_none: laneA_mask 0.405, learner 0.403, laneA 0.402; chosen default baseline 0.377
- C_U1_bots_fastest: laneA_mask 0.405, learner 0.403, laneA 0.402; chosen default baseline 0.391
- C_U1_clones_split: learner 0.346, laneA_mask 0.346, compete_mnl 0.341; chosen default baseline 0.300
- C_U1_clones_first: compete_mnl 0.345, learner 0.343, laneA_mask 0.343; chosen default baseline 0.301
- C_U1_clones_none: compete_mnl 0.308, laneA_L1 0.271, laneA_pen.5 0.270; chosen default baseline 0.124
- C_U1_clones_fastest: baseline 0.559, compete_mnl 0.380, learner 0.343; chosen default baseline 0.559
- C_U2_bots_split: laneA_mask 0.634, learner 0.630, laneA 0.601; chosen default baseline 0.573
- C_U2_bots_first: laneA_mask 0.634, learner 0.631, laneA 0.602; chosen default baseline 0.572
- C_U2_bots_none: laneA_mask 0.607, learner 0.601, laneA 0.574; chosen default baseline 0.562
- C_U2_bots_fastest: laneA_mask 0.607, learner 0.601, baseline 0.576; chosen default baseline 0.576
- C_U2_clones_split: laneA_mask 0.409, learner 0.405, laneA 0.373; chosen default baseline 0.357
- C_U2_clones_first: laneA_mask 0.412, learner 0.407, laneA 0.372; chosen default baseline 0.360
- C_U2_clones_none: compete_mnl 0.203, laneA_mask 0.184, learner 0.184; chosen default baseline 0.130
- C_U2_clones_fastest: baseline 0.688, laneA_mask 0.412, learner 0.407; chosen default baseline 0.688
- C_U3_bots_split: laneA_mask 0.550, learner 0.547, laneA 0.520; chosen default baseline 0.498
- C_U3_bots_first: laneA_mask 0.551, learner 0.548, laneA 0.521; chosen default baseline 0.497
- C_U3_bots_none: laneA_mask 0.523, learner 0.519, laneA 0.494; chosen default baseline 0.487
- C_U3_bots_fastest: laneA_mask 0.523, learner 0.519, baseline 0.503; chosen default baseline 0.503
- C_U3_clones_split: laneA_mask 0.381, learner 0.379, laneA 0.346; chosen default baseline 0.331
- C_U3_clones_first: laneA_mask 0.385, learner 0.382, laneA 0.347; chosen default baseline 0.333
- C_U3_clones_none: compete_mnl 0.266, laneA_L1 0.228, laneA_pen.5 0.218; chosen default baseline 0.119
- C_U3_clones_fastest: baseline 0.645, laneA_mask 0.385, learner 0.382; chosen default baseline 0.645
- C_U4_bots_split: laneA_mask 0.431, learner 0.428, laneA 0.427; chosen default baseline 0.386
- C_U4_bots_first: laneA_mask 0.432, learner 0.430, laneA 0.426; chosen default baseline 0.386
- C_U4_bots_none: laneA_mask 0.402, learner 0.400, laneA 0.399; chosen default baseline 0.376
- C_U4_bots_fastest: laneA_mask 0.402, learner 0.400, laneA 0.399; chosen default baseline 0.390
- C_U4_clones_split: learner 0.344, laneA_mask 0.344, laneA 0.334; chosen default baseline 0.303
- C_U4_clones_first: laneA_mask 0.342, learner 0.341, compete_mnl 0.338; chosen default baseline 0.306
- C_U4_clones_none: compete_mnl 0.297, laneA_L1 0.262, laneA_pen.5 0.260; chosen default baseline 0.115
- C_U4_clones_fastest: baseline 0.583, compete_mnl 0.376, laneA_mask 0.342; chosen default baseline 0.583

## Grid C marginals: mean share over the other two axes and the seeds


**By user model**

| policy | U1 | U2 | U3 | U4 | worst cell (world) |
|---|---|---|---|---|---|
| baseline | 0.353 | 0.477 | 0.427 | 0.356 | 0.115 (C_U4_clones_none) |
| compete_mnl | 0.299 | 0.253 | 0.280 | 0.298 | 0.065 (C_U1_bots_none) |
| learner | 0.360 | 0.483 | 0.431 | 0.356 | 0.162 (C_U4_clones_none) |
| laneA | 0.347 | 0.451 | 0.399 | 0.346 | 0.122 (C_U4_clones_none) |
| laneA_mask | 0.361 | 0.487 | 0.434 | 0.357 | 0.158 (C_U4_clones_none) |
| laneA_2nd | 0.345 | 0.327 | 0.340 | 0.342 | 0.172 (C_U2_clones_none) |
| laneA_pen.5 | 0.335 | 0.271 | 0.303 | 0.330 | 0.164 (C_U2_clones_none) |
| laneA_mnlclone | 0.345 | 0.328 | 0.341 | 0.342 | 0.172 (C_U2_clones_none) |
| laneA_L1 | 0.346 | 0.320 | 0.336 | 0.342 | 0.180 (C_U2_clones_none) |
| laneA_fv.3 | 0.300 | 0.321 | 0.312 | 0.300 | 0.081 (C_U2_clones_none) |
| laneA_fv1 | 0.244 | 0.128 | 0.179 | 0.240 | 0.088 (C_U2_clones_none) |

**By rivals**

| policy | bots | clones | worst cell (world) |
|---|---|---|---|
| baseline | 0.459 | 0.347 | 0.115 (C_U4_clones_none) |
| compete_mnl | 0.263 | 0.301 | 0.065 (C_U1_bots_none) |
| learner | 0.495 | 0.320 | 0.162 (C_U4_clones_none) |
| laneA | 0.481 | 0.291 | 0.122 (C_U4_clones_none) |
| laneA_mask | 0.498 | 0.321 | 0.158 (C_U4_clones_none) |
| laneA_2nd | 0.395 | 0.282 | 0.172 (C_U2_clones_none) |
| laneA_pen.5 | 0.351 | 0.268 | 0.164 (C_U2_clones_none) |
| laneA_mnlclone | 0.396 | 0.282 | 0.172 (C_U2_clones_none) |
| laneA_L1 | 0.389 | 0.283 | 0.180 (C_U2_clones_none) |
| laneA_fv.3 | 0.385 | 0.231 | 0.081 (C_U2_clones_none) |
| laneA_fv1 | 0.219 | 0.176 | 0.088 (C_U2_clones_none) |

**By collision rule**

| policy | split | first | none | fastest | worst cell (world) |
|---|---|---|---|---|---|
| baseline | 0.392 | 0.392 | 0.286 | 0.542 | 0.115 (C_U4_clones_none) |
| compete_mnl | 0.317 | 0.319 | 0.169 | 0.325 | 0.065 (C_U1_bots_none) |
| learner | 0.438 | 0.439 | 0.328 | 0.425 | 0.162 (C_U4_clones_none) |
| laneA | 0.420 | 0.419 | 0.299 | 0.406 | 0.122 (C_U4_clones_none) |
| laneA_mask | 0.441 | 0.441 | 0.329 | 0.427 | 0.158 (C_U4_clones_none) |
| laneA_2nd | 0.358 | 0.362 | 0.297 | 0.337 | 0.172 (C_U2_clones_none) |
| laneA_pen.5 | 0.327 | 0.328 | 0.279 | 0.305 | 0.164 (C_U2_clones_none) |
| laneA_mnlclone | 0.359 | 0.363 | 0.298 | 0.337 | 0.172 (C_U2_clones_none) |
| laneA_L1 | 0.355 | 0.358 | 0.300 | 0.332 | 0.180 (C_U2_clones_none) |
| laneA_fv.3 | 0.331 | 0.333 | 0.247 | 0.322 | 0.081 (C_U2_clones_none) |
| laneA_fv1 | 0.199 | 0.199 | 0.197 | 0.197 | 0.088 (C_U2_clones_none) |
