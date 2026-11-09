# Scenario sweep results

Grid: 1500 users, 600 items, 600 requests/round, 4 rounds.
Seeds [0, 1, 2]. Cell = our expected choice share (sum of MNL probabilities with split credit / expected choices; skips earn nothing in typed worlds), mean over the 4 rounds and the seeds. **Bold** = best in the world. Paired: same worlds, users, rivals and noise for every policy.

| world | baseline | greedy | compete.5 | compete1 | compete_mnl | learner | laneA | laneA_mask | laneA_2nd | laneA_3rd | laneA_pen.5 | laneA_pen1 | laneA_mnlclone | recentfirst.05 | recentfirst.2 | recentfirst.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.246 | 0.205 | 0.204 | 0.201 | 0.205 | 0.225 | 0.237 | 0.228 | 0.209 | 0.206 | 0.202 | 0.202 | 0.209 | 0.259 | **0.278** | **0.278** |
| beta_lo | 0.246 | 0.205 | 0.203 | 0.201 | 0.204 | 0.225 | 0.237 | 0.228 | 0.209 | 0.206 | 0.202 | 0.202 | 0.209 | 0.259 | **0.278** | **0.278** |
| beta_hi | 0.246 | 0.204 | 0.203 | 0.201 | 0.204 | 0.225 | 0.237 | 0.228 | 0.209 | 0.206 | 0.202 | 0.202 | 0.209 | 0.259 | **0.278** | **0.278** |
| gamma_lo | 0.246 | 0.205 | 0.203 | 0.201 | 0.204 | 0.225 | 0.237 | 0.228 | 0.209 | 0.206 | 0.202 | 0.202 | 0.209 | 0.259 | **0.278** | **0.278** |
| gamma_hi | 0.246 | 0.205 | 0.204 | 0.201 | 0.204 | 0.225 | 0.237 | 0.228 | 0.209 | 0.206 | 0.202 | 0.202 | 0.209 | 0.259 | **0.278** | **0.278** |
| c0_lo | 0.246 | 0.205 | 0.203 | 0.201 | 0.204 | 0.225 | 0.237 | 0.228 | 0.209 | 0.206 | 0.202 | 0.202 | 0.209 | 0.259 | **0.278** | **0.278** |
| c0_hi | 0.246 | 0.205 | 0.203 | 0.201 | 0.204 | 0.225 | 0.237 | 0.228 | 0.209 | 0.206 | 0.202 | 0.202 | 0.209 | 0.259 | **0.278** | **0.278** |
| popbias | 0.246 | 0.205 | 0.203 | 0.201 | 0.204 | 0.225 | 0.237 | 0.228 | 0.209 | 0.206 | 0.202 | 0.202 | 0.209 | 0.259 | **0.278** | **0.278** |
| novelty | 0.220 | 0.237 | 0.236 | 0.233 | 0.236 | 0.236 | 0.244 | 0.238 | 0.222 | 0.221 | 0.223 | 0.223 | 0.222 | 0.253 | **0.257** | **0.257** |
| hist_short | 0.246 | 0.205 | 0.204 | 0.201 | 0.204 | 0.225 | 0.237 | 0.228 | 0.209 | 0.206 | 0.202 | 0.202 | 0.209 | 0.259 | **0.278** | **0.278** |
| hist_long | 0.246 | 0.205 | 0.203 | 0.201 | 0.204 | 0.225 | 0.237 | 0.228 | 0.209 | 0.206 | 0.202 | 0.202 | 0.209 | 0.259 | **0.278** | **0.278** |
| cold20 | 0.246 | 0.205 | 0.203 | 0.201 | 0.204 | 0.225 | 0.237 | 0.228 | 0.209 | 0.206 | 0.202 | 0.202 | 0.209 | 0.259 | **0.278** | **0.278** |
| cold50 | 0.246 | 0.205 | 0.203 | 0.201 | 0.204 | 0.225 | 0.237 | 0.228 | 0.209 | 0.206 | 0.202 | 0.202 | 0.209 | 0.259 | **0.278** | **0.278** |
| h3_bots | 0.340 | 0.153 | 0.157 | 0.158 | 0.156 | 0.271 | 0.281 | 0.270 | 0.245 | 0.241 | 0.233 | 0.233 | 0.245 | 0.312 | 0.344 | **0.344** |
| h2_clones | **0.460** | 0.348 | 0.345 | 0.343 | 0.347 | 0.355 | 0.349 | 0.356 | 0.345 | 0.350 | 0.317 | 0.317 | 0.345 | 0.406 | 0.460 | 0.460 |
| h2_twin | **0.471** | 0.362 | 0.360 | 0.358 | 0.362 | 0.338 | 0.298 | 0.333 | 0.361 | 0.365 | 0.300 | 0.300 | 0.361 | 0.391 | 0.464 | 0.464 |
| h2_mix | 0.254 | 0.217 | 0.215 | 0.214 | 0.216 | 0.216 | 0.211 | 0.215 | 0.212 | 0.218 | 0.195 | 0.195 | 0.212 | 0.246 | **0.282** | **0.282** |
| release_all | 0.246 | 0.205 | 0.204 | 0.202 | 0.204 | 0.225 | 0.237 | 0.228 | 0.209 | 0.206 | 0.202 | 0.202 | 0.209 | 0.259 | **0.278** | **0.278** |
| v3_typed | 0.247 | 0.204 | 0.203 | 0.201 | 0.204 | 0.225 | 0.237 | 0.228 | 0.208 | 0.205 | 0.201 | 0.201 | 0.208 | 0.259 | **0.279** | **0.279** |
| v3_full | 0.229 | 0.225 | 0.223 | 0.222 | 0.224 | 0.231 | 0.239 | 0.231 | 0.216 | 0.215 | 0.212 | 0.212 | 0.216 | 0.253 | **0.264** | **0.264** |
| h2_v3 | **0.428** | 0.370 | 0.367 | 0.363 | 0.367 | 0.353 | 0.341 | 0.353 | 0.351 | 0.355 | 0.331 | 0.331 | 0.351 | 0.385 | 0.426 | 0.426 |
| kuai_weak | 0.246 | 0.204 | 0.203 | 0.201 | 0.204 | 0.225 | 0.237 | 0.228 | 0.209 | 0.206 | 0.202 | 0.202 | 0.209 | 0.259 | **0.278** | **0.278** |
| kuai_repeat | 0.246 | 0.205 | 0.204 | 0.201 | 0.204 | 0.225 | 0.237 | 0.228 | 0.209 | 0.206 | 0.202 | 0.202 | 0.209 | 0.259 | **0.278** | **0.278** |

## Ranking over worlds

| policy | median share | worst share (world) | median regret | worst regret (world) | worst vs baseline | round-1 median |
|---|---|---|---|---|---|---|
| recentfirst.2 | 0.278 | 0.257 (novelty) | +0.000 | -0.007 (h2_twin) | -0.007 | 0.283 |
| recentfirst.5 | 0.278 | 0.257 (novelty) | +0.000 | -0.007 (h2_twin) | -0.007 | 0.283 |
| recentfirst.05 | 0.259 | 0.246 (h2_mix) | -0.019 | -0.080 (h2_twin) | -0.080 | 0.265 |
| baseline | 0.246 | 0.220 (novelty) | -0.032 | -0.037 (novelty) | +0.000 | 0.243 |
| laneA | 0.237 | 0.211 (h2_mix) | -0.041 | -0.173 (h2_twin) | -0.173 | 0.244 |
| laneA_mask | 0.228 | 0.215 (h2_mix) | -0.051 | -0.138 (h2_twin) | -0.138 | 0.244 |
| learner | 0.225 | 0.216 (h2_mix) | -0.054 | -0.133 (h2_twin) | -0.133 | 0.243 |
| laneA_2nd | 0.209 | 0.208 (v3_typed) | -0.070 | -0.115 (h2_clones) | -0.115 | 0.213 |
| laneA_mnlclone | 0.209 | 0.208 (v3_typed) | -0.070 | -0.115 (h2_clones) | -0.115 | 0.213 |
| laneA_3rd | 0.206 | 0.205 (v3_typed) | -0.073 | -0.110 (h2_clones) | -0.110 | 0.210 |
| greedy | 0.205 | 0.153 (h3_bots) | -0.074 | -0.192 (h3_bots) | -0.187 | 0.207 |
| compete_mnl | 0.204 | 0.156 (h3_bots) | -0.074 | -0.189 (h3_bots) | -0.184 | 0.207 |
| compete.5 | 0.203 | 0.157 (h3_bots) | -0.075 | -0.187 (h3_bots) | -0.183 | 0.207 |
| laneA_pen.5 | 0.202 | 0.195 (h2_mix) | -0.077 | -0.171 (h2_twin) | -0.171 | 0.209 |
| laneA_pen1 | 0.202 | 0.195 (h2_mix) | -0.077 | -0.171 (h2_twin) | -0.171 | 0.209 |
| compete1 | 0.201 | 0.158 (h3_bots) | -0.077 | -0.186 (h3_bots) | -0.182 | 0.206 |

## Decision (rule pre-registered in `phase2/market/SWEEP_PREREG.md`)

- Eligible (never more than 0.010 below baseline in any world): baseline, recentfirst.2, recentfirst.5
- Within 0.005 of the best median regret (+0.000): recentfirst.2, recentfirst.5
- **Chosen default: `recentfirst.2`** (best worst-case regret among those).

## Clone rivals (H2): collision rate and 2nd-best / penalty vs lane A best

| world | laneA collision rate | learner - laneA (per seed; mean) | laneA_mask - laneA (per seed; mean) | laneA_2nd - laneA (per seed; mean) | laneA_3rd - laneA (per seed; mean) | laneA_pen.5 - laneA (per seed; mean) | laneA_pen1 - laneA (per seed; mean) | laneA_mnlclone - laneA (per seed; mean) |
|---|---|---|---|---|---|---|---|---|
| h2_clones | 0.62 | +0.006 +0.008 +0.005; +0.006 PASS | +0.004 +0.008 +0.009; +0.007 PASS | -0.004 -0.000 -0.008; -0.004 | -0.001 +0.002 +0.002; +0.001 | -0.033 -0.031 -0.032; -0.032 | -0.033 -0.031 -0.032; -0.032 | -0.004 -0.000 -0.008; -0.004 |
| h2_twin | 1.00 | +0.036 +0.038 +0.046; +0.040 PASS | +0.032 +0.037 +0.036; +0.035 PASS | +0.065 +0.068 +0.058; +0.063 PASS | +0.068 +0.065 +0.068; +0.067 PASS | +0.002 +0.002 +0.003; +0.002 PASS | +0.002 +0.002 +0.003; +0.002 PASS | +0.065 +0.068 +0.058; +0.063 PASS |
| h2_mix | 0.62 | +0.004 +0.007 +0.004; +0.005 PASS | +0.003 +0.007 +0.001; +0.004 PASS | +0.002 +0.006 -0.005; +0.001 | +0.007 +0.009 +0.006; +0.007 PASS | -0.016 -0.015 -0.018; -0.016 | -0.016 -0.015 -0.018; -0.016 | +0.002 +0.006 -0.005; +0.001 |
| h2_v3 | 0.59 | +0.010 +0.013 +0.013; +0.012 PASS | +0.007 +0.013 +0.016; +0.012 PASS | +0.009 +0.010 +0.011; +0.010 PASS | +0.014 +0.011 +0.019; +0.014 PASS | -0.014 -0.007 -0.008; -0.010 | -0.014 -0.007 -0.008; -0.010 | +0.009 +0.010 +0.011; +0.010 PASS |

PASS = pre-registered clone rule: positive on every seed and mean >= 2 SE (SE over seeds).

Collision rate of each policy (share of our offers that some rival also offered), mean over rounds:

| world | baseline | greedy | compete.5 | compete1 | compete_mnl | learner | laneA | laneA_mask | laneA_2nd | laneA_3rd | laneA_pen.5 | laneA_pen1 | laneA_mnlclone | recentfirst.05 | recentfirst.2 | recentfirst.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.70 | 0.02 | 0.02 | 0.02 | 0.02 | 0.15 | 0.18 | 0.16 | 0.11 | 0.09 | 0.01 | 0.01 | 0.11 | 0.29 | 0.41 | 0.41 |
| beta_lo | 0.70 | 0.02 | 0.02 | 0.02 | 0.02 | 0.15 | 0.18 | 0.16 | 0.11 | 0.09 | 0.01 | 0.01 | 0.11 | 0.29 | 0.41 | 0.41 |
| beta_hi | 0.70 | 0.02 | 0.02 | 0.02 | 0.02 | 0.15 | 0.18 | 0.16 | 0.11 | 0.09 | 0.01 | 0.01 | 0.11 | 0.29 | 0.41 | 0.41 |
| gamma_lo | 0.70 | 0.02 | 0.02 | 0.02 | 0.02 | 0.15 | 0.18 | 0.16 | 0.11 | 0.09 | 0.01 | 0.01 | 0.11 | 0.29 | 0.41 | 0.41 |
| gamma_hi | 0.70 | 0.02 | 0.02 | 0.02 | 0.02 | 0.15 | 0.18 | 0.16 | 0.11 | 0.09 | 0.01 | 0.01 | 0.11 | 0.29 | 0.41 | 0.41 |
| c0_lo | 0.70 | 0.02 | 0.02 | 0.02 | 0.02 | 0.15 | 0.18 | 0.16 | 0.11 | 0.09 | 0.01 | 0.01 | 0.11 | 0.29 | 0.41 | 0.41 |
| c0_hi | 0.70 | 0.02 | 0.02 | 0.02 | 0.02 | 0.15 | 0.18 | 0.16 | 0.11 | 0.09 | 0.01 | 0.01 | 0.11 | 0.29 | 0.41 | 0.41 |
| popbias | 0.70 | 0.02 | 0.02 | 0.02 | 0.02 | 0.15 | 0.18 | 0.16 | 0.11 | 0.09 | 0.01 | 0.01 | 0.11 | 0.29 | 0.41 | 0.41 |
| novelty | 0.70 | 0.02 | 0.02 | 0.02 | 0.02 | 0.15 | 0.18 | 0.16 | 0.11 | 0.08 | 0.01 | 0.01 | 0.11 | 0.29 | 0.41 | 0.41 |
| hist_short | 0.70 | 0.02 | 0.02 | 0.02 | 0.02 | 0.15 | 0.18 | 0.16 | 0.11 | 0.09 | 0.01 | 0.01 | 0.11 | 0.29 | 0.41 | 0.41 |
| hist_long | 0.70 | 0.02 | 0.02 | 0.02 | 0.02 | 0.15 | 0.18 | 0.16 | 0.11 | 0.09 | 0.01 | 0.01 | 0.11 | 0.29 | 0.41 | 0.41 |
| cold20 | 0.70 | 0.02 | 0.02 | 0.02 | 0.02 | 0.15 | 0.18 | 0.16 | 0.11 | 0.09 | 0.01 | 0.01 | 0.11 | 0.29 | 0.41 | 0.41 |
| cold50 | 0.70 | 0.02 | 0.02 | 0.02 | 0.02 | 0.15 | 0.18 | 0.16 | 0.11 | 0.09 | 0.01 | 0.01 | 0.11 | 0.29 | 0.41 | 0.41 |
| h3_bots | 0.08 | 0.99 | 0.93 | 0.90 | 0.96 | 0.06 | 0.06 | 0.06 | 0.06 | 0.04 | 0.01 | 0.01 | 0.06 | 0.08 | 0.11 | 0.10 |
| h2_clones | 0.17 | 0.00 | 0.00 | 0.00 | 0.00 | 0.40 | 0.62 | 0.44 | 0.21 | 0.10 | 0.29 | 0.29 | 0.21 | 0.53 | 0.35 | 0.35 |
| h2_twin | 0.20 | 0.00 | 0.00 | 0.00 | 0.00 | 0.60 | 1.00 | 0.67 | 0.18 | 0.06 | 0.49 | 0.49 | 0.18 | 0.73 | 0.42 | 0.42 |
| h2_mix | 0.73 | 0.00 | 0.00 | 0.00 | 0.00 | 0.42 | 0.62 | 0.46 | 0.24 | 0.11 | 0.28 | 0.28 | 0.24 | 0.60 | 0.54 | 0.54 |
| release_all | 0.70 | 0.02 | 0.02 | 0.02 | 0.02 | 0.15 | 0.18 | 0.16 | 0.11 | 0.09 | 0.01 | 0.01 | 0.11 | 0.29 | 0.41 | 0.41 |
| v3_typed | 0.70 | 0.02 | 0.02 | 0.02 | 0.02 | 0.15 | 0.18 | 0.16 | 0.11 | 0.08 | 0.01 | 0.01 | 0.11 | 0.29 | 0.41 | 0.41 |
| v3_full | 0.71 | 0.03 | 0.02 | 0.02 | 0.03 | 0.14 | 0.19 | 0.13 | 0.11 | 0.09 | 0.01 | 0.01 | 0.11 | 0.30 | 0.43 | 0.43 |
| h2_v3 | 0.22 | 0.00 | 0.00 | 0.00 | 0.00 | 0.35 | 0.59 | 0.39 | 0.18 | 0.08 | 0.24 | 0.24 | 0.18 | 0.52 | 0.37 | 0.37 |
| kuai_weak | 0.70 | 0.02 | 0.02 | 0.02 | 0.02 | 0.15 | 0.18 | 0.16 | 0.11 | 0.09 | 0.01 | 0.01 | 0.11 | 0.29 | 0.41 | 0.41 |
| kuai_repeat | 0.70 | 0.02 | 0.02 | 0.02 | 0.02 | 0.15 | 0.18 | 0.16 | 0.11 | 0.09 | 0.01 | 0.01 | 0.11 | 0.29 | 0.41 | 0.41 |

## Best policy per world (input for the switch rules)

- base: recentfirst.2 0.278, recentfirst.5 0.278, recentfirst.05 0.259; chosen default recentfirst.2 0.278
- beta_lo: recentfirst.2 0.278, recentfirst.5 0.278, recentfirst.05 0.259; chosen default recentfirst.2 0.278
- beta_hi: recentfirst.2 0.278, recentfirst.5 0.278, recentfirst.05 0.259; chosen default recentfirst.2 0.278
- gamma_lo: recentfirst.2 0.278, recentfirst.5 0.278, recentfirst.05 0.259; chosen default recentfirst.2 0.278
- gamma_hi: recentfirst.2 0.278, recentfirst.5 0.278, recentfirst.05 0.259; chosen default recentfirst.2 0.278
- c0_lo: recentfirst.2 0.278, recentfirst.5 0.278, recentfirst.05 0.259; chosen default recentfirst.2 0.278
- c0_hi: recentfirst.2 0.278, recentfirst.5 0.278, recentfirst.05 0.259; chosen default recentfirst.2 0.278
- popbias: recentfirst.2 0.278, recentfirst.5 0.278, recentfirst.05 0.259; chosen default recentfirst.2 0.278
- novelty: recentfirst.2 0.257, recentfirst.5 0.257, recentfirst.05 0.253; chosen default recentfirst.2 0.257
- hist_short: recentfirst.2 0.278, recentfirst.5 0.278, recentfirst.05 0.259; chosen default recentfirst.2 0.278
- hist_long: recentfirst.2 0.278, recentfirst.5 0.278, recentfirst.05 0.259; chosen default recentfirst.2 0.278
- cold20: recentfirst.2 0.278, recentfirst.5 0.278, recentfirst.05 0.259; chosen default recentfirst.2 0.278
- cold50: recentfirst.2 0.278, recentfirst.5 0.278, recentfirst.05 0.259; chosen default recentfirst.2 0.278
- h3_bots: recentfirst.5 0.344, recentfirst.2 0.344, baseline 0.340; chosen default recentfirst.2 0.344
- h2_clones: baseline 0.460, recentfirst.2 0.460, recentfirst.5 0.460; chosen default recentfirst.2 0.460
- h2_twin: baseline 0.471, recentfirst.2 0.464, recentfirst.5 0.464; chosen default recentfirst.2 0.464
- h2_mix: recentfirst.2 0.282, recentfirst.5 0.282, baseline 0.254; chosen default recentfirst.2 0.282
- release_all: recentfirst.2 0.278, recentfirst.5 0.278, recentfirst.05 0.259; chosen default recentfirst.2 0.278
- v3_typed: recentfirst.2 0.279, recentfirst.5 0.279, recentfirst.05 0.259; chosen default recentfirst.2 0.279
- v3_full: recentfirst.2 0.264, recentfirst.5 0.264, recentfirst.05 0.253; chosen default recentfirst.2 0.264
- h2_v3: baseline 0.428, recentfirst.2 0.426, recentfirst.5 0.426; chosen default recentfirst.2 0.426
- kuai_weak: recentfirst.2 0.278, recentfirst.5 0.278, recentfirst.05 0.259; chosen default recentfirst.2 0.278
- kuai_repeat: recentfirst.2 0.278, recentfirst.5 0.278, recentfirst.05 0.259; chosen default recentfirst.2 0.278
