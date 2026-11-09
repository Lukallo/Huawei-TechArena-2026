# Scenario sweep results

Grid: 1500 users, 600 items, 600 requests/round, 4 rounds.
Seeds [0, 1, 2]. Cell = our expected choice share (sum of MNL probabilities with split credit / expected choices; skips earn nothing in typed worlds), mean over the 4 rounds and the seeds. **Bold** = best in the world. Paired: same worlds, users, rivals and noise for every policy.

| world | baseline | greedy | compete.5 | compete1 | compete_mnl | learner | laneA | laneA_mask | laneA_2nd | laneA_3rd | laneA_pen.5 | laneA_pen1 | laneA_mnlclone | recentfirst.05 | recentfirst.2 | recentfirst.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.274 | 0.161 | 0.161 | 0.160 | 0.161 | 0.184 | 0.179 | 0.183 | 0.171 | 0.169 | 0.170 | 0.172 | 0.171 | 0.189 | 0.225 | **0.276** |
| beta_lo | 0.274 | 0.161 | 0.161 | 0.160 | 0.161 | 0.184 | 0.179 | 0.183 | 0.171 | 0.169 | 0.170 | 0.172 | 0.171 | 0.189 | 0.225 | **0.276** |
| beta_hi | 0.274 | 0.160 | 0.161 | 0.160 | 0.161 | 0.184 | 0.179 | 0.183 | 0.171 | 0.169 | 0.170 | 0.172 | 0.171 | 0.189 | 0.225 | **0.276** |
| gamma_lo | 0.274 | 0.161 | 0.160 | 0.160 | 0.161 | 0.184 | 0.179 | 0.183 | 0.171 | 0.169 | 0.170 | 0.172 | 0.171 | 0.189 | 0.225 | **0.276** |
| gamma_hi | 0.274 | 0.161 | 0.161 | 0.161 | 0.161 | 0.184 | 0.179 | 0.183 | 0.171 | 0.169 | 0.170 | 0.172 | 0.171 | 0.189 | 0.225 | **0.276** |
| c0_lo | 0.274 | 0.161 | 0.161 | 0.160 | 0.161 | 0.184 | 0.179 | 0.183 | 0.171 | 0.169 | 0.170 | 0.172 | 0.171 | 0.189 | 0.225 | **0.276** |
| c0_hi | 0.274 | 0.161 | 0.161 | 0.160 | 0.161 | 0.184 | 0.179 | 0.183 | 0.171 | 0.169 | 0.170 | 0.172 | 0.171 | 0.189 | 0.225 | **0.276** |
| popbias | 0.274 | 0.161 | 0.161 | 0.161 | 0.161 | 0.184 | 0.179 | 0.183 | 0.171 | 0.169 | 0.170 | 0.172 | 0.171 | 0.189 | 0.225 | **0.276** |
| novelty | 0.249 | 0.191 | 0.191 | 0.191 | 0.191 | 0.202 | 0.199 | 0.201 | 0.189 | 0.188 | 0.192 | 0.194 | 0.189 | 0.206 | 0.231 | **0.267** |
| hist_short | 0.274 | 0.161 | 0.160 | 0.160 | 0.161 | 0.184 | 0.179 | 0.183 | 0.171 | 0.169 | 0.170 | 0.172 | 0.171 | 0.189 | 0.225 | **0.276** |
| hist_long | 0.274 | 0.161 | 0.161 | 0.160 | 0.161 | 0.184 | 0.179 | 0.183 | 0.171 | 0.169 | 0.170 | 0.172 | 0.171 | 0.189 | 0.225 | **0.276** |
| cold20 | 0.274 | 0.161 | 0.161 | 0.160 | 0.161 | 0.184 | 0.179 | 0.183 | 0.171 | 0.169 | 0.170 | 0.172 | 0.171 | 0.189 | 0.225 | **0.276** |
| cold50 | 0.274 | 0.161 | 0.161 | 0.160 | 0.161 | 0.184 | 0.179 | 0.183 | 0.171 | 0.169 | 0.170 | 0.172 | 0.171 | 0.189 | 0.225 | **0.276** |
| h3_bots | **0.403** | 0.131 | 0.136 | 0.138 | 0.134 | 0.236 | 0.231 | 0.238 | 0.221 | 0.219 | 0.218 | 0.218 | 0.221 | 0.246 | 0.301 | 0.374 |
| h2_clones | **0.470** | 0.266 | 0.265 | 0.265 | 0.267 | 0.265 | 0.251 | 0.265 | 0.258 | 0.255 | 0.236 | 0.242 | 0.258 | 0.269 | 0.345 | 0.436 |
| h2_twin | **0.547** | 0.327 | 0.327 | 0.327 | 0.327 | 0.304 | 0.248 | 0.302 | 0.342 | 0.334 | 0.254 | 0.273 | 0.342 | 0.291 | 0.415 | 0.524 |
| h2_mix | 0.296 | 0.174 | 0.173 | 0.173 | 0.174 | 0.182 | 0.175 | 0.183 | 0.179 | 0.177 | 0.162 | 0.167 | 0.179 | 0.187 | 0.235 | **0.300** |
| release_all | 0.274 | 0.161 | 0.161 | 0.161 | 0.161 | 0.184 | 0.179 | 0.183 | 0.171 | 0.169 | 0.170 | 0.172 | 0.171 | 0.189 | 0.225 | **0.276** |
| v3_typed | 0.275 | 0.159 | 0.159 | 0.158 | 0.159 | 0.183 | 0.178 | 0.182 | 0.170 | 0.168 | 0.170 | 0.171 | 0.170 | 0.188 | 0.225 | **0.277** |
| v3_full | 0.260 | 0.181 | 0.180 | 0.179 | 0.181 | 0.195 | 0.192 | 0.194 | 0.182 | 0.184 | 0.185 | 0.185 | 0.182 | 0.201 | 0.231 | **0.272** |
| h2_v3 | **0.438** | 0.290 | 0.289 | 0.288 | 0.288 | 0.272 | 0.259 | 0.273 | 0.265 | 0.264 | 0.248 | 0.252 | 0.265 | 0.273 | 0.333 | 0.412 |
| kuai_weak | 0.274 | 0.161 | 0.161 | 0.161 | 0.161 | 0.184 | 0.179 | 0.183 | 0.171 | 0.169 | 0.170 | 0.172 | 0.171 | 0.189 | 0.225 | **0.276** |
| kuai_repeat | 0.274 | 0.161 | 0.161 | 0.161 | 0.161 | 0.184 | 0.179 | 0.183 | 0.171 | 0.169 | 0.170 | 0.172 | 0.171 | 0.189 | 0.225 | **0.276** |

## Ranking over worlds

| policy | median share | worst share (world) | median regret | worst regret (world) | worst vs baseline | round-1 median |
|---|---|---|---|---|---|---|
| recentfirst.5 | 0.276 | 0.267 (novelty) | +0.000 | -0.034 (h2_clones) | -0.034 | 0.280 |
| baseline | 0.274 | 0.249 (novelty) | -0.002 | -0.019 (novelty) | +0.000 | 0.259 |
| recentfirst.2 | 0.225 | 0.225 (v3_typed) | -0.051 | -0.132 (h2_twin) | -0.132 | 0.226 |
| recentfirst.05 | 0.189 | 0.187 (h2_mix) | -0.088 | -0.256 (h2_twin) | -0.256 | 0.193 |
| learner | 0.184 | 0.182 (h2_mix) | -0.092 | -0.243 (h2_twin) | -0.243 | 0.188 |
| laneA_mask | 0.183 | 0.182 (v3_typed) | -0.093 | -0.244 (h2_twin) | -0.244 | 0.187 |
| laneA | 0.179 | 0.175 (h2_mix) | -0.097 | -0.299 (h2_twin) | -0.299 | 0.187 |
| laneA_pen1 | 0.172 | 0.167 (h2_mix) | -0.105 | -0.274 (h2_twin) | -0.274 | 0.183 |
| laneA_2nd | 0.171 | 0.170 (v3_typed) | -0.105 | -0.212 (h2_clones) | -0.212 | 0.176 |
| laneA_mnlclone | 0.171 | 0.170 (v3_typed) | -0.105 | -0.212 (h2_clones) | -0.212 | 0.176 |
| laneA_pen.5 | 0.170 | 0.162 (h2_mix) | -0.106 | -0.293 (h2_twin) | -0.293 | 0.180 |
| laneA_3rd | 0.169 | 0.168 (v3_typed) | -0.107 | -0.215 (h2_clones) | -0.215 | 0.168 |
| greedy | 0.161 | 0.131 (h3_bots) | -0.115 | -0.272 (h3_bots) | -0.272 | 0.161 |
| compete_mnl | 0.161 | 0.134 (h3_bots) | -0.116 | -0.269 (h3_bots) | -0.269 | 0.160 |
| compete.5 | 0.161 | 0.136 (h3_bots) | -0.116 | -0.267 (h3_bots) | -0.267 | 0.159 |
| compete1 | 0.160 | 0.138 (h3_bots) | -0.116 | -0.265 (h3_bots) | -0.265 | 0.160 |

## Decision (rule pre-registered in `phase2/market/SWEEP_PREREG.md`)

- Eligible (never more than 0.010 below baseline in any world): baseline
- Within 0.005 of the best median regret (-0.002): baseline
- **Chosen default: `baseline`** (best worst-case regret among those).

## Clone rivals (H2): collision rate and 2nd-best / penalty vs lane A best

| world | laneA collision rate | learner - laneA (per seed; mean) | laneA_mask - laneA (per seed; mean) | laneA_2nd - laneA (per seed; mean) | laneA_3rd - laneA (per seed; mean) | laneA_pen.5 - laneA (per seed; mean) | laneA_pen1 - laneA (per seed; mean) | laneA_mnlclone - laneA (per seed; mean) |
|---|---|---|---|---|---|---|---|---|
| h2_clones | 0.34 | +0.003 +0.019 +0.019; +0.014 PASS | +0.008 +0.017 +0.016; +0.014 PASS | +0.003 +0.012 +0.007; +0.007 PASS | +0.004 -0.002 +0.008; +0.003 | -0.016 -0.012 -0.016; -0.015 | -0.010 -0.007 -0.010; -0.009 | +0.003 +0.012 +0.007; +0.007 PASS |
| h2_twin | 1.00 | +0.046 +0.061 +0.061; +0.056 PASS | +0.050 +0.058 +0.056; +0.055 PASS | +0.093 +0.095 +0.094; +0.094 PASS | +0.092 +0.078 +0.090; +0.086 PASS | +0.011 +0.005 +0.003; +0.006 PASS | +0.026 +0.025 +0.024; +0.025 PASS | +0.093 +0.095 +0.094; +0.094 PASS |
| h2_mix | 0.29 | +0.003 +0.008 +0.011; +0.007 PASS | +0.007 +0.007 +0.010; +0.008 PASS | +0.009 +0.002 +0.002; +0.004 | +0.007 -0.004 +0.005; +0.003 | -0.009 -0.014 -0.014; -0.012 | -0.005 -0.010 -0.008; -0.008 | +0.009 +0.002 +0.002; +0.004 |
| h2_v3 | 0.36 | +0.004 +0.022 +0.014; +0.013 PASS | +0.011 +0.020 +0.011; +0.014 PASS | +0.005 +0.010 +0.002; +0.006 PASS | +0.006 +0.003 +0.007; +0.005 PASS | -0.012 -0.005 -0.014; -0.011 | -0.008 -0.001 -0.011; -0.007 | +0.005 +0.010 +0.002; +0.006 PASS |

PASS = pre-registered clone rule: positive on every seed and mean >= 2 SE (SE over seeds).

Collision rate of each policy (share of our offers that some rival also offered), mean over rounds:

| world | baseline | greedy | compete.5 | compete1 | compete_mnl | learner | laneA | laneA_mask | laneA_2nd | laneA_3rd | laneA_pen.5 | laneA_pen1 | laneA_mnlclone | recentfirst.05 | recentfirst.2 | recentfirst.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.72 | 0.02 | 0.01 | 0.01 | 0.01 | 0.04 | 0.04 | 0.04 | 0.03 | 0.03 | 0.01 | 0.00 | 0.03 | 0.07 | 0.16 | 0.31 |
| beta_lo | 0.72 | 0.02 | 0.01 | 0.01 | 0.01 | 0.04 | 0.04 | 0.04 | 0.03 | 0.03 | 0.01 | 0.00 | 0.03 | 0.07 | 0.16 | 0.31 |
| beta_hi | 0.72 | 0.02 | 0.01 | 0.01 | 0.01 | 0.04 | 0.04 | 0.04 | 0.03 | 0.03 | 0.01 | 0.00 | 0.03 | 0.07 | 0.16 | 0.31 |
| gamma_lo | 0.72 | 0.02 | 0.01 | 0.01 | 0.01 | 0.04 | 0.04 | 0.04 | 0.03 | 0.03 | 0.01 | 0.00 | 0.03 | 0.07 | 0.16 | 0.31 |
| gamma_hi | 0.72 | 0.02 | 0.01 | 0.01 | 0.01 | 0.04 | 0.04 | 0.04 | 0.03 | 0.03 | 0.01 | 0.00 | 0.03 | 0.07 | 0.16 | 0.31 |
| c0_lo | 0.72 | 0.02 | 0.01 | 0.01 | 0.01 | 0.04 | 0.04 | 0.04 | 0.03 | 0.03 | 0.01 | 0.00 | 0.03 | 0.07 | 0.16 | 0.31 |
| c0_hi | 0.72 | 0.02 | 0.01 | 0.01 | 0.01 | 0.04 | 0.04 | 0.04 | 0.03 | 0.03 | 0.01 | 0.00 | 0.03 | 0.07 | 0.16 | 0.31 |
| popbias | 0.72 | 0.02 | 0.01 | 0.01 | 0.01 | 0.04 | 0.04 | 0.04 | 0.03 | 0.03 | 0.01 | 0.00 | 0.03 | 0.07 | 0.16 | 0.31 |
| novelty | 0.72 | 0.02 | 0.01 | 0.01 | 0.01 | 0.04 | 0.04 | 0.04 | 0.03 | 0.03 | 0.01 | 0.00 | 0.03 | 0.07 | 0.16 | 0.31 |
| hist_short | 0.72 | 0.02 | 0.01 | 0.01 | 0.01 | 0.04 | 0.04 | 0.04 | 0.03 | 0.03 | 0.01 | 0.00 | 0.03 | 0.07 | 0.16 | 0.31 |
| hist_long | 0.72 | 0.02 | 0.01 | 0.01 | 0.01 | 0.04 | 0.04 | 0.04 | 0.03 | 0.03 | 0.01 | 0.00 | 0.03 | 0.07 | 0.16 | 0.31 |
| cold20 | 0.72 | 0.02 | 0.01 | 0.01 | 0.01 | 0.04 | 0.04 | 0.04 | 0.03 | 0.03 | 0.01 | 0.00 | 0.03 | 0.07 | 0.16 | 0.31 |
| cold50 | 0.72 | 0.02 | 0.01 | 0.01 | 0.01 | 0.04 | 0.04 | 0.04 | 0.03 | 0.03 | 0.01 | 0.00 | 0.03 | 0.07 | 0.16 | 0.31 |
| h3_bots | 0.11 | 0.99 | 0.94 | 0.91 | 0.96 | 0.01 | 0.02 | 0.02 | 0.02 | 0.02 | 0.01 | 0.00 | 0.02 | 0.02 | 0.05 | 0.08 |
| h2_clones | 0.31 | 0.02 | 0.02 | 0.02 | 0.02 | 0.28 | 0.34 | 0.29 | 0.22 | 0.18 | 0.27 | 0.23 | 0.22 | 0.38 | 0.47 | 0.37 |
| h2_twin | 0.08 | 0.02 | 0.02 | 0.02 | 0.02 | 0.64 | 1.00 | 0.67 | 0.14 | 0.09 | 0.75 | 0.63 | 0.14 | 0.95 | 0.73 | 0.38 |
| h2_mix | 0.73 | 0.01 | 0.01 | 0.01 | 0.01 | 0.23 | 0.29 | 0.24 | 0.16 | 0.12 | 0.24 | 0.20 | 0.16 | 0.31 | 0.34 | 0.35 |
| release_all | 0.72 | 0.02 | 0.01 | 0.01 | 0.01 | 0.04 | 0.04 | 0.04 | 0.03 | 0.03 | 0.01 | 0.00 | 0.03 | 0.07 | 0.16 | 0.31 |
| v3_typed | 0.72 | 0.02 | 0.01 | 0.01 | 0.01 | 0.04 | 0.04 | 0.04 | 0.03 | 0.03 | 0.01 | 0.00 | 0.03 | 0.06 | 0.16 | 0.31 |
| v3_full | 0.73 | 0.02 | 0.01 | 0.01 | 0.01 | 0.04 | 0.04 | 0.03 | 0.04 | 0.04 | 0.01 | 0.00 | 0.04 | 0.07 | 0.18 | 0.32 |
| h2_v3 | 0.35 | 0.02 | 0.02 | 0.02 | 0.02 | 0.29 | 0.36 | 0.30 | 0.23 | 0.20 | 0.29 | 0.24 | 0.23 | 0.42 | 0.53 | 0.43 |
| kuai_weak | 0.72 | 0.02 | 0.01 | 0.01 | 0.01 | 0.04 | 0.04 | 0.04 | 0.03 | 0.03 | 0.01 | 0.00 | 0.03 | 0.07 | 0.16 | 0.31 |
| kuai_repeat | 0.72 | 0.02 | 0.01 | 0.01 | 0.01 | 0.04 | 0.04 | 0.04 | 0.03 | 0.03 | 0.01 | 0.00 | 0.03 | 0.07 | 0.16 | 0.31 |

## Best policy per world (input for the switch rules)

- base: recentfirst.5 0.276, baseline 0.274, recentfirst.2 0.225; chosen default baseline 0.274
- beta_lo: recentfirst.5 0.276, baseline 0.274, recentfirst.2 0.225; chosen default baseline 0.274
- beta_hi: recentfirst.5 0.276, baseline 0.274, recentfirst.2 0.225; chosen default baseline 0.274
- gamma_lo: recentfirst.5 0.276, baseline 0.274, recentfirst.2 0.225; chosen default baseline 0.274
- gamma_hi: recentfirst.5 0.276, baseline 0.274, recentfirst.2 0.225; chosen default baseline 0.274
- c0_lo: recentfirst.5 0.276, baseline 0.274, recentfirst.2 0.225; chosen default baseline 0.274
- c0_hi: recentfirst.5 0.276, baseline 0.274, recentfirst.2 0.225; chosen default baseline 0.274
- popbias: recentfirst.5 0.276, baseline 0.274, recentfirst.2 0.225; chosen default baseline 0.274
- novelty: recentfirst.5 0.267, baseline 0.249, recentfirst.2 0.231; chosen default baseline 0.249
- hist_short: recentfirst.5 0.276, baseline 0.274, recentfirst.2 0.225; chosen default baseline 0.274
- hist_long: recentfirst.5 0.276, baseline 0.274, recentfirst.2 0.225; chosen default baseline 0.274
- cold20: recentfirst.5 0.276, baseline 0.274, recentfirst.2 0.225; chosen default baseline 0.274
- cold50: recentfirst.5 0.276, baseline 0.274, recentfirst.2 0.225; chosen default baseline 0.274
- h3_bots: baseline 0.403, recentfirst.5 0.374, recentfirst.2 0.301; chosen default baseline 0.403
- h2_clones: baseline 0.470, recentfirst.5 0.436, recentfirst.2 0.345; chosen default baseline 0.470
- h2_twin: baseline 0.547, recentfirst.5 0.524, recentfirst.2 0.415; chosen default baseline 0.547
- h2_mix: recentfirst.5 0.300, baseline 0.296, recentfirst.2 0.235; chosen default baseline 0.296
- release_all: recentfirst.5 0.276, baseline 0.274, recentfirst.2 0.225; chosen default baseline 0.274
- v3_typed: recentfirst.5 0.277, baseline 0.275, recentfirst.2 0.225; chosen default baseline 0.275
- v3_full: recentfirst.5 0.272, baseline 0.260, recentfirst.2 0.231; chosen default baseline 0.260
- h2_v3: baseline 0.438, recentfirst.5 0.412, recentfirst.2 0.333; chosen default baseline 0.438
- kuai_weak: recentfirst.5 0.276, baseline 0.274, recentfirst.2 0.225; chosen default baseline 0.274
- kuai_repeat: recentfirst.5 0.276, baseline 0.274, recentfirst.2 0.225; chosen default baseline 0.274
