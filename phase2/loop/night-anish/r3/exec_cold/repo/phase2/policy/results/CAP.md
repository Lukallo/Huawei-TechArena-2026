# Cap market check (cap_market_check.py; market-v3 @ 9889759; seeds 0-3; 2000 users, 1000 items, 1000 requests, 4 rounds). EXPLORATORY: not pre-registered.

Mean expected share over 4 rounds (seeds pooled); in brackets: distinct items offered per round, share of our offers that collide with a rival.

| world | laneA | cap0.002 | cap0.005 | cap0.01 |
|---|---|---|---|---|
| base | 0.4042 (430 items, collide 0.39) | 0.3984 (614 items, collide 0.37) | 0.4060 (460 items, collide 0.39) | 0.4047 (433 items, collide 0.39) |
| B_crowd_bots | 0.4492 (438 items, collide 0.11) | 0.4680 (617 items, collide 0.10) | 0.4598 (465 items, collide 0.10) | 0.4517 (440 items, collide 0.10) |
| h2_clones | 0.3246 (431 items, collide 0.81) | 0.3367 (613 items, collide 0.65) | 0.3281 (459 items, collide 0.79) | 0.3247 (434 items, collide 0.81) |

Paired difference vs uncapped lane A:

| world | cap0.002 − laneA (per seed) | cap0.005 − laneA (per seed) | cap0.01 − laneA (per seed) |
|---|---|---|---|
| base | -0.0058 (-0.012, -0.006, -0.005, -0.001) | +0.0018 (-0.002, +0.000, +0.003, +0.006) | +0.0005 (+0.000, -0.000, +0.002, +0.000) |
| B_crowd_bots | +0.0189 (+0.002, +0.015, +0.027, +0.031) | +0.0107 (+0.004, +0.006, +0.019, +0.013) | +0.0025 (+0.001, +0.001, +0.008, +0.000) |
| h2_clones | +0.0120 (+0.001, +0.008, +0.013, +0.027) | +0.0034 (+0.002, +0.002, +0.005, +0.005) | +0.0001 (-0.000, +0.000, +0.000, +0.000) |

Mean expected share over 4 rounds (seeds pooled); in brackets: distinct items offered per round, share of our offers that collide with a rival.

| world | laneA | cap0.002 | cap0.005 | cap0.01 |
|---|---|---|---|---|
| B_crowd_clones | 0.3217 (434 items, collide 0.80) | 0.3538 (614 items, collide 0.66) | 0.3306 (462 items, collide 0.79) | 0.3227 (437 items, collide 0.81) |
| h2_twin | 0.3057 (433 items, collide 1.00) | 0.3476 (614 items, collide 0.69) | 0.3175 (461 items, collide 0.94) | 0.3068 (435 items, collide 0.99) |

Paired difference vs uncapped lane A:

| world | cap0.002 − laneA (per seed) | cap0.005 − laneA (per seed) | cap0.01 − laneA (per seed) |
|---|---|---|---|
| B_crowd_clones | +0.0321 (+0.019, +0.022, +0.035, +0.052) | +0.0090 (+0.006, +0.005, +0.013, +0.012) | +0.0010 (+0.000, +0.000, +0.003, +0.000) |
| h2_twin | +0.0419 (+0.026, +0.036, +0.044, +0.061) | +0.0118 (+0.007, +0.008, +0.016, +0.017) | +0.0011 (+0.001, +0.000, +0.004, -0.000) |
