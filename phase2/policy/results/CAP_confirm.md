# Cap confirm on laneA_mask (PREREG_cap.md, c974ab4; cap_market_check.py --base mask @ cb87610; market-v3 @ 4350eb9c; seeds 4-7; 2000 users, 1000 items, 1000 requests, 4 rounds)

Mean expected share over 4 rounds (seeds pooled); in brackets: distinct items offered per round, share of our offers that collide with a rival.

| world | mask | mask+cap0.002 | mask+cap0.005 |
|---|---|---|---|
| base | 0.3990 (460 items, collide 0.38) | 0.3924 (619 items, collide 0.31) | 0.3995 (484 items, collide 0.35) |
| B_crowd_bots | 0.4521 (476 items, collide 0.10) | 0.4652 (625 items, collide 0.11) | 0.4633 (495 items, collide 0.10) |
| h2_clones | 0.3438 (458 items, collide 0.63) | 0.3552 (620 items, collide 0.46) | 0.3474 (480 items, collide 0.60) |
| B_crowd_clones | 0.3484 (466 items, collide 0.60) | 0.3781 (620 items, collide 0.46) | 0.3587 (484 items, collide 0.58) |
| h2_twin | 0.3444 (456 items, collide 0.75) | 0.3656 (619 items, collide 0.51) | 0.3534 (481 items, collide 0.68) |
| v3_full | 0.3777 (466 items, collide 0.31) | 0.3755 (620 items, collide 0.25) | 0.3809 (489 items, collide 0.28) |

Paired difference vs the base policy (first column):

| world | mask+cap0.002 − mask (per seed) | mask+cap0.005 − mask (per seed) |
|---|---|---|
| base | -0.0066 (+0.002, -0.010, -0.013, -0.005; SE 0.0034) | +0.0005 (+0.003, -0.001, -0.002, +0.001; SE 0.0010) |
| B_crowd_bots | +0.0131 (+0.006, +0.005, +0.026, +0.014; SE 0.0049; pass) | +0.0112 (+0.005, +0.002, +0.025, +0.011; SE 0.0051; pass) |
| h2_clones | +0.0114 (+0.009, +0.004, +0.022, +0.011; SE 0.0038; pass) | +0.0035 (+0.001, +0.001, +0.010, +0.002; SE 0.0023) |
| B_crowd_clones | +0.0296 (+0.019, +0.015, +0.057, +0.028; SE 0.0094; pass) | +0.0103 (+0.003, +0.003, +0.026, +0.009; SE 0.0055) |
| h2_twin | +0.0212 (+0.012, +0.015, +0.040, +0.017; SE 0.0065; pass) | +0.0089 (+0.002, +0.002, +0.026, +0.005; SE 0.0057) |
| v3_full | -0.0022 (+0.008, -0.010, -0.007, +0.001; SE 0.0040) | +0.0032 (+0.005, +0.001, +0.004, +0.003; SE 0.0009; pass) |

Pre-registered verdict (PREREG_cap.md): world pass = d > 0 on >= 3/4 seeds and mean > 2 SE; PASS = pass in >= 3 of B_crowd_bots, h2_clones, B_crowd_clones, h2_twin and mean >= -0.003 in base.

- **mask+cap0.002: FAIL** (clone/crowd worlds passed 4/4, base mean -0.0066, median gain over clone/crowd +0.0171)
- **mask+cap0.005: FAIL** (clone/crowd worlds passed 1/4, base mean +0.0005, median gain over clone/crowd +0.0096)