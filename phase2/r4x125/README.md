# Round 4: miss settings x1.25 (Nihal, 15 Nov 15:42 UTC)

This is a config-only change on top of `luka/r3-newmodel` `phase2/r3new/r4fast` / `consg`. The code is unchanged.
It multiplies the four missdecay settings by 1.25: `warm_m 0.125, warm_d 0.125, warm_early_m 0.25, warm_early_d 0.125`
(they were 0.1 / 0.1 / 0.2 / 0.1).

| file | use when shipping |
|---|---|
| `config_consg_x125.json` | **CONSG** (efdf58b9 config + x1.25) |
| `config_mdw5_x125.json` | plain MDW5 + x1.25 |

On the VM, the check_local settings line must show `warm_m 0.125` and `warm_early_m 0.25`.

## Evidence: round 2 (the only round whose input has game history, like round 4)

The comparison is head-to-head against the same config at x1. A row counts only when both picks are in the pooled slate.
SE is clustered by user. "Official" is the disc15 agent-D scorer: mean over ALL rows of p(pick) / sum p over the slate.
With no fitted parameter it reproduces our official scores (r3 52.93 vs 52.96, r2 47.9-48.2 vs 48.53, r1 26.6 vs 27.17).

| base | rows changed (r2) | replay | IPW-official | model-official | halves (IPW-official) |
|---|---|---|---|---|---|
| **CONSG** | 2,161 | +0.54 +- 0.11 | **+0.34 +- 0.09** | +0.23 +- 0.04 | +0.37 / +0.32 |
| MDW5 | 1,966 | +0.35 +- 0.11 | +0.18 +- 0.10 | +0.18 +- 0.05 | +0.19 / +0.17 |

Comparison scales on MDW5 (IPW-official): x1.5 +0.11 +- 0.16 (one half -0.00); x2 -0.06 +- 0.22. The gain peaks near x1.25.

Origin: discovery run 15, agent A. It found the x1.5 lever on replay (+0.53 +- 0.18, z 3.0). Rescoring on the official objective moved the best scale to x1.25.

## Round-4 laptop runs (real round-4 input)

| config | rows valid / unique | changed vs the same config at x1 |
|---|---|---|
| CONSG x1.25 (efdf58b9 solution.py) | 400,000 / 400,000 | 30,445 rows |
| MDW5 x1.25 (r4fast md5 db6dacf8) | 400,000 / 400,000 | 13,464 rows |

## Caveats

- The evidence comes from one round, and MDW5's m/d were probably tuned on round 2.
- On round 3 (logging-only input) the change moves 0 rows.
- The round-3 game slates in the round-4 input are smaller than the round-1 ones were.
- Expected gain is about +0.2-0.3 official points on round 4. That is small, and plain configs are fine if there is no time.
