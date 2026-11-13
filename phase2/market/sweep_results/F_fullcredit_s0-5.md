# Grid F: full credit to duplicates, conditional on a click (SWEEP_PREREG.md part 5)

Grid: 1500 users, 600 items, 600 requests/round, 4 rounds.
Cell = cond_share: mean over rows of P(our item chosen | a click on the pooled slate), expected values, mean over the 4 rounds and the half's seeds. Exploratory (not eligible): laneA_mnlfull, laneA_maskx.


## select (seeds [0, 1, 2])

| world | baseline | greedy | compete.5 | compete1 | compete_mnl | laneA | laneA_mask | laneA_2nd | laneA_mnlclone | recentfirst.05 | recentfirst.2 | recentfirst.5 | laneA_mnlfull | laneA_maskx |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F_U1_bots | 0.396 | **0.604** | 0.534 | 0.467 | 0.590 | 0.468 | 0.469 | 0.446 | 0.447 | 0.459 | 0.450 | 0.441 | 0.451 | 0.476 |
| F_U1_clones | 0.518 | 0.411 | 0.401 | 0.394 | 0.410 | 0.684 | 0.636 | 0.482 | 0.484 | 0.663 | 0.626 | 0.599 | 0.605 | **0.696** |
| F_U2_bots | 0.426 | 0.341 | 0.312 | 0.281 | 0.334 | 0.402 | **0.480** | 0.363 | 0.363 | 0.415 | 0.436 | 0.429 | 0.471 | 0.465 |
| F_U2_clones | 0.467 | 0.223 | 0.214 | 0.206 | 0.224 | 0.436 | **0.533** | 0.317 | 0.318 | 0.461 | 0.486 | 0.483 | 0.513 | 0.454 |
| F_U3_bots | 0.362 | 0.330 | 0.304 | 0.276 | 0.326 | 0.359 | **0.423** | 0.332 | 0.333 | 0.366 | 0.384 | 0.380 | 0.399 | 0.412 |
| F_U3_clones | 0.415 | 0.249 | 0.241 | 0.233 | 0.247 | 0.429 | **0.503** | 0.321 | 0.322 | 0.441 | 0.450 | 0.446 | 0.456 | 0.440 |
| F_U4_bots | 0.396 | **0.620** | 0.544 | 0.472 | 0.606 | 0.468 | 0.470 | 0.448 | 0.448 | 0.459 | 0.448 | 0.441 | 0.451 | 0.475 |
| F_U4_clones | 0.520 | 0.402 | 0.393 | 0.386 | 0.400 | 0.689 | 0.652 | 0.480 | 0.483 | 0.670 | 0.629 | 0.603 | 0.610 | **0.701** |
| F_U1_twin | 0.557 | 0.429 | 0.420 | 0.414 | 0.428 | **0.830** | 0.737 | 0.443 | 0.446 | 0.776 | 0.707 | 0.670 | 0.667 | **0.830** |
| F_U1_crowd | 0.367 | 0.272 | 0.261 | 0.252 | 0.269 | 0.406 | 0.393 | 0.319 | 0.321 | 0.405 | 0.401 | 0.390 | 0.409 | **0.411** |
| F_U1_bots_dyn | 0.394 | **0.594** | 0.525 | 0.461 | 0.580 | 0.458 | 0.463 | 0.441 | 0.442 | 0.450 | 0.442 | 0.435 | 0.445 | 0.469 |
| F_U1_clones_dyn | 0.510 | 0.410 | 0.401 | 0.395 | 0.407 | 0.655 | 0.615 | 0.478 | 0.480 | 0.641 | 0.606 | 0.582 | 0.589 | **0.658** |

| policy | median | worst (world) | worst paired diff vs laneA, in SE (world) | eligible | median exp_share (old metric) | median collision |
|---|---|---|---|---|---|---|
| baseline | 0.4205 | 0.362 (F_U3_bots) | -88.7 (-0.0389, F_U1_crowd) | NO | 0.5065 | 0.35 |
| greedy | 0.4057 | 0.223 (F_U2_clones) | -32.4 (-0.4009, F_U1_twin) | NO | 0.4057 | 0.21 |
| compete.5 | 0.3971 | 0.214 (F_U2_clones) | -33.0 (-0.4093, F_U1_twin) | NO | 0.3968 | 0.17 |
| compete1 | 0.3899 | 0.206 (F_U2_clones) | -31.4 (-0.4154, F_U1_twin) | NO | 0.3909 | 0.15 |
| compete_mnl | 0.4037 | 0.224 (F_U2_clones) | -35.1 (-0.4018, F_U1_twin) | NO | 0.4047 | 0.20 |
| laneA | 0.4629 | 0.359 (F_U3_bots) | +0.0 (+0.0000, F_U1_bots) | yes | 0.6054 | 0.74 |
| laneA_mask | 0.4917 | 0.393 (F_U1_crowd) | -30.4 (-0.0927, F_U1_twin) | NO | 0.6046 | 0.62 |
| laneA_2nd | 0.4423 | 0.317 (F_U2_clones) | -51.2 (-0.3866, F_U1_twin) | NO | 0.4620 | 0.28 |
| laneA_mnlclone | 0.4440 | 0.318 (F_U2_clones) | -50.5 (-0.3841, F_U1_twin) | NO | 0.4637 | 0.29 |
| recentfirst.05 | 0.4590 | 0.366 (F_U3_bots) | -1.6 (-0.0083, F_U1_bots_dyn) | yes | 0.6046 | 0.69 |
| recentfirst.2 | 0.4498 | 0.384 (F_U3_bots) | -4.2 (-0.1231, F_U1_twin) | NO | 0.5904 | 0.57 |
| recentfirst.5 | 0.4438 | 0.380 (F_U3_bots) | -4.3 (-0.1602, F_U1_twin) | NO | 0.5678 | 0.51 |
| laneA_mnlfull | 0.4636 | 0.399 (F_U3_bots) | -3.6 (-0.1625, F_U1_twin) | exploratory | 0.5782 | 0.52 |
| laneA_maskx | 0.4722 | 0.411 (F_U1_crowd) | +0.0 (+0.0000, F_U1_twin) | exploratory | 0.6316 | 0.75 |

- **Pick (select): `laneA`** (eligible: laneA, recentfirst.05)
- laneA_mask - laneA per world (per seed; mean): F_U1_bots +0.0020 -0.0046 +0.0080 (+0.0018); F_U1_clones -0.0545 -0.0492 -0.0393 (-0.0477); F_U2_bots +0.0738 +0.0733 +0.0875 (+0.0782); F_U2_clones +0.0908 +0.0925 +0.1063 (+0.0965); F_U3_bots +0.0582 +0.0600 +0.0747 (+0.0643); F_U3_clones +0.0795 +0.0644 +0.0803 (+0.0747); F_U4_bots +0.0036 -0.0069 +0.0099 (+0.0022); F_U4_clones -0.0447 -0.0361 -0.0322 (-0.0377); F_U1_twin -0.0979 -0.0928 -0.0874 (-0.0927); F_U1_crowd -0.0147 -0.0175 -0.0082 (-0.0135); F_U1_bots_dyn +0.0102 -0.0034 +0.0078 (+0.0049); F_U1_clones_dyn -0.0383 -0.0436 -0.0381 (-0.0400)
- D = median over worlds of mean(laneA_mask - laneA) = +0.0020

## confirm (seeds [3, 4, 5])

| world | baseline | greedy | compete.5 | compete1 | compete_mnl | laneA | laneA_mask | laneA_2nd | laneA_mnlclone | recentfirst.05 | recentfirst.2 | recentfirst.5 | laneA_mnlfull | laneA_maskx |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F_U1_bots | 0.395 | **0.591** | 0.530 | 0.470 | 0.576 | 0.480 | 0.475 | 0.440 | 0.441 | 0.471 | 0.450 | 0.438 | 0.450 | 0.483 |
| F_U1_clones | 0.617 | 0.395 | 0.383 | 0.378 | 0.389 | 0.707 | 0.666 | 0.489 | 0.494 | **0.735** | 0.711 | 0.690 | 0.708 | 0.727 |
| F_U2_bots | 0.426 | 0.343 | 0.311 | 0.288 | 0.332 | 0.443 | **0.511** | 0.343 | 0.345 | 0.450 | 0.438 | 0.431 | 0.470 | 0.498 |
| F_U2_clones | 0.484 | 0.193 | 0.191 | 0.189 | 0.191 | 0.483 | **0.574** | 0.272 | 0.275 | 0.512 | 0.504 | 0.496 | 0.528 | 0.513 |
| F_U3_bots | 0.364 | 0.330 | 0.310 | 0.289 | 0.323 | 0.395 | **0.444** | 0.320 | 0.322 | 0.397 | 0.383 | 0.379 | 0.404 | 0.438 |
| F_U3_clones | 0.464 | 0.240 | 0.233 | 0.235 | 0.237 | 0.485 | **0.556** | 0.313 | 0.315 | 0.506 | 0.498 | 0.490 | 0.513 | 0.507 |
| F_U4_bots | 0.394 | **0.607** | 0.539 | 0.472 | 0.593 | 0.478 | 0.473 | 0.439 | 0.440 | 0.468 | 0.447 | 0.437 | 0.449 | 0.481 |
| F_U4_clones | 0.626 | 0.381 | 0.370 | 0.364 | 0.375 | 0.712 | 0.683 | 0.483 | 0.488 | **0.743** | 0.719 | 0.699 | 0.719 | 0.733 |
| F_U1_twin | 0.598 | 0.400 | 0.389 | 0.384 | 0.395 | **0.814** | 0.720 | 0.422 | 0.427 | 0.787 | 0.735 | 0.707 | 0.707 | **0.814** |
| F_U1_crowd | 0.406 | 0.278 | 0.268 | 0.259 | 0.272 | 0.446 | 0.426 | 0.333 | 0.336 | **0.456** | 0.442 | 0.433 | 0.452 | 0.452 |
| F_U1_bots_dyn | 0.391 | **0.581** | 0.522 | 0.463 | 0.568 | 0.469 | 0.466 | 0.433 | 0.434 | 0.460 | 0.440 | 0.428 | 0.444 | 0.474 |
| F_U1_clones_dyn | 0.589 | 0.391 | 0.381 | 0.374 | 0.386 | 0.711 | 0.666 | 0.473 | 0.478 | **0.725** | 0.699 | 0.677 | 0.682 | 0.724 |

| policy | median | worst (world) | worst paired diff vs laneA, in SE (world) | eligible | median exp_share (old metric) | median collision |
|---|---|---|---|---|---|---|
| baseline | 0.4453 | 0.364 (F_U3_bots) | -7.6 (-0.0843, F_U1_bots) | NO | 0.5701 | 0.56 |
| greedy | 0.3860 | 0.193 (F_U2_clones) | -17.6 (-0.4135, F_U1_twin) | NO | 0.3876 | 0.18 |
| compete.5 | 0.3751 | 0.191 (F_U2_clones) | -18.1 (-0.4252, F_U1_twin) | NO | 0.3773 | 0.13 |
| compete1 | 0.3691 | 0.189 (F_U2_clones) | -18.3 (-0.4304, F_U1_twin) | NO | 0.3738 | 0.10 |
| compete_mnl | 0.3807 | 0.191 (F_U2_clones) | -19.6 (-0.4194, F_U1_twin) | NO | 0.3822 | 0.16 |
| laneA | 0.4815 | 0.395 (F_U3_bots) | +0.0 (+0.0000, F_U1_bots) | yes | 0.6507 | 0.72 |
| laneA_mask | 0.5334 | 0.426 (F_U1_crowd) | -10.5 (-0.0936, F_U1_twin) | NO | 0.6449 | 0.64 |
| laneA_2nd | 0.4274 | 0.272 (F_U2_clones) | -14.3 (-0.3921, F_U1_twin) | NO | 0.4378 | 0.29 |
| laneA_mnlclone | 0.4306 | 0.275 (F_U2_clones) | -13.2 (-0.3871, F_U1_twin) | NO | 0.4392 | 0.30 |
| recentfirst.05 | 0.4885 | 0.397 (F_U3_bots) | -3.1 (-0.0089, F_U1_bots) | NO | 0.6605 | 0.80 |
| recentfirst.2 | 0.4737 | 0.383 (F_U3_bots) | -6.2 (-0.0301, F_U1_bots) | NO | 0.6393 | 0.77 |
| recentfirst.5 | 0.4641 | 0.379 (F_U3_bots) | -4.3 (-0.0412, F_U1_bots_dyn) | NO | 0.6227 | 0.73 |
| laneA_mnlfull | 0.4914 | 0.404 (F_U3_bots) | -6.9 (-0.0259, F_U1_bots_dyn) | exploratory | 0.6496 | 0.74 |
| laneA_maskx | 0.5024 | 0.438 (F_U3_bots) | +0.0 (+0.0000, F_U1_twin) | exploratory | 0.6775 | 0.77 |

- **Pick (confirm): `laneA`** (eligible: laneA)
- laneA_mask - laneA per world (per seed; mean): F_U1_bots -0.0026 -0.0119 -0.0004 (-0.0050); F_U1_clones -0.0154 -0.0627 -0.0454 (-0.0412); F_U2_bots +0.0792 +0.0608 +0.0633 (+0.0678); F_U2_clones +0.0942 +0.0804 +0.0967 (+0.0904); F_U3_bots +0.0608 +0.0388 +0.0483 (+0.0493); F_U3_clones +0.0751 +0.0580 +0.0796 (+0.0709); F_U4_bots -0.0003 -0.0123 -0.0028 (-0.0052); F_U4_clones -0.0080 -0.0500 -0.0314 (-0.0298); F_U1_twin -0.0779 -0.1087 -0.0942 (-0.0936); F_U1_crowd -0.0059 -0.0333 -0.0198 (-0.0197); F_U1_bots_dyn +0.0004 -0.0111 +0.0003 (-0.0035); F_U1_clones_dyn -0.0179 -0.0622 -0.0542 (-0.0448)
- D = median over worlds of mean(laneA_mask - laneA) = -0.0051

## Decision (pre-registered, SWEEP_PREREG.md part 5)

- R1 general pick: select `laneA`, confirm `laneA` -> **adopt `laneA`**
- R2 mask vs plain laneA: D select +0.0020, confirm -0.0051; mask eligible False/False -> **no confirmed difference: keep laneA_mask (status quo, pre-registered tie rule)**
