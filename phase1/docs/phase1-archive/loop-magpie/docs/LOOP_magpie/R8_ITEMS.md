# R8 ITEM SIDE (magpie, 3 Nov ~08:45 UTC)

Harness: R6's held-out 11-way NLL (47,376 first events days 4-6, users = form (a) mean direction), `tools/loop/mg_r8_eval.py`;
item builds `tools/loop/mg_r8_items.py` (all from data < C4). Reported vs production sphfit K24, with production-like item
terms included ([a+c]: evidence sharpness a + b log1p(n_i) + item intercept; baseline NLL 1.72898, within 0.79507).

| arm | best setting | dNLL [a+c] (SE) | within AUC(f) |
|---|---|---|---|
| (1) vMF posterior-mean items: unit(k0 V0 + sum clicker u - a sum skipper u) | k0 5, a 0 | -0.00376 (0.0004) | 0.79604 |
|  - k0 0.5 / 1 / 2 / 20 / 80 | | -0.0031 / -0.0034 / -0.0036 / -0.0028 / -0.0013 | |
|  - skipper term a 0.05 / 0.15 (k0 20) | | -0.0029 / -0.0026 (skips add nothing) | |
| reference: J46 avg(sphfit, sALS) vectors | | -0.00443 (0.0004) | 0.79731 |
| (1) on top of the J46 vectors, k0 5 | | -0.00532 = **-0.0009 over J46** | 0.79670 |
| (2) EM refit (users re-centred, 2 rounds, anchor lam 1 / 10) | | +0.0053 / +0.0041 | 0.7931 / 0.7937 |
| (4) (2) + free per-item sharpness s_i (ridge 1) | | +0.0098 / +0.0086 (s_i sd 0.14) | |
| (5) 16-D FT items, learned rank-8 projection (bilinear) | | +0.0736 | 0.7729 |
|  - plain 16-D FT, mean direction | | +0.0416 | 0.7799 |
| (3) transductive (test slates / histories) | not run | eval h_ts has 0 clicks after the train max e_ts (0 / 708,389), so the test histories add no taste evidence; test-slate co-exposure of OTHER users breaks the team's leak rule (impressions before the row's cutoff + own slate only) | |

Reading: the only item-side gain is denoising by a second view: clicker centroids (1) or signed ALS (J46). Both give about
-0.004 NLL here and are the same axis. J46/J47 showed that axis is absorbed by combo10 (+0.00000 over combo10; H8's
avg-vector score columns -0.00004 over combo9). (1) adds only -0.0009 on top of J46, under the -0.003 bar. Free
refits (EM, per-item sharpness) overfit at ~15 clicks/item, as the Oct MCEM did. Higher dimension loses. Nothing goes
to box1: (1) vs sphfit clears -0.003, but its only real-data route (vector swap / score columns) has been tested
twice and absorbed.
