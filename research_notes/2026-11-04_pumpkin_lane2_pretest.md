# Lane-2 pre-test (Pumpkin, 4 Nov 2026 17:50 UTC): "taste regression from first clicks" (fMF / Golbandi / Vartak)

**Verdict: DEAD.** No map learned on warm users from the first k clicked item vectors to the user's FUTURE click mean beats the
plain posterior direction (sum of the first-k vectors). The fitted linear map is a scalar multiple of the identity
(off-diagonal/diagonal 0.01–0.03); the fMF-leaf analogue (kNN-50 over warm users) and a GBDT are WORSE. Consistent with kill check 1
(users isotropic on S^7): by symmetry E[u | first clicks] ∝ Σ v_click, so there is no population structure to learn.
The exposure-group variant (target = future click share over K20 groups) was not run; with isotropic users it can only pay
through sampler structure (R65: user exposure group predicts taste weakly, z ≈ 3.5) and is not worth a box.

Setup (`research_notes/pumpkin/kc2_lane2_pretest.py`, release data + `sphfit_c1737936000_k24_r172.npy`, 12 s): warm users with
≥ k+3 clicks in the train log, chronological; features = first k clicked unit vectors; target = mean unit vector of ALL later
clicks; 50/50 user split; metric = held-out cosine to the future mean.

| k | users | plain first-k direction | ridge 8×8k map | kNN-50 leaf | GBDT (8 regressions) | random |
|---|---|---|---|---|---|---|
| 1 | 32,715 | **0.368 ± 0.002** | 0.368 | 0.339 | 0.364 | 0.002 |
| 2 | 28,049 | **0.462 ± 0.002** | 0.461 | 0.438 | 0.455 | −0.005 |
| 3 | 24,129 | **0.520 ± 0.002** | 0.519 | 0.499 | 0.510 | −0.004 |

By-product (useful calibration for the cold cohort): the direction learning curve is cos 0.37 / 0.46 / 0.52 after 1 / 2 / 3 clicks
(clicks only, no skips) — a 1-click user's direction carries ~70 % of a 3-click user's alignment with their future clicks.
