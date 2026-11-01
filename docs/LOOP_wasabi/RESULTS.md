# loop-wasabi results

Banners at the top (board scores, `CANDIDATE CSV`, `CANDIDATE BOMB`), then one section per tested item, newest last:
item id, script, standalone AUC, held-out delta vs the r6_rg pool (folds), verdict.

> **Setup (1 Nov 23:25):** data converted (54,456 users / 50,000 items). The pool gate reproduces Adarsh's r6_rg
> full-val **0.81747**, and `submission_r6_rg.csv` passes the format check. The RAM gate self-test passed.
> Reference: best single family about 0.8131 on VAL_DAY=4; r6_rg pool 0.81747; board 0.830878.

## W1 (Q35 gate, steps 1–2), 2 Nov 00:20, gate executor: exposure-aware sphere fit on real data at C4. DEAD

Scripts (repo root): `wasabi_w1_prep.py` (runs `diag/r7_prep.py` with WORLD=real → `data/r7_real/`),
`wasabi_w1_fit.py` (r7_fit `SphFit` in the `r7_real_ref.py` frame; ARM × HALF), `wasabi_w1_report.py` (split-half and
bootstrap). Driver `logs_wasabi/driverB1.sh`; logs `logs_wasabi/w1_*.log`. All < 1.3 GB peak, about 4 min per fit.

- **Arms.** All start from ft warm 0.5 projected to the 8-sphere, seed 0.
  - `base`: the production sphere fit.
  - `expo_fix`: + a·lpi_u(g) + b·e_u·(f_i − m_g) in every candidate utility, (a, b) frozen at (0.63, 1.78).
  - `expo_learn`: the same term with (a, b) learned (= r7_lab2 `ARM=expo_est`). It lands at (0.79, 1.61).
  - `expo_ev`: the per-event Q32 variant. e^(h) and π^(h) are recency-weighted (h = 10 slates) over the user's earlier
    pre-C4 slates plus the event's own slate. (a, b) frozen. Warm pseudo-slates keep the static columns.
  - `expo_ev_learn`: the per-event variant with (a, b) learned. It lands at (0.74, 1.38).
- **Exposure coordinates.** The r5b_expo definition, from label-free pre-C4 slates plus each val user's own first val
  slate. Labels are pre-C4 only.
- **Split-half c_AB.** Users are split by rng(0) as in `splithalf.py`. Each half gets its own SVD and ft start, so the
  halves share no data. 95% CIs are an item bootstrap, so they leave out user-split variance.

  | min support | items | base | expo_fix Δ | expo_ev Δ |
  |---|---|---|---|---|
  | ≥ 1 | 48,225 | 0.5255 | +0.0003 [+0.0002, +0.0005] | +0.0002 [+0.0000, +0.0004] |
  | ≥ 5 | 25,532 | 0.6491 | +0.0006 [+0.0003, +0.0008] | +0.0004 [+0.0001, +0.0006] |
  | ≥ 10 | 9,696 | 0.7556 | +0.0008 [+0.0005, +0.0010] | +0.0005 [+0.0002, +0.0008] |
  | ≥ 20 | 2,454 | 0.8442 | +0.0007 [+0.0002, +0.0013] | +0.0004 [−0.0000, +0.0008] |

  These are real but tiny: **12× under the +0.01 bar**.
- **Taste-only within**, on the 30,154 VAL_DAY=4 first events with a click. 95% CIs are a paired event bootstrap.

  | query | base | expo_fix | expo_learn | expo_ev | expo_ev_learn |
  |---|---|---|---|---|---|
  | Rocchio | 0.79353 | +0.00031 [−0.00007, +0.00069] | +0.00038 [+0.00001, +0.00073] | +0.00015 [−0.00021, +0.00052] | +0.00029 [−0.00000, +0.00057] |
  | mean-history | 0.79185 | +0.00034 [−0.00001, +0.00074] | +0.00031 [−0.00005, +0.00069] | +0.00017 [−0.00019, +0.00055] | +0.00010 [−0.00019, +0.00039] |

  The best arm reaches about 1/5 of the +0.002 bar.
- **Light estimator** (r7 evaluator, global): base 0.81117; expo arms 0.81128–0.81131 (+0.00011 to +0.00014, no
  SE). The r7_real_ref prod sphfit reference is 0.81173 / taste 0.79375.
- **Reading.** On real data the exposure term moves the item vectors about as much as it did on the twin
  (+0.0005 cos there; +0.0003 to +0.0008 c_AB here). That is far too small for a +0.0001 residual over the bag, where the
  GBDT already holds the exposure columns. The per-event (Q32) offset is no better than the static one; it fits dev worse
  (1.484 vs 1.450).
- **Verdict.** W1 is DEAD. W2 is not started.
