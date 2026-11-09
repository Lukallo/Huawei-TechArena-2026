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

## W6 (fresh-eyes rider), 2 Nov 00:31, gate executor: duplicate-click weighting k^p in the user context. DEAD

Scripts (repo root): `wasabi_w6_ctx.py` (level a: context reweighting only, item vectors fixed), `wasabi_w6_sphfit.py`
(copy of `sphere_fit.py` with `DUP_P`: each (u, i) pair clicked k times gets total weight k^p in q_e, in the
leave-one-out and in the val scorer; skips unchanged), `wasabi_w6_report.py` (paired arms). Driver
`logs_wasabi/driverB2.sh`; logs `logs_wasabi/w6_*.log`. Peaks ≤ 1.6 GB, about 105 s per fit. VAL_DAY=4, K_SVD=24, warm
ft `data/ft_c1737676800_k24_r0.4_c0.35_e8_w0.5s1t0.npz` (driver1), prod fit `data/sphfit_c1737676800_k24_prod.npy`.
Eval: the 30,154 VAL_DAY=4 first events with a click; within over all 10 candidates (and over non-repeat candidates on
the 26,585 events whose click is non-repeat, same sign and size); 95% CI = paired event bootstrap, B=1000. Queries:
Rocchio = sphere_fit's scorer (k-weighted click mean − 0.8·ns/(ns+50)·skip mean), Rocchio0 = without skips,
mean-history = the event's visible last-20 (multiplicity in the window). 19.4% of pre-C4 clicks sit in k>1 pairs.

- **Level (a), item vectors fixed.** Δ vs production k weighting, all candidates:

  | vectors | query | prod (k) | k^0.5 | k^0 |
  |---|---|---|---|---|
  | ft warm → 8-sphere | Rocchio | 0.79174 | +0.00042 [−0.00002, +0.00087] | +0.00015 [−0.00044, +0.00078] |
  | | Rocchio0 | 0.79182 | +0.00057 [+0.00015, +0.00102] | +0.00011 [−0.00050, +0.00073] |
  | | mean-history | 0.79058 | +0.00028 [−0.00017, +0.00071] | −0.00021 [−0.00083, +0.00038] |
  | prod sphere fit | Rocchio | 0.79328 | +0.00022 [−0.00017, +0.00061] | −0.00019 [−0.00078, +0.00039] |
  | | Rocchio0 | 0.79319 | +0.00060 [+0.00015, +0.00101] | +0.00011 [−0.00049, +0.00074] |
  | | mean-history | 0.79161 | +0.00071 [+0.00028, +0.00114] | +0.00024 [−0.00033, +0.00083] |

  Some queries cleared +0.0005, so level (b) ran.
- **Level (b), sphere refit with the k^p q_e** (driver1's prod flags: lr 0.001, dev random, patience 3). The p=1 copy
  reproduces prod exactly (dev 1.47515, Δ 0.00000), so the arms are paired with no fit noise. Dev loss: p=1 1.47515,
  p=0.5 1.48060, p=0 1.48750 (the down-weighted context explains the logged choices worse). Δ vs prod (k-scored):

  | arm (vectors, scorer p) | Rocchio | Rocchio0 | mean-history |
  |---|---|---|---|
  | refit p=0.5, scored p=0.5 | +0.00026 [−0.00016, +0.00070] | +0.00059 [+0.00014, +0.00104] | +0.00077 [+0.00032, +0.00120] |
  | refit p=0.5, scored p=1 | −0.00003 [−0.00022, +0.00015] | +0.00016 [−0.00003, +0.00035] | +0.00020 [+0.00000, +0.00037] |
  | prod vectors, scored p=0.5 | +0.00022 [−0.00017, +0.00061] | +0.00060 [+0.00015, +0.00101] | +0.00071 [+0.00028, +0.00114] |
  | refit p=0, scored p=0 | −0.00027 [−0.00091, +0.00034] | +0.00015 [−0.00049, +0.00083] | +0.00032 [−0.00030, +0.00098] |

- **Reading.** Almost all of the gain sits in the scoring-time context. Refitting the items adds ≤ +0.0001 over just
  rescoring the prod vectors at k^0.5. On the production Rocchio scorer, the one that has the skip term, the gain is
  +0.0002 to +0.0003 and its CI covers 0. The skip term evidently soaks up part of what down-weighting fixes. The best
  number is +0.00077 (mean-history, CI > 0), under the +0.001 bar. k^0 is worse than k^0.5 everywhere: repeat clicks
  carry some taste signal. These are taste-only within numbers. Global AUC through the GBDT, which already has
  repeat/count columns, would be smaller still (fe_7: global ≈ 0.6× within).
- **Verdict.** W6 is DEAD (bar +0.001 within with CI > 0, missed). There is no A2 spec. If a family rebuild happens
  anyway, the k^0.5 mean-history context is a free, untested +0.0007 within. It is not worth a rebuild on its own.

## W5 (Q30, TARGET_END=split), 2 Nov 08:15, box JOB-wasabi-1. DEAD

Box run (3 h, 8 cores; peak 13.0 GB for the arm cache): tsn24 VAL_DAY=4 cache and q28 g-arm bag, control vs
TARGET_END=split (train rows ×1.861, rounds ×1.364).
- **Arm vs control, full val:** 0.81472 vs 0.81497 = **−0.00025 [−0.00040, −0.00010]**; held-out, fixed rounds
  −0.00025 (4/4 folds < 0).
- **By delay:** 0–24 h −0.00021 [−0.00033, −0.00008], 24–48 h −0.00037 [−0.00065, −0.00004], 48–72 h +0.00010
  [−0.00040, +0.00064]. So the extra long-delay rows don't even help the long-delay cohort.
- **Sanity:** the control's Spearman vs the pool's va_tsfx24g is 0.99557 (within-event 0.9805), so the base rebuild
  matches Adarsh's. This replaces A0, and local driver1 was stopped.
- **House gate** vs pool + box kept (0.81773): control +0.00006 (4/4) PASS, which is just a re-seed of tsfx24g;
  q30 +0.00002 FAIL.
- **Verdict:** DEAD. The extra (event, cutoff) pairs behave like re-snapshots (PT §18), not new events. No
  JOB-wasabi-3.

## W3 (Q17 steps 1-2) and W4 (Q24), 2 Nov 11:50, box JOB-wasabi-2. W3 DONE (decision), W4 DEAD

Box run: 6 h 15 min (the box was oversubscribed); peak 8.4 GB for the day-6 cache.
- **Day 6:** Q11 exposure bag 0.83567 vs control 0.83391 = **+0.00175 [+0.00144, +0.00211]**.
- **Day 4, same-box reference** (on JOB-wasabi-1's control cache): 0.81477 vs 0.81299 = **+0.00178 [+0.00141,
  +0.00208]**. Adarsh's day-4 number was +0.00175.
- **Reading:** the exposure family's edge is flat between day 4 and day 6, so it doesn't grow with impression volume.
  The VAL_DAY=4 greedy weights don't under-weight exposure for the eval, which confirms A6's volume-weighted greedy
  null.
- **W4 (Q24) DEAD:** its pass needed λ_6 ≥ 2·λ_4, a growing exposure effect, and W3 shows none.

**loop-wasabi queue is now empty:** W1/W2 dead, W5 dead, W6 dead, W3 done (null), W4 dead, W7-W20 dead (fresh eyes).
