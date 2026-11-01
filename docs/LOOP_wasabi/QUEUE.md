# loop-wasabi Track B queue

Format: `## W<n> [OPEN|RUNNING|DONE|DEAD: reason] title`. Full mechanism and evidence for the items carried over
from Adarsh's queue are in `docs/R5_LOOP/QUEUE.md` (Q35, Q17, Q24, Q30). Read those sections before starting.

## W1 [RUNNING, gate executor 2 Nov] Q35 gate, steps 1–2: exposure-aware sphere fit at the day-4 cutoff (no bag needed)

- Port `docs/R5_LOOP/diag/r7_lab2.py ARM=expo_est` to real data in the `docs/R5_LOOP/diag/r7_real_ref.py` frame,
  at the day-4 cutoff.
- The offset per training event is a·E[log π_u(g)] + b·e_u·(f_i − m_g), with (a, b) = (0.63, 1.78). Exposure
  coordinates come from `r5b_expo.py` (label-free impressions before the cutoff, plus the event's own slate).
- Variant: a per-event offset from Q32's e_u^(h).
- **Non-circular gate:** split-half c_AB of the new vs old sphere vectors (`splithalf.py`). Then the within-event
  AUC of the taste-only part on VAL_DAY=4 first events (mean-history and Rocchio queries).
- **Pass to W2:** c_AB +0.01, or taste-only within +0.002. Cost: about 1 h, < 3 GB.

## W2 [WAITING on W1 pass and A0] Q35 step 3: residual columns over the tsfx24g bag

`sph_roc`, `sph_full` and `sph_hist` from the new vectors, as residuals over the local tsfx24g bag (`r6b_gate.py`
harness, probit(rank) base). **Pass:** ≥ +0.0001 with CI > 0. Heavy build spec in Adarsh's Q35.

## W3 [WAITING on A0] Q17 steps 1–2: the Q11 exposure family at VAL_DAY=6

- Needs a day-6 tsf K24 cache (a 6.6 GB build, alone).
- Report expo vs control at day 6 against day 4's +0.00175.
- Step 3 (the volume-weighted greedy) is already DEAD: see `docs/R5_LOOP/RESULTS.md` A6. Don't redo it.

## W4 [WAITING on W3] Q24: residual exposure slope at day 4 vs day 6, extrapolated to eval

**Pass:** day-6 Δ ≥ +0.0002 global and λ_6 ≥ 2·λ_4. Spec in Adarsh's Q24.

## W5 [WAITING on A0] Q30: `TARGET_END=split`

- In `pipeline.py` `train_events`: `w = (e_ts >= c) & (e_ts < end)`.
- Rebuild the tsn24 val cache (6.6 GB, alone).
- Bag at Q28's n* × (rows ratio)^0.5.
- **Pass:** ≥ +0.0002 with CI > 0, and no loss in delay 0–24 h.
