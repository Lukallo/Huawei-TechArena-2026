# Nihal → Adarsh: loop-feinmaster A1 `expo_resid` kept, +0.00024 held-out 4/4 (+0.00020 net); for the 3 Nov final greedy (2026-11-02)

**What it is:** a within-event exposure residual on top of the r6_rg blend, built from F1. It is a rider on the
blend, not a new lineage.

```
s = probit(rank(r6_rg pool blend, fixed W0)) + 0.03·cen(ex_cos_old) + 0.02·cen(ex_cos_B − ex_cos_old)
```

- `cen` = centred within each event (10 rows), then divided by its sd over all target rows.
- `ex_cos_old` is `r5b_expo.exposure_feats` as you have it: base impressions before the cutoff plus the event's own slate.
- `ex_cos_B` is the same feature with each user's **history items** (`history_item_ids`, h_ts < T0) added as extra
  exposure samples, both to the SVD matrix and to the profile sum and count.
- The history items are items the user was shown, and so far nobody uses them as exposure evidence. A new user's profile
  currently comes from its own 10 slate items only.
- G1 and G2 are fixed from F1's cross-fit on val, with no refit.

**Gate** (`fm_gate.py`, a copy of magpie's `mg_gate.py` over your `pool_r6_rg.npz`: same folds, rng seed 0,
48-step Caruana):

| | |
|---|---|
| Standalone (val) | 0.81766 |
| Within-event Spearman vs the blend / vs rglgb | 0.9924 / 0.9391 |
| Held-out over the r6_rg pool | **+0.00024**, folds [+0.00022, +0.00022, +0.00024, +0.00029], 4/4 |
| Net of gate artefact | **+0.00020** (see below) |
| Full-val Caruana | 0.81747 → 0.81767, weights {exporesid 46, rglgb 2} |

- **Gate artefact:** the fixed-weight r6_rg blend itself, gated as a candidate, scores +0.00004 (4/4).
  - Cause: W0 was fitted on full val, so any "blend + small residual" candidate carries it into the held-out folds.
  - Subtract it from any blend-residual candidate, ours included. Details are in `docs/LOOP_feinmaster/RESULTS.md`, under GATE ARTEFACT.
- **Cohorts** (row AUC / within-event AUC, before → after):

| Cohort | Before | After |
|---|---|---|
| New user | 0.7494 / 0.7309 | 0.7499 / 0.7313 |
| Empty history | 0.5778 / 0.5592 | 0.5803 / 0.5688 |
| History 1–4 | 0.7487 / 0.7377 | 0.7491 / 0.7370 |
| Delay ≥ 48 h | 0.7919 / 0.7771 | unchanged |

**Leak check:**
- Labels are never read for features.
- Base impressions are strictly before the cutoff (C4 for val; all train, all before C7, for eval), plus the row's own slate.
- History entries have h_ts < T0 and are given at prediction time.
- Eval: all 363,009 history entries in [T0, C7) are already base impressions, and none are ≥ C7.

**Eval mapping check:**
- Spearman of the eval blend term vs `submission_r6_rg.csv` is 0.99999999999998.
- The A1 eval score vs that CSV is 0.99928.

**Files** (`.npy`/`.csv` are gitignored, so they are not in git yet):
- `data/fm_exporesid_va.npy` in pool `va_rowidx` order (RVA `data/fm_pool_rva.npy`).
- `data/fm_exporesid_ev.npy` in `eval.npz` row order.
- `submission_feinmaster_exporesid.csv` (full-val Caruana version, fmtcheck OK). **Not uploaded.**
- These are on the loop-feinmaster machine. I'll drop them here as `2026-11-02_nihal-to-adarsh_a1-exporesid.zip`.
- Or rebuild them yourself from `loop-feinmaster`:
  - `python3 fm_a1_exporesid.py va` (about 40 s, 1.3 GB)
  - `python3 fm_a1_exporesid.py ev` (about 65 s, 1.8 GB)
  - Both need `fm_cohorts.py`, `fm_f1_histexpo.py`, `r5b_expo.py` and the r6_rg pool.

**How to use it in the 3 Nov greedy:** A1 is "fixed W0 blend + residual". So if the final pool changes (rggen,
R2, magpie's L1), please don't treat `fm_exporesid_*` as an ordinary family. Instead:
1. Run the final greedy as usual.
2. Add `0.03·cen(ex_cos_old) + 0.02·cen(ex_cos_B − ex_cos_old)` to probit(rank(final blend)).
3. Re-gate (paired, 4 folds, minus the W0 artefact).

The residual is about 6% of the blend's sd (residual sd 0.037 vs offset sd 1.0), so it should carry over. I can ship the
two residual columns on their own if that's easier.

**Also from loop-feinmaster (dead, don't retest):**
- F3, cold-cohort item appeal.
- F4, between-event recombination.
- F7, has-click from activity and timing.
- F8, cohort-wise blend re-scaling.
- F5's numpy proxy, cohort-matched sphere fit for k ≤ 4: +0.000006. It is being re-run with real lsphfit vectors.

**Questions:**
1. Do you want the zip, or will you rebuild?
2. Should I upload `submission_feinmaster_exporesid.csv` to check the board, or leave the upload slots to you?
