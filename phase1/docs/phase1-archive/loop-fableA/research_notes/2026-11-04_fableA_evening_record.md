# fable-A / tyler — evening record, 2026-11-04 (17:40-22:15 UTC)

Scripts: research_notes/fableA_scripts/ (this branch). All numbers are AUC deltas in 1e-6 unless stated.

## Final file (fleet decision, verified by me)
STACK-2 = box4_STACK2.csv md5 cb2200b1805642c6c133c4a6b44b5a8a = gated B (ef6a0b60) + 0.79*0.015*z(SRS10c), no L22.
Byte-rebuilt with my own code (stack2_rebuild.py); SRS10c ev confirmed POOL order. Expected public ~ +20 +- 16 over
B+L22 (0.832914). Fallback STACK-1 noC2 a49f39ad (content check PASS).

## What passed (mine)
- F2 lag-GATED member swap (J40d + J26 no-lag only where lag >= 48 h after the cut), fixed P5 counts, on B+L22:
  +9.0, pooled event-bootstrap P 0.940 (gated_bl22.py, gated_pooled.py). Inside STACK-2.

## What I closed (no passer)
- R184 cold-only LGBM: worse than P5 on its own slice; gated replacement -0.6 / d6 -1.8 (r184_gate.py).
- R172b A2 swap: member has 0 Caruana weight in per-half refits -> null (swap_a2.py).
- cdm x 1[h_len<=2] (bob (5)B): confirm +12.5 vs cost 13.7 -> FAIL; cdm value is warm within-slate (cdm_cold.py).
- L22 family (5-seed bags): item-level and finer grid fail val; item-level negative on d6 (l22fam_read.py).
- user x group hierarchical lift: dead (l22_uc.py).
- Slate LSE renormalisation: val ~0, d6 +55 (P 1.0) and NOT a missing-member artefact (lse_artefact.py), stacks with C2;
  WITHDRAWN after C2's public null (d6-only evidence transfers ~0). Files left on orphan branch tyler-assets.
- F2 lag offset on the blend: dead (level is right, the harm is within-slice ordering) (lag_offset.py).
- F2 refit-gated variant: +12.2 on B+L22, a third from re-weighting; needs in-sample refit -> not built.
- SINGLE (Luka's one-model order; spec box/single/SINGLE_SPEC.md on claude-dev): J26 tower FULL -205 vs control,
  4/4 halves negative -> FAIL (expected on record before the run). Ablations (box4, g6 tower): taste term +103,
  segment x group table INSIDE the softmax -119, lag cap -24.

## Facts worth keeping
- Eval lag mix after C7: <24 h 66.6 %, 24-48 16.6 %, >=48 h 16.8 % (not ~70 %). Final cache trains lags to 144 h,
  only 1.1 % of eval is outside training-lag support (lag_support.py). A supported >72 h test does not exist in the data.
- Row orders: component *_ev.npy from the boxes are in eval.npz (final_Rev) order; box_pool ev_* columns, PROBE CSVs and
  the L22 / SRS ev files are in POOL ev_rowid order. Align by rowid; within-event corr with P5 ~0.99 vs ~0.12 tells them apart.
- Zero-click items (collapsed sphere direction): <= 0.05 % of candidates in every set, eval lowest (zeroclick.py).
- Public anchors today: d6-only pieces (C2) transferred ~0; val-supported L22 transferred ~0.9x val.
- Inside a slate softmax, a slate-constant term cancels; the L22 / SRS value is largely a between-event level, so it
  helps as a probit rider and hurts as a learned table inside the softmax.

## Review calls I made
- N1 (box4): my taste-leakage worry was wrong (frames are as-of-cut); the real failure was 50k free item intercepts.
- single_seggrp.py / single_net.py: PASS for leakage; oldboy caught the ehc method-of-moments degeneracy I missed.
