# Round 5, angle 4: global-AUC structure and public/private noise (30 Oct 2026)

## Global AUC is almost entirely cross-event pairs
- Source: arXiv 2508.07495, Theorem 1 (read): AUC_global = Σ_ij w_ij·AUC_ij with w_ij = |P_i|·|N_j| / (|P|·|N|). A
  weighted mean of within-cluster AUCs does not recover the global AUC.
- Applied to us (inferred arithmetic): each positive has 9 same-event negatives out of about 496k negatives in eval. The
  within-event pairs make up about 9/496,000 ≈ **0.002%** of all pairs. The board metric is therefore a cross-event ranking
  of absolute P(row clicked). It rewards within-event taste only through how it moves the absolute probability. It
  rewards **between-event level** (c_u, slate quality, has-click) directly. This matches the old finding that the biggest
  oracle gap is has-click (EXTERNAL_BRIEF: about 0.68 vs 0.79+).
- No published per-group calibration trick for pooled AUC was found. A Pega forum post (search snippet only) shows that
  base-rate differences between groups can inflate pooled AUC to 0.85 with random within-group scores. That is the same
  effect in reverse: **the score has to carry each event's base rate correctly.** A pointwise GBDT already does this. A rank
  average of per-event softmaxes would not.

## Public vs private: how much can the split move a gap? (`r5_split.py`, measured)
Two real validation prediction sets with matching labels (`data/c2_pva_lgb.npy`, `data/c3_pva_lgb.npy`; 479,280 rows, AUC
0.7959 vs 0.7810, corr 0.94). 200 random 30/70 row splits, the split the instructions describe:
- SD of one model's (public − private) AUC: **0.0029**. Every team moves together by this much.
- SD of (public − private) for the **difference between two models: 0.0013** (eval-scale × 0.95 ≈ 0.0012).
- So a public gap of 0.0028 between us and the 15th team is about 2.2 SD. Noise flips it in roughly 1–2% of cases, assuming
  the two models are no more alike than c2/c3 (inferred, normal approximation). With several teams between us and the line,
  noise alone does not get us in.
- If the FAQ is right that the final score uses the **full** eval set, the public 30% is shared with the final score, and
  the SD of that difference falls to about 0.0013·√0.7 ≈ 0.0009 or lower.
- Practical rule: public differences under about 0.001 between **our own** candidate submissions are not informative. Pick
  the final submission by validation (which has ranked every blend in board order) and use the board only as a tiebreaker.
