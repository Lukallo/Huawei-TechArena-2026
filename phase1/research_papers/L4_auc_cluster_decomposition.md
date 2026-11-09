# Decomposing Global AUC into Cluster-Level Contributions for Localized Model Diagnostics
- **Authors / venue / year:** Agus Sudjianto, Alice J. Liu / arXiv stat.ML preprint / Aug 2025
- **URL:** https://arxiv.org/abs/2508.07495 (HTML: https://arxiv.org/html/2508.07495v1)
- **Topic lane:** 4 global-AUC calibration
- **Licence / PDF stored:** link only
## 3-line takeaway
1. Theorem 1: with positives split into clusters P_1..P_K and negatives into N_1..N_K, global AUC = sum_{i,j} w_ij * AUC_ij, where AUC_ij = P(s(x+) > s(x-) | x+ in P_i, x- in N_j) and w_ij = |P_i||N_j| / (|P||N|). Weights sum to 1.
2. Diagonal terms (i=j) are within-cluster ranking; off-diagonal terms are cross-cluster ranking and are the only place where score *level/scale comparability across clusters* matters. A weighted average of within-cluster AUCs does NOT recover global AUC.
3. In their fraud case study the off-diagonal mass dominates (0.651 of 0.771), i.e. most of global AUC comes from ranking positives of one cluster against negatives of another.
## Relevance to our problem
Our clusters are user-history-length bins (cold 0-2 vs warm). With 26% of rows cold, w_cold,cold is only ~0.07, while cross terms (cold positives vs warm negatives, and warm positives vs cold negatives) carry ~0.38 of the weight. So the "cold-user AUC 0.75-0.79" number is a diagonal term; the lever for GLOBAL AUC is just as much the two off-diagonal terms, which are controlled by how cold-user scores are shifted/scaled relative to warm-user scores. The theorem gives us an exact, additive scoreboard to see which block any post-hoc transform moves, instead of staring at one global number that moves by 1e-4.
## Testable in ≤3 h on our features?
**yes.** How: (1) On the validation half, bin rows by user history length {0,1-2,3-5,6+} (optionally x no-click-vs-click event); compute the 4x4 matrix AUC_ij and w_ij from the blend scores (sklearn roc_auc_score on the subset pos_i ∪ neg_j); verify sum w_ij*AUC_ij equals the global AUC to 1e-6. (2) Apply the candidate transforms (colleague's cold temperature; per-bin affine s' = a_k + b_k * s; per-bin blend weights) and recompute the matrix: a transform that raises the diagonal cold block but lowers the cold-pos/warm-neg block is a net loss and the matrix shows it directly. (3) Optimize (a_k, b_k) per bin with Nelder-Mead on validation global AUC (4 bins x 2 params, seconds per evaluation on 530k rows with a fast rank-based AUC), fit on half A, check on half B.
## Expected effect on global AUC and risk
Diagnostic, not a method; expected direct gain 0 by itself, but it is the cheapest way to decide between competing transforms within minutes and to catch the failure mode where a cold-user fix wins per-event AUC but loses global AUC. Risk: none (read-only); per-bin affine search has small overfit risk, mitigated by the half/half split.
