# RESULTS (newest last)

## PASS (lane A scorer, AUC only): R1 lambdarank on lane A's features (executor R, PREREG2 d82ec8c)
- Within-slate AUC on pooled round-1 slates (round-2 input), paired vs shipped lane A: split A +0.0066 +- 0.0012 (z 5.5),
  split B +0.0049 +- 0.0019 (z 2.5); seed 1 +0.0047 / +0.0045; permuted control 0.485 / 0.494. Coordinator re-ran split B
  seed 0: per-slate arrays identical. vs mode 2 +0.0096 (A) / +0.0067 (B). slate_acc: no change (+0.0005 / +0.0031, z <= 1).
- Caveats: early stopping on ndcg@1 keeps 12-118 trees (split B s1: 12). R2 (rank_xendcg) is below shipped. AUC only:
  NOT yet translated to points on the rows lane A serves (known users with no valid past click). -> Q6.
- Files: claude/blissful-hawking-vw73z7 phase2/probes/2026-11-14_lanea_auc/R/.
