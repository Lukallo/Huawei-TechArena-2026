# RESULTS (newest last)

## PASS (lane A scorer, AUC only): R1 lambdarank on lane A's features (executor R, PREREG2 d82ec8c)
- Within-slate AUC on pooled round-1 slates (round-2 input), paired vs shipped lane A: split A +0.0066 +- 0.0012 (z 5.5),
  split B +0.0049 +- 0.0019 (z 2.5); seed 1 +0.0047 / +0.0045; permuted control 0.485 / 0.494. Coordinator re-ran split B
  seed 0: per-slate arrays identical. vs mode 2 +0.0096 (A) / +0.0067 (B). slate_acc: no change (+0.0005 / +0.0031, z <= 1).
- Caveats: early stopping on ndcg@1 keeps 12-118 trees (split B s1: 12). R2 (rank_xendcg) is below shipped. AUC only:
  NOT yet translated to points on the rows lane A serves (known users with no valid past click). -> Q6.
- Files: claude/blissful-hawking-vw73z7 phase2/probes/2026-11-14_lanea_auc/R/.
## Round 0 (analyst, Opus; finished on disk before the usage limit, read by the orchestrator at 07:55)
- Emulation anchor reproduced exactly: T=4 93.06 / 57.69 / LB 53.69 (6,065 rows); T=3 92.70 / 55.75 / 51.68 (12,121).
  Round-3 policy (old GO, mode 4 rival) +0.31 (0.26) / +0.76 (0.26) dLB. emu_out.txt.
- Round-2 replay of the PR #151 config, picks rebuilt here from the round-2 input (r0/analyst/r3_offers_r2.csv, 75,000 rows),
  scored with phase2/r3prep/score_round.py: 50.74 vs r2ad 42.40, +8.34 +- 0.51 realised (new 48.70 vs 16.82, known 51.00 vs
  45.72) = Luka's numbers exactly. ERRORMAP not written (stopped by the usage limit).
## DEAD: U (decayed user x item click count + is-most-clicked), AUC z 5.4 / 0.55 (split B fails). PREREG2.
## PASS thin (weak): S (A3 slate_acc decider) z 2.6 / 2.01, reused data; coordinator re-run identical.
## Measurement: L learning curve, window 25 % (pooled only) +0.0145 AUC z 10.6.
## DONE: blind review of PR #151 (Fable): no point/validity defect; 2 GO checks (events cols, r3 rules N/M); posted on #151 and #148.
