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
## BET (below the lever bar): Q6, R1 lambdarank in lane A, in points (round-2 replay, paired vs the r3-config offers)
- Overall 50.82 vs 50.74: +0.083 +- 0.072 (z 1.14), P(gain>0) 0.87, worst case (gain - 2 SE) -0.06. score_round.py agrees (+0.08, SE 0.07).
- All of it on lane A's 3,370 rows (known users, no valid past click; 764 clicked): 19.50 vs 15.84, +3.66 +- 3.18 (113 wins / 85 losses).
  1,776 of 75,000 picks change, none outside lane A rows. 75,000 / 0 dup / 0 invalid; check_local PASS 57.5 s (2 threads).
- Identical at the default: model files and offers byte-identical. Setting OfferModel(gbdt_objective="lambdarank"), env VENUE_GBDT_OBJECTIVE.
- Bug found: venue/build.py's checkpoint key ignores the new env var -> the first build silently reused the default model
  (fixed in the copy: key includes the var only when on). Caveat: lambdarank raw score through a sigmoid competes with the
  new-item scorer's probabilities in the same argmax (untested). One split, no permuted control. r2/q6/.
## DEAD with #152: Q6b, lambdarank in lane A on top of #152 (warm_early_h 36 + alt_hits)
- #152 rank vs #152 binary: 51.36 vs 51.36, -0.006 +- 0.062 (z -0.1); score_round -0.01 (0.06). Lane A rows (764 clicked) -0.26 +- 2.73.
- alt_hits overrides 562 of Q6's 1,776 changed picks; Q6's lane A gain came from rows alt_hits now takes. Without alt_hits: +0.083 (= Q6).
- Sanity: #152 binary vs #151 +0.62 +- 0.12 realised (= Adarsh's raw replay); warm_early_h 36 alone +0.47 +- 0.11.
- Identical at default: unpatched 9f94d04 vs patched default byte-identical; patched default + #151 config = r0 offers (md5 72719fc9). r3/q6b/.
