# E4 / Q7 verdict: FAIL (killed on the confirm split)
Full numbers: results.txt (run.py). Pre-registration: PREREG.md (written before days 4-5 were computed).
- Reproduction d1-3: primary +0.89 +- 0.38 (z 2.33), h2h +11.21 +- 2.32 (n 2,818); top-3 +0.93 +- 0.38. Matches Fable exactly.
- Confirm d4-5: primary -1.43 +- 0.52 (z -2.75), h2h -2.25 +- 3.15; top-3 -1.41 +- 0.52. Pooled +0.04 +- 0.36 / +0.07 +- 0.36.
- Control (shuffled states): -29.4 +- 0.65 (a random reorder; as expected in PREREG, no artefactual gain).
- Realised total: primary 50.77, top-3 50.80 vs 50.74 (#152 alone 51.21).
- (a) The gain is all in the first 36 h: 0-36h +2.19 +- 0.42, 36h+ -1.10 +- 0.45. Same clock confound as Q6.
- (b) vs #152: pooled -0.51 +- 0.33; 0-36h +0.62 +- 0.29, 36h+ -1.10 +- 0.45. C1 (#152 tiebreak) = primary;
  C2 (#152 early, table late) -0.72 +- 0.29 vs #152. "Table only in the first 36 h on top of #152" (+0.62 on
  those rows, ~+0.2 pooled) is a post-hoc slice selected on the same data; not a lever.
- No code change (step 4 is only for a PASS).
