# Zoro r6: e36 gain by miss era; previous-round-only variant
Verdict: round 3 at x_pred time is structurally the real-start regime: +0.14 (0.05) official expected. The relevant downside is about -0.4 to -0.5, not -1.3 to -1.5.
Prereg: PREREG.md. Script: z3.py -> z3.out (13 s). Tables: C:/ta/scratch/zoro/z3_tables.pkl.
Sanity: OFF = p_r3 and ON = p_e36 on 100 % of A rows. All 4 frames reproduce Jotaro's and my r5 totals.
Eras of misses: pre (< R1), r1 [R1, S), r2 [S, cut). Demoted = OFF pick, promoted = ON pick. Gains are on the frame's all-rows scale (official, SE, halves; realised).

## 1. Real round-2 start (A): 1,938 changed rows
- Every switch demotes an item whose misses are from round 1, the previous round: 1,921 rows dem:r1 and 17 rows dem:pre+r1. No pre-round-only drivers.
- Promoted item with no misses: 1,370 rows, +0.17 (0.04), halves +0.17 / +0.17, realised +0.48. All of the gain is here.
- Promoted item with round-1 misses: 563 rows, -0.03 (0.03).
- Promoted item clicked in r1: 1,135 rows, +0.11 (0.03). Not clicked in r1: 803 rows, +0.03 (0.03).

## 2. Pseudo-rounds: the losses come from same-round misses
- B1 (cut day 2), ON -1.33 (0.14): the demoted item has a round-2 miss on 1,601 of 1,632 switches, worth -1.35 (0.13). The 31 rows with only r1 misses give +0.02.
- B2 (cut day 3), ON -1.55 (0.14): 1,557 of 1,581 switches, worth -1.55 (0.14). The 24 rows with only r1 misses give 0.00.
- The worst classes have a promoted item with no misses or only r1 misses: about -0.6 each in both frames.
- C (stale) has no r2 misses (history is cut at S), yet it still loses: -0.41 (0.13) on 1,579 rows, all dem:r1.

## 3. PREV variant: m 0.2 on misses before the current round start, 0.1 on same-round misses (early 36 h rows only)
| frame | ON vs OFF | PREV vs OFF | PREV halves | PREV realised | PREV rows |
|---|---|---|---|---|---|
| A real r2 start | +0.14 (0.05) | +0.14 (0.05), identical to ON | +0.12 / +0.16 | +0.47 (0.09) | 1,938 |
| B1 cut d2 | -1.33 (0.14) | -0.50 (0.10) | -0.74 / -0.26 | -0.22 (0.19) | 1,227 |
| B2 cut d3 | -1.55 (0.14) | -0.40 (0.09) | -0.47 / -0.32 | -0.22 (0.15) | 1,001 |
| C stale | -0.41 (0.13) | -0.41 (0.13), identical to ON | -0.55 / -0.26 | -0.16 (0.26) | 1,579 |
- PREV removes 63-74 % of the pseudo-round tail, but still loses at about 4-5 SE. The tail is not removed, so there is no PATCH.diff (per the coordinator).
- A patch would also change nothing in round 3. At round-3 x_pred time the history ends at the round start, so every miss is from a previous round and PREV is identical to e36. The boundary would be min(x_pred timestamp), which is the clock `_r3_rules` already uses.

## 4. Verdict
- The -1.3 to -1.5 tail cannot occur in round 3: 98 % of it is driven by same-round misses, and round 3 has none at x_pred time.
- Round 3 matches A on every structural point: history ends at a real boundary, all misses are from a previous round, and the e36 rows fall within 36 h of the history end. Expected gain: +0.14 (0.05) official, +0.47 realised.
- The relevant counter-evidence is that doubling previous-round misses still loses -0.40 to -0.50 in B (fresh history, no boundary) and -0.41 in C (stale). So e36 wins only right after a real boundary, and that is a single observation.
- Break-even: P(A-like) about 75 %, from 0.45 / (0.45 + 0.14).
- Call: ship is defensible, because round 3 is a real start and has the same structure as A. It is a small, thin bet: +0.14 if it behaves like A, about -0.45 if it does not.
