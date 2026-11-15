# Jotaro r6: warm_early_h 36 at a second real round start
Verdict: UNINFORMATIVE. At the round-1 real start e36 changes 0 of 75,000 rows, so ON - OFF = 0.000 exactly. The only real-start evidence is still round 2, where deeper users gain more (+0.74 (0.20) official), not less.
Prereg: PREREG.md (written before any run). Scripts: j1.py -> j1.out, j1b.py -> j1b.out, j2.py -> j2.out. Per-row data: C:/ta/scratch/jotaro/j1_rows.pkl.

## Frame 1: round-1 real start (history = pre-round feedback only; rows = round-1 labels)
- Clock as in solution.py `_r3_rules`: t_early = min(x_pred t) + 36 h = 1736510403. That gives 22,500 early rows, 18,059 early warm rows and 8,152 early warm clicked rows.
- Picks use Zoro's missdecay (z1 state/pick, one m), OFF m 0.1 vs ON m 0.2 on early rows. Rows changed: **0**. LB and the slate-insertion estimate are both +0.000 (0.000) on every mask, and on both halves.
- Why nothing changes:
  - Pre-round history has almost no repeat exposures: only 1,347 of 238,629 user-items (0.56 %) were shown more than once.
  - Only 728 of 18,059 early warm rows (4.0 %) have any miss on a valid clicked item.
  - Users have 20 pre-round events (median 5 clicks).
  - The miss term changes picks only between m 0 and m 0.1 (96 rows, j1b). Any m from 0.2 to 3.0 gives the m 0.1 pick on every row. The penalty never crosses a click-count gap here.
- So round 1 cannot test e36. It is a different regime from round 3, which will have 2 rounds of history with repeat exposures.

## Frame 2: round-2 real start, early36 rows only, p_e36 vs p_r3 (Robin's replay_r2.pkl)
| mask | rows | changed | official d (SE) | halves | realised d (SE) |
|---|---|---|---|---|---|
| all rows | 75,000 | 1,938 | +0.14 (0.05) | +0.12 / +0.16 | +0.47 (0.09) |
| early, all | 22,679 | 1,938 | +0.46 (0.16) | +0.40 / +0.53 | +1.31 (0.26) |
| early, users with round-1 events (all have 15) | 18,121 | 1,938 | +0.58 (0.19) | +0.50 / +0.66 | +1.70 (0.34) |
| early, no round-1 events | 4,558 | 0 | 0 | | |
| early, past clicks > 9 (deep) | 9,702 | 968 | +0.74 (0.20) | +0.86 / +0.62 | +0.80 (0.38) |
| early, past clicks <= 9 | 9,957 | 970 | +0.33 (0.28) | +0.07 / +0.59 | +2.39 (0.49) |
- The ">= 10 round-1 events" split asked for cannot split anything: every round-1 user has exactly 15 round-1 events, and total history is at most 35 events. I used past clicks (median 9) as the depth measure instead.
- On the official scale deep users gain more, which is round 3's situation. That contradicts the idea that the gain is a shallow-user artefact.
- This is still the same single real start, so it does not address the pseudo-round tail (OFF beats ON by +1.3 to +1.5 there).

## Bottom line
- There is no second real start that can test e36. Round 1 gives exactly 0, and round 2 is the only informative start: +0.14 (0.05) official overall, larger for deeper users.
- The decision rests on whether round 3's start behaves like round 2's real start (+0.14) or like the pseudo-rounds (-1.3 to -1.5). This check does not change that.
