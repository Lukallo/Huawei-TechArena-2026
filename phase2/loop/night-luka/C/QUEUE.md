# Area C queue
- [done r1] Q1/Q2/Q3, DECISION_RULE v1, score_round_v2.
- [done r2] day-0 hybrid prereg PASS (DAY0_RULE.md), k6+altA additive, Q2b mixture null.
- [next] Robustness of the day-0 hybrid: X as a continuous curve (6..48 h) on half 1 only, to check that 36 is not a cliff;
  try the early-config switch on k6 with the hybrid (k6 early, ref late) vs m0.2 (already in the family, fine).
- [next] Dry-run the 13:00 procedure on round 2 end to end (sweep cfg -> make_hybrid -> v2), with timing.
- [idea] A smooth decay instead of a step: early m, d interpolated by hours since T0. New family; prereg needed. Low priority.
