# Area C queue
- [running] Q3: round-1 sweep of the 20 configs (C/r1/sweep), then r1-winner -> r2 transfer table.
- [next] Q1c: random user-split (not md5) bootstrap of the full-round decision (select half A users, confirm half B),
  same rules + "pick by lower bound d-2SE" variant. This is the noise-only analogue of r3 -> r4.
- [next] Q2b: real tie-break null: compute ties in the missdecay score (needs scores; maybe from solution.py internals) or
  the user-level mixture of ref vs a candidate (two random mixtures, expected 0).
- [next] Horizon view: diff by day for k6 / m0.2_d0.1 / altA (are the knobs horizon-dependent in a smooth way?).
- [last] DECISION_RULE.md + score_round_v2.py (day-split + 2.5/3 SE + family count flag).
