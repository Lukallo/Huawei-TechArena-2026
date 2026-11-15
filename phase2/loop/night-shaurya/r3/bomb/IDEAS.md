# r3 bomb finder: round 4 with every rival re-offering past clicks

Script `probe.py` (run: `python probe.py 0`), output `probe_h0.out`. Round-2 labels, user half 0 (md5(user_id) % 2 == 0),
14,608 warm clicked rows, 2,047 users. Ref = #152's rule (missdecay m0.2 for t < T0+36h, m0.1 after). SE = user bootstrap, 1,000.
Half 1 not run: nothing came near the bomb bar.

## Measured (round-2 labels)
- **Round 2 is already "round-4-like".** The three common re-offer rules are almost always on the realised slate already:
  mostclicked 100 % (our own submission), the r3 rule 99.7 %, most recent click 88.7 %. 88.5 % of rows have all three on
  the slate. They pick the same item on 58.6 % of rows (1 distinct pick), 2 distinct on 37.0 %, 3 on 4.4 %.
  So the field converging on re-offers adds about 0.4 distinct past clicks per row, not a whole new slate.
- **How the winner depends on k** (k = the user's valid past clicks on the realised slate):

  | k | share | ref hit | winner = on-slate #1 | #2 | #3 | uniform |
  |---|---|---|---|---|---|---|
  | 1 | 24.7 | 87.9 | 88.1 | – | – | 88.1 |
  | 2 | 32.0 | 53.5 | 53.7 | 36.0 | – | 44.9 |
  | 3 | 26.5 | 36.6 | 36.7 | 31.4 | 23.8 | 30.6 |
  | 4+ | 16.7 | 27.1 | 27.3 | 25.1 | 20.2 | 21.9 |

  The #1 − #2 gap narrows as the slate gets crowded (17.7, then 5.3, then 2.2) but **it never changes sign**.
  The winner is a past click on the slate 88–92 % of the time at every k.

## H1 (rank 1, dead): when the slate is crowded, offer the user's #2 or #3 favourite
- All rows: rank #2 dLB −29.93 ± 1.28, head-to-head −7.50 ± 1.64. Rank #3: −37.98 ± 1.14, head-to-head −11.64 ± 1.89.
- Crowded rows only (k ≥ 3; rows chosen using the realised slate, so this is descriptive): rank #2 dLB −8.45 ± 1.78,
  head-to-head −2.04 ± 1.97.
- Round-4-like rows (all three rival picks on the slate): rank #2 −29.77 ± 1.36, head-to-head −7.97 ± 1.72.
- Why it can't win with full credit for duplicates: if a rival already offers #2, it is on the slate either way, and we
  only choose which item we get credit for, so #1 wins (head-to-head above). If no rival offers #2, our offer adds it,
  and it can only take clicks from the other items. Neither case makes #2 better. **FAIL** (bar is +2.0 at 3 SE).

## H2 (rank 2, dead): on crowded slates, a different rule beats #152's rule
- Round-4-like rows, vs ref: m0.3 −0.97 ± 0.44 (head-to-head +1.32 ± 3.54); the r3 rule m0.1 everywhere −0.68 ± 0.18;
  mostclicked −5.92 ± 0.71; most recent −5.91 ± 0.74; c-only −3.57 ± 0.54. On k ≥ 3: m0.3 −1.50 ± 0.72, the r3 rule −0.52 ± 0.27.
- The order of the rules is the same on crowded rows as on all rows, so nothing flips when re-offers saturate. **FAIL.**

## Extrapolated (not measured)
- Round 4 should push k upward. That lowers everyone's warm hit rate, ours included: if k's share moves to 15/30/30/25,
  the k-weighted ref hit is about 47.0, against 53.1 now. This is a field-wide drop. No pick rule can avoid it, because
  every team that offers the clicked item gets the same full credit.
- Assumption: the per-k winner shares measured on round 2 carry over to round 4's more crowded slates. It holds as long
  as the user's choice depends on what is on the slate, not on who offered it (duplicates merge, so this is plausible).
- Round-2 slates were not augmented with a choice model. It isn't needed: the rank order holds at every k, including
  the round-4-like subset, which is 88.5 % of rows.

## Verdict
No bomb in "rivals all re-offer". Keep #152's rule for round 4. The only structural change is the field-wide drop in
the hit rate as k rises, and it affects every team equally.
