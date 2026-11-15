# #147 for round 4: tie-break inside MDE: results (per PREREG.md 17ef3fc6; one run, `out.txt`, 12 s)

`python phase2/r3rank/mde_tie/mde_tie.py <r4fast solution.py @ luka/r3-newmodel e523da80> venue_data/round-2`.
Base = cand MDW5. T0 reproduces #162: LB 0.5121 ± 0.0058 on 33,932 clicked round-2 slates (4,851 users).

| tie-break vs T0 recent (shipped) | x_pred rows changed | dLB (z) | user halves | both-on h2h (n) |
|---|---|---|---|---|
| T1 item CTR | 9.3 % | −0.0106 ± 0.0033 (−3.2) | −0.0065 / −0.0146 | −0.037 ± 0.027 (3,810) |
| T2 game-window popularity | 6.9 % | −0.0088 ± 0.0029 (−3.1) | −0.0081 / −0.0096 | −0.008 ± 0.032 (2,472) |
| T3 oldest click (contrast) | 15.5 % | −0.0271 ± 0.0041 (−6.5) | −0.0227 / −0.0314 | −0.005 ± 0.025 (4,570) |

**Verdict: DEAD for every alternative. Keep r4fast's `recent` tie-break.**
- Ties are not rare: the tie-break decides on about 15 % of x_pred rows (T3 changes 15.5 %), so the choice matters.
- Recency is the right key in the lower-bound accounting (oldest −2.7 pts, z −6.5). Its edge is slate presence: in the
  both-on head-to-head every alternative is level with recent (−0.04..−0.005, all |z| < 1.5). The field re-offers the
  recent click, so breaking ties towards it keeps us on the consensus item with full credit.
- #147's consensus key can't act inside MDE: an exact tie means equal clicks, shows and shows-since, so the share of
  the user's slates showing each tied item is identical too.
