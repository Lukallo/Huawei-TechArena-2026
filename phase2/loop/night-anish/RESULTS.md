# RESULTS (newest last). Banners: PASS / CANDIDATE BOMB lines go here at the top.

## Round 0: anchor reproduced
Adarsh's harness (r0/harness, paths adapted to Linux) gives exactly the published numbers: T=4 anchor 93.06 / 57.69 /
LB 53.69 on 6,065 rows; round-3 policy LB 54.00 (dLB +0.31 ± 0.26); T=3 51.68 → 52.44 (+0.76 ± 0.26). Error map: reuse
Adarsh's (r0/ERRORMAP_adarsh_r0.md) rather than build a second one.

## Round 1, bomb finder (Opus, "the game"): no bomb (r1/bomb/RESULT.md)
- Rival offers on round 1 (share of rival item-slots): global #1 hit 20.0 % (on 99 % of rows), other top-5 hits 32.9 %,
  the user's favourite 14.8 % (covered on 86.6 % of rows we did not), other past clicks 15.2 %, top-20 7.8 %, rest ~9 %.
- Win rate per offer: favourite 18.8 %, other past click 14.3 %, hits ~5 %. Real round-1 slates: favourite 30.45,
  most recent 30.36, runner-up 12.26, our offers 24.90.
- Copying by rivals: each extra past click of the user on the slate cuts P(favourite wins) by 8.24 ± 0.61 pts, for
  everyone offering it, so it moves scores, not ranks. The favourite beats the runner-up head-to-head in every bin.
- H1 (switch when both covered) -1.28 / -1.98; H2 (crowded slate) -2.20 / -3.17: dead. The full-credit lever is
  already the round-3 pick.
