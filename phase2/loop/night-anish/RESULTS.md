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

## Round 1, lever finder (Opus, error-map row 1, 0 < f_pool <= 0.5): segment loss is an LB artefact (r1/lever/RESULT.md)
- 947 rows at T=3 / 482 at T=4. The round-3 pick is on the round-1 slate only 21.9 / 24.1 % (our round-1 offer was
  that item in 2.6 / 5.2 %), so LB 13.9 / 18.3. When it IS on the slate it wins 63.8 ± 4.2 / 75.9 ± 4.6, above the warm
  average (~56 / 58).
- **Trap found:** "switch to a past click with f > 0.7 when the lead is <= 1" gives dLB +0.85 ± 0.16 / +0.74 ± 0.18
  (clears the LB PASS bar), but head-to-head the favourite wins 67.4 vs 8.5 (d -58.9 ± 7.3, n 129; -71.4 ± 7.0, n 77),
  and the counterfactual yardstick says -31..-41 per switched row (≈ -1.3 to -1.8 points per round). A random switch
  also gains LB. **Any switch away from a low-f pick inflates LB.** Don't judge such switches by LB alone.
- Area DONE: recoverable loss ~0 (the error map's 1.81 is not real).
