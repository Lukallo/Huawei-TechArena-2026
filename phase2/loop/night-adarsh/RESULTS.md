# RESULTS (newest last)
PASS: none yet
CANDIDATE BOMB: none yet

## Replications of the round-3 candidates (independent of Luka's loop; exact replay on round-2 labels)
- warm_early_h 36: Robin r3 +0.47 (0.09) realised / +0.14 (0.05) official (Luka's q model); Daredevil r3 +0.47 (0.11), halves +0.47/+0.47, IPW official +0.36 (0.10), halves +0.29/+0.42.
- warm_early_h 36 + alt_hits: Robin r3 +0.62 (0.10) realised / +0.29 (0.07) official, halves +0.26/+0.32.
- alt_hits alone: Robin +0.15 (0.05) / +0.15; Nami r3 on its 764 clicked rows +6.81 (2.19), halves +5.41/+8.12, shuffled +1.70; Daredevil: these rows carry 4.3 % of IPW weight vs 2.25 % of clicked rows -> ~1.9x on official.
- Fallback paths: Zoro r3 PASS on #151 and #153 (0 dropped picks). Tested code == tk_venue_r3b (9f94d047).
## Round-4-only BET (Daredevil): fresh never-shown item rotation for game-born users with no valid past click (~3.5 % rows; first exposures took 36 %/32 % of day-0 clicks vs 13 % by day 4 for a repeated item); plausible +0.1..+0.3 official, downside ~-0.1; untested whether a non-hit unseen item pulls like the hits.

## Q2 (Zoro r5): KEEP warm_m 0.1. Real r2 start (official vs #151+e36): m 0.05 -0.47 (0.08), 0.075 -0.13, 0.15 -0.06; era splits -0.48..+0.01; age decay -0.41..-0.69. Low-m gain in pseudo-rounds comes only from same-round misses; round 3's recent misses are from a previous round (= real-start situation). Risk band of keeping 0.1: 0 .. -0.14.
## FLAG (Zoro r5): warm_early_h 36 tail. Pseudo-rounds inside r2: e36 OFF beats ON by +1.33 (0.14) / +1.55 (0.14); stale control +0.41 (0.13); real r2 start ON +0.14 (0.05). -> Jotaro r6 tests e36 at the round-1 real start.

## Off-slate accounting (Robin r5): raw replay charges off-slate switched picks 0. Corrected (q model, our item kept on slate; official, SE):
- e36: +0.14 raw -> +0.25 (0.04), halves +0.23/+0.26 (simple +0.21, swap +0.28); realised +0.47 -> +0.56 (0.09). 190/1,938 switched rows off-slate.
- alt_hits: +0.15 (0.05) under every method (always on slate).
- e36 + alt: +0.29 raw -> +0.39 (0.07); realised +0.62 -> +0.71 (0.10).
- ratio a0 b6: +0.13 -> +0.38 (0.12); m 0.15: +0.06 -> +0.27 (0.10); m 0.05: -0.69 -> -0.73. Ratio/m0.15 gains ~2/3 on q for items no team offered (out of distribution) -> bets. Paired: ratio vs e36 +0.13 (0.10); ratio vs e36+alt -0.02 (0.11). No decision flips.

## e36 at the round-1 real start (Jotaro r6): UNINFORMATIVE — 0 of 75,000 rows change (pre-round history has almost no repeat exposures; any m 0.2-3.0 = m 0.1). Round-2 real start early rows: +0.46 (0.16) official; by depth (past clicks > 9 vs <= 9): deep +0.74 (0.20), halves +0.86/+0.62; shallow +0.33 (0.28). Deep users (round 3's case) gain more.

## e36 by miss era (Zoro r6): every real-start switch demotes a round-1-missed item; gain on rows whose promoted item has no misses +0.17 (0.04). Pseudo-round losses = same-round misses (-1.35 of -1.33; -1.55 of -1.55) -> can't occur in round 3. Previous-round-only variant: real start +0.14 = e36; pseudo -0.40/-0.50, stale -0.41 -> remaining downside ~-0.45. Break-even P(real-start behaviour) ~64-75 %.
