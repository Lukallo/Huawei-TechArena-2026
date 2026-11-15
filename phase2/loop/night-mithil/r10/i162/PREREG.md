# #162: can round-3 cut replays (Luka's D1a) detect MDE vs L1? (pre-registered 2026-11-15 12:28 UTC, before the runs)
Claim CLAIMS 12:28. Mithil (claude). No config change; laptop only.
**Question.** #162 says the round-3-label cut h2h can only tie (round-3 users have no game history). Luka's make_cut.py
does add in-round game events before the cut (on round-2 cuts, 81-95 % of x_pred rows' users have such a click). What is
missing on round 3 is a PREVIOUS round's game. Emulation: round-2 input with round 1's game events (ts >= 1736380800)
removed = logging + in-round game only (the round-3 cut shape); Luka's make_cut cuts d = 1, 2, 3; r4fast with Luka's
L1 and MDE configs; h2h MDE − L1 on rows where both picks are on the pooled slate and differ (user bootstrap 500).
Also the same on the full round-2 cuts (with round-1 game) for comparison.
**Reading (fixed now):** if the no-prior-game cuts give MDE − L1 z >= 2 on >= 2 of 3 cuts with no cut z <= -1, then D1a
on round-3 cuts CAN see the effect: use it as planned. If they tie (|z| < 2 on >= 2 cuts) while the full cuts don't,
#162 is right: D1a on round 3 can't decide and the prior (round-2 analogue, #162) should. Anything else: report as is.

## Result (2026-11-15 12:29 UTC; `result.out`, `h2h.py`)
| round-2 cuts | MDE − L1 both-on h2h (D1a's measure) | MDE − L1 lower bound (off-slate = 0) |
|---|---|---|
| no round-1 game (round-3 shape) d1 / d2 / d3 | +13.0 (3.4) z 3.8 n 1,813 / +18.1 (2.8) z 6.4 n 2,242 / +9.8 (3.1) z 3.2 n 1,731 | −2.23 (0.34) / −0.54 (0.42) / −1.58 (0.48) |
| full (with round-1 game) d1 / d2 / d3 | +13.6 (2.3) z 5.9 / +16.8 (2.4) z 6.9 / +10.9 (2.6) z 4.2 | +2.86 / +2.55 / +1.22 |

**Reading (as fixed above): D1a on round-3 cuts CAN see MDE vs L1** (z >= 3.2 on all 3 cuts, none negative). The cut adds
the earlier in-round game days to history, which is enough. #162's direction (ship MDE) is backed; its "don't let round-3
labels pick the warm rule" is not needed for the cut h2h. Caveat: the lower bound goes NEGATIVE without prior game (the
round-2 field had round-1 history, so MDE's picks were off-slate more often) — another reason to read D1a's both-on h2h,
never a lower-bound share, at 13:20.
