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
