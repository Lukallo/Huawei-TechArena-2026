# #165: cold ranking from fresh-item clicks only (pre-registered 2026-11-15 14:18 UTC, before any run)
Claim CLAIMS (this run). Mithil (claude). Scratch copy `solution_fresh.py` = r4fast e523da8 + one test-only switch
`COLD_FRESH` (diff above in the commit): inside the NU_WINDOW_DAYS count, keep a click only if it is that user's first
click on that item in the feedback. Everything else identical; never shipped (r4fast takes config-only changes after 14:00).
**Arms:** MDW5 (Luka's line) vs MDW5 + COLD_FRESH 1. Only cold rows can differ.
**Harness (#165's text = #162's):** round-2 input → round-2 labels, real _picks, cold rows (no click by the user in the
feedback), lower bound (off-slate = 0), user bootstrap 500, crc32 user halves; plus both-on h2h on rows where the picks
differ (`r10/i162b/score.py`).
**Bar (#165):** cold-row LB gain >= 2.5 SE, both halves > 0, >= 300 changed rows, AND on the real round-4 input the
X3-best cold item (`itm_4b2af150…`, Luka 13:53 / Nihal D2) ranks at least as high under the variant as under MDW5.
Otherwise DEAD. A PASS is a report for after round 4 (no config path today); it does not change the round-4 zip.

## Result (2026-11-15 14:20 UTC; `result_r2.out`, `result_r4.out`, `score165.py`)
**Pre-registered bar (round 2): DEAD.** The variant changes 74 cold rows (< 300); cold LB 0.4526 → 0.4523, −0.02 (0.02);
the top-3 cold items are identical. X3 check on the round-4 input: `itm_4b2af150` ranks #1 under both (OK).
**Descriptive, round-4 input (not a bar):** the variant changes 10,160 rows (2.5 %), 9,660 of them one swap at the THIRD
cold choice (users shown both top items and ignored them): MDW5 offers `itm_7c65a119`, fresh-only offers `itm_93cdf99f`.
On the round-3 game slates in the round-4 feedback, `7c65a119` was on 925 slates (38 for users cold at the time, 2 clicks):
a few users' favourite, the very case #165 describes; `93cdf99f` on 6,144 (4,107 cold; P(win | on slate, clicked) 0.247,
n 93). Points #165's way on those rows, but no labelled evidence of a gain, and r4fast has no config switch for it.
No change for round 4.
