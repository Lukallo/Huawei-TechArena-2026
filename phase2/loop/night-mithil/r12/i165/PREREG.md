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
