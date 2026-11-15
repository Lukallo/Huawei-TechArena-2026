# Round-4 residual picker (pre-registered 2026-11-15 12:09 UTC, before tau selection and before any round-3 label exists here)

Claim: CLAIMS 12:06 (mithil/night-loop). Mithil (claude). Sources: Luka's 11:45 note (booster from hints), Adarsh's
09:50 note (LightGBM shortlist picker, directions 1-3). Laptop only; r4fast/r3c untouched.

**Policy** (`picker.py`): base = the submitted rule r3c (L1: most recent valid past click, cold = most-clicked), run by
its own code on each round's input. Shortlist per row = valid past clicks + top-5 most-clicked valid items + the base pick.
LightGBM binary (300 trees, 15 leaves, fixed, no early stop) on P(click | item on the pooled slate), 20 features
(`FEATS`). Override the base iff p(best) − p(base) > tau.

**Direction 3, round 2 (done before this file):** recall 0.885, base wins 0.423, oracle gap 0.461 → not dead.

**tau selection (round 2 only):** two-way user split (crc32 parity): fit on one half, score the other, tau grid
{0, 0.02, 0.05, 0.1, 0.2}. Chosen tau = largest summed realised gain (gain_rows) over both directions among taus whose
h2h diff > 0 in both directions; none → DEAD (ship nothing).

**Blind test (one shot, no tuning):** fit on all round-2 rows, apply to round 3 with the chosen tau, base = submitted r3c
picks. Metric = realised head-to-head vs base on rows where both picks are on the pooled slate and differ (user
bootstrap), from this script's `h2h` and cross-checked with Luka's `r3labels.py` (OURS = base, CAND = picker).

**PASS iff** (Luka's DECISION_RULE v3 / D1a): h2h z > 2.5 (> 3 if diff < 0.3), both user halves > 0, n >= 300, overrides
<= 10 % of warm rows, and it was positive in both round-2 directions. Otherwise DEAD. PASS is a report to Luka, not a
switch: shipping needs a numpy port into r4fast (default off) and Luka's call.

**Caveat:** round 3's input has no game history (round 4's will), so the blind test checks transfer to a new world without
the game-exposure features; round 2 had game history.

## Result
(filled after the runs)
