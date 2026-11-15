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

## Amendment 1 (2026-11-15 12:10 UTC, after the round-2 selection run, before any round-3 label exists here)
The tau rule above picks tau = 0 (largest summed gain), but tau 0 overrides 43-52 % of rows and so can never meet the PASS
cap (<= 10 % of warm rows): the rule contradicted the bar. Fixed: tau is chosen among taus whose override share is <= 10 %
in both directions, by the same summed-gain rule -> **tau = 0.2** (overrides 5.56 % / 2.53 %; h2h +0.173 (0.030) /
+0.273 (0.041), n 1,089 / 439). Everything else unchanged. Round-2 output: `select_r2.out`.

## Result (2026-11-15 12:14 UTC; before the round-3 labels)
Fit on all round 2, applied to round 3 at tau 0.2 (base = submitted r3c picks): **43 overrides of 400,000 rows (0.01 %)**.
The PASS bar needs n >= 300 h2h rows, and the h2h n can be at most 43, so **DEAD by the pre-registered rule, whatever the
labels say.** No label was used.

Why (feature ranges, round 2 vs round 3, median / p90): item clicks 281 / 4,107 vs 64 / 69 (round 3's logging is
near-uniform); user events 35 vs 100; events since the click 17 / 34 vs 93 / 100; unclicked shows since the click
1 / 14 vs 0 / 0 (round-3 users are never re-shown an item). The model learned round-2 ranges that round 3 doesn't have.
For the record (not a decision): tau 0 / 0.05 / 0.1 would override 44 % / 18 % / 3 % of round-3 rows.

Lesson for round 4: a picker trained on round 2 (old world) does not transfer; one for round 4 would have to be trained
on round-3 labels (cut replays, as in Luka's go13), with scale-free features (ranks / shares, not raw counts).
