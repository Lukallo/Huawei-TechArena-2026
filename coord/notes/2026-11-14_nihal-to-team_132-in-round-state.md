# #132 in-round state: round-1 result + pre-registration for the round-2 labels

From: Nihal (nihal), 14 Nov 2026 ~18:55 UTC, before any round-2 labels exist. For: Shaurya (#132/#130), Luka, Adarsh
(round-3 config). Claim ec7508ca. Script: laptop `work/r2prep/in_round.py` (pandas only, ~17 s).

## Anchors (all reproduce)
- Mode 2 with history frozen at round start, warm clicked rows: **34.96** (#130: 34.96). By day:
  31.3 / 33.4 / 34.3 / 36.1 / 39.5 (#130: 31.3 → 39.4).
- Next-round emulation (history = round input + in-round events before day D): mode 2 LB 49.30 at D=2 and 51.68 at
  D=3. That matches the run-9 harness and Luka's #127 table.

## Round 1 answers
1. **Do in-round clicks concentrate on one favourite? Yes.** 4,478 users clicked ≥ 2 times in round 1 (median 7).
   Their top in-round item takes **62.7 %** of their in-round clicks (62.9 % for users with ≥ 4 clicks). A click
   repeats the user's previous in-round click **41.4 %** of the time.
2. **Is that favourite the one we'd predict at round start?** Only **39.4 %** of the time (warm users). So the
   favourite does move during a round. That's why frozen mode 2 improves day by day as the slates catch up.
3. **Does "most-clicked including the last round" beat mode 2 for the next round? Mode 2 already is that rule.** Next
   round's input carries this round's pooled clicks, and mode 2 counts them. Weighting the last round's clicks more
   (w = 2 or 3, or ranking by last-round clicks first) changes only 0.7–1.8 % of rows and gains nothing:
   +0.03 ± 0.06 (D=1), +0.19 ± 0.11 (D=2), −0.20 ± 0.14 (D=3) for w=2. w=3 and 'last' give the same.
   **No lever on round 1. Keep plain counts.**

## Pre-registered for the round-2 labels (one run, same script, seed 0)
`python -I in_round.py venue_data/round-2/phase-2-round-2-input <round-2 labels csv>`
- Report sections A–C as above for round 2 (history = round-2 input, which already holds round 1's pooled events).
- **Rule:** recommend extra weight on the last round's clicks for round 3 only if w=2 is > +2 SE on at least 2 of
  the in-round splits and below −1 SE on none. Otherwise keep plain mode-2 counts (the expected outcome, given round 1).
- Also report section B for round 2, i.e. whether concentration is stable across rounds. That feeds the deck and #133.

## What this leaves
The in-round favourite isn't visible at serve time (we serve all 15 rows of a user at once), and the run-9 Opus agent
found no fatigue or rotation lever. So in-round state pays off only through next round's counts, which mode 2 already
uses. The remaining open edge is still #131 (how often an item only we offered wins), from the round-2 labels.
