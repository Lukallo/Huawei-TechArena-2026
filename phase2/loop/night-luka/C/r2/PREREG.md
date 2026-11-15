# PREREG: day-0-only aggressive warm rule (area C round 2). Written 15 Nov 00:00 before any hybrid was scored.

## What we already saw (motivation, post hoc, round 2 full data)
In the per-day diffs vs ref, aggressive warm knobs (k4, k6, m0.2_*, m0.3_d0.1) gain +1.3 to +1.9 on day 0 and decline to
-0.2 to -1.4 by day 4. The hybrids below were therefore suggested by the same data. That is why select and confirm are split by user.

## Hybrid definition
T0 = min x_pred timestamp of the round (round 2: 1736812807, which is midnight +7 s; the feedback ends 8 s before it).
Hybrid(C, X): for a row with timestamp < T0 + X hours, use config C's pick, otherwise ref's pick (ref = r3 missdecay m0.1 d0.1).
Built from the existing round-2 p_*.csv (r4dry/, sweep_r2/). No code is run.

## Variant family (18), counted
C in {k4, k6, miss_m0.2_d0.1, miss_m0.2_d0.05, miss_m0.2_d0.2, miss_m0.3_d0.1} (6) x X in {12, 24, 36} h (3) = 18.
Bonferroni z for 18 at 5 % one-sided is about 2.77 (reported, not the bar, because confirmation is on held-out users).

## Procedure
1. SELECT on md5 user half 0 (md5(user_id) % 2 == 0, same as score_round.py): the hybrid with the largest diff vs ref.
2. CONFIRM on half 1, for that one hybrid only. PASS needs all of:
   a. diff vs ref >= +0.2 realised, at >= 2 SE (user-cluster SE on half 1),
   b. diff vs ref is positive in BOTH halves of the confirm users (sub-split md5(user_id) % 4 in {1} vs {3}),
   c. shuffled control: on half 1, replace "row time < T0+X" with a random row set of the same size (same users' rows
      permuted across the whole half, 500 permutations). The timed hybrid's diff must exceed the control's 97.5th percentile.
      This tests that timing, not just "use C on some fraction of rows", carries the gain.
   d. (reported, not required) the hybrid vs C-everywhere on half 1, and vs the reverse window (C only at rows >= T4+... i.e. the last X h).
3. Also reported, not part of the bar: the reverse direction (select on half 1, confirm on half 0) and the full-round table.
4. Discount: if PASS, the estimate used for planning is the CONFIRM diff (half 1), shrunk by half for the round-to-round transfer
   (C's own full-round gain only partly transferred across days in round 2).

## Mechanism (descriptive, no bar)
On rows where C and ref pick differently: gain by hour since T0 (6-h bins), and gain on day 0 split by the user's pre-cutoff gap
(T0 - user's last feedback event: < 1 day, 1-3 days, > 3 days). Also: slate size on day 0 vs later (label events),
the share of these rows with C's pick and ref's pick on the slate, and the clicked item's share = "user's most recent past click".
- Fatigue/state hypothesis: the gain depends on time since the user's last event (gap + hours since T0), not on the round clock.
- Slate hypothesis: day 0 slates differ (size, rival offers), and the gain comes with on-slate changes.
