# LEVER round 4 (marsellus brief): NO PASS, two box-job candidates

Hand-in 2026-11-04 ~20:55 UTC, against Marsellus's 21:00 deadline (moved up from 21:30).

## Status
- **No column was gated this round, so there is no HANDOFF.** This session's worker restarted before any test ran.
  The fresh container held no data npz, no P5 / B+L22 base files and no `lev3` caches. Rebuilding the round 3
  pipeline and running a conditional gate given SRS10c did not fit in the ~19 minutes left after the restart.
- The two candidates below are written as box jobs, ready to run with `scripts_r8/lev3/f5.py` plus one change each.
  They are deliberately separate from Marsellus's 20:41 creative round (P1 policy-informed taste, P2 exposure-twin
  kNN, P3 policy residual), which other sessions own.
- The bar is Marsellus's 20:21 rule: **VAL-backed only, at least +50e-6 on val given SRS10c / L22**, since d6-only
  pieces transferred about 0 on public.

## Tests
| # | Candidate | Status |
|---|---|---|
| 1 | CHOICE-SRS: SRS segment x group lift estimated only on pre-cut events that hold at least one click | not run; BOX JOB R4-1 |
| 2 | HEAVY-LABEL SRS: SRS lift whose label counts come only from users with at least 13 pre-cut events | not run; BOX JOB R4-2 |

## Why these two
- **CHOICE-SRS.** In `f5.py` the lift `c2 / n2` mixes two things: how often a segment clicks at all (event-level
  click propensity) and which group it picks when it clicks. Event-centring the column (round 3 test 9) already
  showed the event-level part is noise at scoring time, but the estimate still carries it. Restricting the label
  rows to events with at least one click turns the lift into a choice share, which is the quantity AUC within
  slates rewards. It is the same exposure taxonomy, so it must be gated GIVEN SRS10c; it should correlate with SRS10c
  but less than 0.99 if the propensity mix matters.
- **HEAVY-LABEL SRS.** Every SRS gain so far is concentrated in heavy users (d6 21+ +27.9 4/4, val [13,21) +19.5),
  and val 21+ is the weak cell (-3.5). Heavy users' labels are the least noisy measurement of segment taste. Using
  only their labels for the segment x group rate, while still scoring every row, tests whether light users' labels
  dilute the lift. Same caveat: gate GIVEN SRS10c, and kill it if the gain is d6-only.

## BOX JOB R4-1: CHOICE-SRS
- **Change to `scripts_r8/lev3/f5.py`:** before the `c2 / n2 / cs / cg / cb` lines, keep only pre-cut rows whose
  event has at least one click: `m = np.isin(pev, pev[py > 0])` (pev = the pre-cut event id array that `f5.py`
  loads alongside `pi`, `pu`, `py`), then use `pi[m]`, `pu[m]`, `py[m]` in those five lines. Guard with env `CHOICE=1`
  and name the output `f5ch_*`. Labels are still strictly before the cut, so the leak rule holds.
- **Build:** `CHOICE=1 python f5.py {va|d6|ev} 1 20 SEED 1` for seeds 0-9, then
  `bagc.py <dir>/f5ch_h1_k20 10 lev4_SRSch10c`.
- **Gate:** `g2c.py` given SRS10c at 0.022 (val over P5) and on box4's B+L22 halves with SRS10c swapped in.
  Pass = val given SRS10c at least +50e-6 with at least 7/8 folds positive. Also report corr with SRS10c.

## BOX JOB R4-2: HEAVY-LABEL SRS
- **Change to `scripts_r8/lev3/f5.py`:** count each user's pre-cut events (`np.bincount` of user over unique pre-cut
  events), keep label rows with `nev[pu] >= 13` in the same five lines. Env `HEAVYLAB=13`, output `f5hl_*`.
  Segments and centroids are unchanged; only the rate estimate changes.
- **Build and gate:** as R4-1, output `lev4_SRShl10c`. Report the by-activity split with `byact.py` as well.

## Note for the coordinator
- Nothing from this round is in any candidate file. STACK-2 (cb2200b1) and STACK-1 noC2 (a49f39ad) are unaffected.
