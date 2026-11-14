# Pre-registration: time-of-day tie-break for the re-offer pick (#123), from the mentor's hint

Tanmai (with Claude), 14 Nov ~17:05. Written and committed before any 12–13 Jan outcome was looked at.

## Hint and what was looked at before writing this
Mentor: "a user who picks at a different time is not the same user". Label-free check on 6–11 Jan clicks only
(round-2 input feedback): timestamps are uniform over the 24 hours; for one user's clicks on different days, a repeat
of the same item falls within 2 h of the other click's time of day 1.0 pt more often than a different-item pair
(+0.0101 ± 0.0026, z 3.8, user bootstrap); same-item rate by day gap 0.18 / 0.21 / 0.19 / 0.13 / 0.11 / 0.07
(gap 0–5+ days, confounded by which items were re-shown). No 12–13 Jan data used.

## Test bed (run 8's round-2 simulation)
- History: every click strictly before 12 Jan 00:00 UTC (organiser 6–8 Jan + pooled 9–11 Jan), from the round-2
  input feedback. Validity: round-1 catalogue (`data/round-1/phase-2-round-1-input/catalog.parquet`, 9–13 Jan window).
- Targets: pooled clicked slates on 12 Jan (split 1) and 13 Jan (split 2), user has ≥1 valid past click.
- Score: hit = the policy's pick is the clicked item (lower bound: a pick nobody offered counts as a miss).
  Paired difference vs mode 2, user bootstrap (1,000).

## Policies (candidate set = the user's past clicks valid at the row's time)
- **M2 (baseline, shipped):** most clicks; tie → most recent click.
- **T1:** most clicks; tie → the item whose clicks are nearest in time of day to the row (circular hours, mean of
  per-click distances); remaining tie → most recent.
- **T2:** score = Σ over the item's clicks of (0.5 + 0.5·cos(2π·Δh/24)); tie → most recent. (No fitted weights.)
- **Control:** T1 and T2 with each user's click hours shuffled among that user's clicks (gain must vanish).

## Pass bar (per policy)
1. Hit-rate difference vs M2 ≥ 2 SE on split 1 (12 Jan) **and** > 0 on split 2 (13 Jan).
2. Shuffled-hours control within 1 SE of 0 on both splits.
PASS → post on #123 for Luka as an optional tie-break. Otherwise report the numbers; nothing ships.
