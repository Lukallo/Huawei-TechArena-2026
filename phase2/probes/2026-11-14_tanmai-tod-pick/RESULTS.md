# Results: time-of-day tie-break for the re-offer pick (PREREG.md, committed 14c2336d before the run)

**Verdict: DEAD.** Time of day doesn't help pick the winning past click. Keep mode 2 (and mode 3 stays Adarsh's
optional add-on on #123).

Anchor: mode 2 hit rate over all clicked rows 0.5082 (12 Jan) / 0.5203 (13 Jan), matching run 8's round-2
simulation (~0.51–0.52). Rows with ≥1 valid past click: 6,061 / 6,060. Differences vs mode 2, user bootstrap 1,000.

| policy | 12 Jan d vs M2 | 13 Jan d vs M2 | picks differ | bar |
|---|---|---|---|---|
| T1 tie → nearest time of day | −0.0036 ± 0.0031 (z −1.2) | −0.0043 ± 0.0035 (z −1.2) | 5–6 % | FAIL |
| T2 time-of-day-weighted count | −0.0396 ± 0.0049 (z −8.0) | −0.0307 ± 0.0051 (z −6.0) | 13–14 % | FAIL |
| T1, hours shuffled (control) | −0.0049 ± 0.0030 | −0.0087 ± 0.0036 | | |
| T2, hours shuffled (control) | −0.0414 ± 0.0046 | −0.0439 ± 0.0054 | | |

## Read
- Real and shuffled hours score the same, so time of day carries no item-choice signal for the re-offer pick.
  (Label-free: same-item repeats share a time of day only 1 pt more often than chance, +0.0101 ± 0.0026.)
- T2 loses because it dilutes the click count, which is what predicts the winner.
- Small side signal for "time = recency": breaking mode-2 ties by most recent beats a random tie-break by ~0.005,
  and the same-item rate between a user's clicks falls from 0.21 (1 day apart) to 0.07 (5+ days), confounded by
  which items were re-shown. Consistent with Adarsh's optional mode 3 (decayed count, +0.57 ± 0.21 on #123), not a
  new lever.

Raw output: `run_out.txt`. Script: `tod_pick.py`.
