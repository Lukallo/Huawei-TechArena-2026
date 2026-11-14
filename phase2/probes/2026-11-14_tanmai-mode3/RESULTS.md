# Results: independent check of #123 mode 3 / PR #126 tie_decay vs mode 2 (PREREG.md, committed before the run)

**Verdict: PASS for both.** tie_decay (count first, tie → decayed count) +0.0054 ± 0.0021 (z 2.6) and full mode 3
+0.0057 ± 0.0021 (z 2.7), positive on both days. Independent code reproduces Adarsh's #123 numbers (+0.53 ± 0.20 /
+0.57 ± 0.21 score points). Recommendation: switch **tie_decay** on (smaller change: it only alters mode-2 ties).

Anchor: mode-2 hit 0.5113 (12 Jan) / 0.5223 (13 Jan), identical to the tod-pick probe and matching run 8's sim.
12,121 rows with a valid past click. Paired differences vs M2, user bootstrap 1,000. Decay 0.95, no tuning.

| policy | 12 Jan | 13 Jan | pooled | picks differ | bar |
|---|---|---|---|---|---|
| TD tie_decay | +0.0063 ± 0.0025 | +0.0045 ± 0.0028 | **+0.0054 ± 0.0021 (z 2.6)** | 4.4 % | PASS |
| M3 full mode 3 | +0.0069 ± 0.0025 | +0.0045 ± 0.0028 | **+0.0057 ± 0.0021 (z 2.7)** | 4.8 % | PASS |
| control: M2 random tie | −0.0045 ± 0.0031 | −0.0107 ± 0.0036 | −0.0076 ± 0.0025 | 11.4 % | (tie-breaks matter) |

Diagnostics (not part of the bar):
- Head-to-head where picks differ and both are on the slate: TD 0.377 vs M2 0.301 (n = 366); M3 0.381 vs M2 0.298
  (n = 396). The gain isn't only "picks rivals offer".
- Where picks differ, TD's pick is on the slate 93 % vs M2's 73 % (M3 92 % vs 74 %), so part of the lower-bound gain
  is on-slate. In round 2 rivals have the pooled feedback, so on-slate rates will shift (Adarsh's caveat on #123).

## Limits
- Same data as Adarsh's run 8 (round-1 pooled labels), different code and splits: a replication of the computation,
  not new evidence.
- With mode 4 (best response to the predicted slate, luka/r1-final fc63d05) on, tie_decay only affects rows where
  mode 4 falls back to mode 2.

Raw output: `run_out.txt`. Script: `mode3_check.py`.
