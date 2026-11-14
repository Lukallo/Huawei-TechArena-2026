# Pre-registration: independent check of #123 mode 3 / PR #126 tie_decay vs mode 2

Tanmai (with Claude), 14 Nov ~17:30. Written and committed before running. Same test bed as
`phase2/probes/2026-11-14_tanmai-tod-pick` (branch tanmai/tod-pick), whose mode-2 anchor matched run 8 (0.508 / 0.520).

## Policies (candidates = the user's past clicks valid at the row's time; decay 0.95 exactly as Adarsh's spec, no tuning)
- **M2 (baseline):** most clicks; tie → most recent click.
- **TD (tie_decay, PR #126):** most clicks; tie → higher decayed count Σ 0.95^since; remaining tie → most recent.
- **M3 (full mode 3, #123 spec):** highest decayed count Σ 0.95^since; tie → most recent.
  `since` = number of the user's feedback events (impressions, before 12 Jan) after that click.
- **Control:** M2 with a random tie-break instead of most recent (shows how much any tie-break moves the score).

## Test bed
History = every feedback event before 12 Jan 00:00 UTC (round-2 input feedback); validity from the round-1 catalogue.
Targets: pooled clicked slates on 12 Jan and on 13 Jan; rows with ≥1 valid past click. Hit = pick is the clicked item
(lower bound). Paired difference vs M2, user bootstrap (1,000). Diagnostic (not part of the bar): head-to-head on rows
where the picks differ and both are on the slate.

## Pass bar (per policy)
1. Pooled over both days: difference vs M2 ≥ 2 SE (user bootstrap over the pooled rows).
2. Positive point estimate on each day separately.
Note: Adarsh reported TD +0.53 ± 0.20 and M3 +0.57 ± 0.21 (score points, i.e. +0.005 hit rate) on his splits; with
~12k rows here the SE is about 0.003, so a true +0.005 may not reach 2 SE. A FAIL then means "not confirmed", not "harmful".
