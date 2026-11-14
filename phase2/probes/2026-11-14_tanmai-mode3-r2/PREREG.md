# Pre-registration: tie_decay / mode 3 vs mode 2 on the real round-2 labels (Luka's request on PR #126)

Tanmai (with Claude), 14 Nov ~18:55. Written and committed **before the round-2 labels were released**.
Same policies and code as `phase2/probes/2026-11-14_tanmai-mode3` (round-2 sim on round-1 labels: TD +0.0054 ± 0.0021,
M3 +0.0057 ± 0.0021), now on round 2's real pooled slates.

## Data
- History: the round-2 input feedback (all events before the round-2 window, 14 Jan 00:00 UTC; includes the
  round-1 pooled slates), exactly what the round-2 submission saw. Validity: the round-2 catalogue.
- Targets: the round-2 labels file, rows with timestamp in the round-2 window (`round_config.json` window), one
  event = one pooled slate; clicked slates where the user has ≥1 valid past click.
- Hit = the policy's pick is the clicked item (lower bound: a pick nobody offered counts as a miss).

## Policies (unchanged; decay 0.95, no tuning)
M2 (most clicks, tie → most recent) · TD (tie_decay: most clicks, tie → decayed count, then most recent) · M3 (decayed
count, tie → most recent) · control: M2 with a random tie-break.

## Pass bar (per policy)
1. Pooled over the whole round-2 window: difference vs M2 ≥ 2 SE (1,000-draw user bootstrap).
2. Positive point estimate on at least 4 of the 5 window days.
Diagnostic only: head-to-head where picks differ and both are on the slate.

## Caveat written in advance
Round 2 shipped mode 4, whose default inside bestresp is "most clicked, tie most recent" (= M2) and which ignores
solution.py's tie_decay. So this measures the rule, i.e. what porting tie_decay into bestresp's default (PR #145)
would do on round-2 rows where mode 4 kept its default, not what we scored.
