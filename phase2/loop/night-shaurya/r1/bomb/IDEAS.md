# Bomb finder r1 (night-shaurya): structural decisions on warm rows. Verdict: NO BOMB (all variants negative)

Scorer: `r0/analyst/score_warm.py` (round-2 labels, missdecay baseline reproduced: select LB 50.786, 18,521 rows).
Split: days 1-3 only (nothing came near +2.0, so days 4-5 were not opened). SE = user bootstrap, 1,000.
Scripts: `probe1.py` (diag, H1 position/session, H2 rotation; output `probe1_out.txt`), `probe2.py` (H-A recency
regime; output `probe2_out.txt`). 12 variants in total.

## Leak argument
Every pick uses only: the pre-round history (frozen before round start), the row's timestamp (validity), and the
user's other x_pred timestamps (row position k = rank of the row among the user's 15 x_pred rows; session = 30-min gap
between x_pred rows). These are all known at x_pred time. Labels enter only the scorer and the `diag` description,
never a pick.

## Diagnostic (descriptive, days 1-3, uses labels; NOT a rule)
- missdecay top-1 hit by row position k = 1 / 2 / 3-4 / 5-8 / 9-15: 49.0 / 51.9 / 51.8 / 50.5 / 50.8. The top-2 item
  hits 18-21 %, the last-clicked item 39-43 %. **Position in the round carries no signal** for the pick.
- Winner persistence inside the round: P(winner = the user's previous clicked row's winner) = **59.1 %** vs 50.6 %
  for missdecay's top-1. A per-user constant choice between top-1 and top-2 (leaky oracle) reaches **61.45 vs 50.79**.
  So the structural headroom is "which favourite is THIS round's favourite for this user" (+10.7, leaky ceiling). But it
  is revealed only by in-round outcomes (one submission per round, so we never see them), and the pre-round-history
  proxies below fail.

## H1 (ranked 1 before testing): time of row within the round / first session -> most recent valid click. DEAD
| variant | differ % | on-slate | dLB ± SE | h2h (n) |
|---|---|---|---|---|
| k <= 1 | 5.1 | 97.7 | -1.63 ± 0.12 | -22.8 ± 3.0 (566) |
| k <= 2 | 9.7 | 96.0 | -2.87 ± 0.19 | -18.6 ± 2.5 (1081) |
| k <= 3 | 13.8 | 94.6 | -3.99 ± 0.24 | -16.8 ± 2.2 (1568) |
| first session | 5.4 | 97.6 | -1.71 ± 0.12 | -22.3 ± 3.0 (600) |
New vs research2 idea 4 (3-h last-click override for one-click items): applied to all warm users by row position. The
head-to-head is strongly negative too, so this is not just the off-slate tax.

## H2: per-user rotation (portfolio) between missdecay's top-2 across the user's 15 rows. DEAD
What's new vs hitrot (luka/r3 hitrot, research2 idea 1): that rotates NEVER-clicked hits on new/one-click users; this
rotates the user's own top-2 past clicks when their scores are close (ratio >= rho), every 2nd or 3rd row by k, to
hedge the 52-54 % repeat noise.
| variant | differ % | on-slate | dLB ± SE | h2h (n) |
|---|---|---|---|---|
| every 2nd, rho 0.9 | 12.8 | 96.7 | -1.59 ± 0.27 | -3.9 ± 2.5 (1784) |
| every 2nd, rho 0.7 | 18.8 | 95.7 | -2.08 ± 0.33 | -2.6 ± 2.1 (2714) |
| every 2nd, rho 0.5 | 26.7 | 93.7 | -3.44 ± 0.40 | -2.2 ± 1.8 (3781) |
| every 3rd, rho 0.7 | 11.6 | 97.4 | -1.14 ± 0.24 | -1.4 ± 2.4 (1689) |
Why it must fail: with no in-round feedback, rows are a fixed choice distribution, so the expected score is maximised
by argmax on every row. Rotation spreads the bet and only lowers the mean (the score rewards the mean, not variance).

## H-A (follow-up to the 59 % persistence): "round regime" = missdecay on time-decayed clicks/displays. DEAD
Half-life 2 / 4 / 8 / 16 d (counted back from the round start; the exposure counter stays raw):
dLB -1.67 ± 0.34 / -0.84 ± 0.27 / -0.25 ± 0.21 / -0.09 ± 0.15; h2h -4.1 / -6.5 / -3.8 / -2.5 (all <= 0).
The round-2 favourite is not "the latest round's favourite": recency re-weighting loses on round 2 too (it agrees with
the papers agent's TIFU-KNN / pure recency rejections, which were decided on the emulation; now also on round 2).

## For the orchestrator
- Nothing at the bomb bar or the probe bar. Row position, sessions, rotation and recency regimes: add to DEAD.md.
- The only big structural headroom found (+10.7, leaky) needs in-round outcomes, which a single-submission round does
  not give. Not reachable with pre-round features tried here; any future attempt must predict the round's favourite
  from pre-round data and beat missdecay's head-to-head first.
