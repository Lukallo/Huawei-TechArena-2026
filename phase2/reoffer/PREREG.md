# Pre-registration: issue #90, re-offer the user's own past click (rank-controlled)

Written 14 Nov 2026 by Adarsh's Claude executor, **before** any 8 Jan (day 3) outcome was computed by this run.
Caveat stated up front: the discovery probe (`h1_reclick.py`) already looked at day 3 in aggregate (the "day3 b"
replication line in issue #90). This run's day-3 test is held out from *this* fit, not from human eyes.

## Data and definitions
- `data/round-1/phase-2-round-1-input/feedback_long.parquet`. T0 = 1736121600 (6 Jan 00:00 UTC).
  Fit period = timestamp < T0 + 2 d (6–7 Jan). Test period = T0 + 2 d <= timestamp < T0 + 3 d (8 Jan).
- Slates: 3 items (a few 1–2 item slates; slates with < 2 items are dropped). Every slate has 0 or 1 click.
- **User rank** of an event = number of events of that user strictly before it (all days, timestamps then event_id).
  Rank bins: 0–1, 2–4, 5–9, 10–19, 20+.
- **Re-click flag rc**: the user clicked this item in a strictly earlier event. **Skip flag sk**: the item was shown
  to the user in a strictly earlier event and never clicked there. Flags use all strictly earlier events (in the test,
  that includes earlier 8 Jan events: an online feature, no label of the scored event is used).
- **Item CTR** (smoothed, prior strength 20 toward the period mean):
  - A1 fit: computed on the fit period, leave-one-impression-out.
  - A2 test: computed on the fit period only (frozen); items unseen in the fit period get the prior mean.

## A1. Rank-controlled multiplier (fit period, clicked slates only)
Conditional logit: u = b·logCTR + Σ_bin c_bin·1[bin]·logCTR + d·rc + e·sk (bin 0–1 is the reference; rank-bin main
effects are constant within a slate and cancel). M = exp(d), skip multiplier S = exp(e). SE: user bootstrap, 200
reps. Also reported: the same fit without the c_bin terms (shows how much of the raw M ≈ 3 was rank).

## A2. Held-out test (8 Jan clicked slates), M, S, b, c frozen from A1
- Baseline score: u0 = (b + c_bin)·logCTR (rank-aware item score; within a slate it ranks like CTR).
- Treatment: u1 = u0 + d·rc + e·sk.
- slate_acc = mean over clicked slates of [argmax item is the clicked one], ties split evenly.
- **Primary subset ("repeat slates")**: clicked test slates containing at least one item with rc = 1 or sk = 1.
  Secondary: slates with rc = 1 on some item; slates with sk only.
- **Bars (all must hold):** gain on repeat slates >= +0.15 AND >= 2 SE (user bootstrap, 2000 reps, paired);
  overall gain on all clicked test slates >= 0 (point estimate).
- **Control:** permute user ids across events (one permutation, seed 1, whole data), recompute ranks and flags,
  apply the frozen model on day 3. Pass condition: control gain on its repeat slates within 2 SE of 0 (or below).
- n is reported; it is small.

## A3. Gap
M by hours since the user's last exposure to the item (bins 0–6, 6–24, 24–48, 48+ h), all 3 days, with d estimated
per bin in the rank-controlled model (b, c re-fitted jointly). Descriptive only; x_pred gaps are 1–5 days.

## A4. Lane A behaviour (descriptive)
Share of venue-v2 offers on round-1 x_pred that are an own past click (on all feedback), and share of x_pred rows
with >= 1 own past click valid at the row time. Full run, or 10 % user sample if too slow.

## A5. Decision simulation
`h1_sim2.py` pooled-slate MNL, 14 rivals, same 5 rival assumptions, 8,000 x_pred rows, user bootstrap. Listener
weight = CTR^s · M^rc · S^sk, with s = b + c_20+ (the slope at rank 20+, where warm x_pred users are) and M, S from
A1; the policy re-offers the best valid past click when M·CTR(past)^s > CTR(top)^s, else the top-CTR valid item.
Run at the A1 point estimate and at d − 1 SE. Also against lane A's actual offers if A4 produced them.

## Verdict
PASS only if A2 passes all its bars AND A5 at M − 1 SE gives gain > 0 under >= 3 of 5 rival assumptions.
Otherwise DEAD; or WAIT-FOR-ROUND-1-FEEDBACK if A2 passes and the only failure is the gap (A5 depends on M at
1–5 day gaps that the data cannot measure).
