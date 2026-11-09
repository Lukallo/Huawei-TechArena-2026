# box4 bomb hunt, batch 1 (2 Nov 2026, 14:02-14:09 UTC): five data-construction checks, all negative

Box4 (96 cores) took the box3 research role at the laptop's request. Each check ran in under 3 minutes on `data/train.npz` /
`data/eval.npz` (scripts below were run from the box4 scratchpad; they are short and are reproduced here as recipes). Item vectors
are box4's own K24 `sphfit_c*_k24_lw.npy` (fam2.sh recipe). Nothing here is a candidate; the point is to close these doors.

## 1. Are there clicks outside the logged impressions? No.
Every unique (user, item, ts) history entry with ts >= 2025-01-20 is a logged train click: 398,460 / 398,460 (train histories) and
363,008 / 363,008 (eval histories). No history entry has ts >= the cutoff (train or eval). 33,562 of 432,022 logged clicks never
appear in a later history (users' last events). So histories add only warm-up clicks; there is no hidden post-cutoff channel.

## 2. Does item attractiveness drift over the week? Not measurably.
Unbiased cross-day covariance of item CTR deviations, sum (c_d - n_d p)(c_e - n_e p) / sum n_d n_e, with the two halves split by
**user** parity (an event-parity split shares users across halves and fakes a decay: 1.00 -> 0.92 -> 0.84 ... 0.67).
User-disjoint ratios to lag 0, lags 0-6 days: 1.00 0.99 0.90 0.85 0.86 0.84 0.96. Noisy, not monotone; at most ~10-15 % of the
item-CTR variance could be time-varying. Catalogue and exposure are static too: all 50,000 items are shown on day 0; impression
shares by popularity quintile are constant to 4 decimals across the 7 days, and eval's candidate mix matches (0.089/0.122/0.157/
0.213/0.420). No cold items in eval or val. Nothing for trend extrapolation or recency weighting (agrees with Q8, round 3).

## 3. Has-click vs delay since the cutoff / gap since the last event: flat.
First events after cutoffs day 1 and day 2 (52k / 51k users): has-click 0.630-0.656 across delay bins 0-6 h ... 120-200 h and
0.627-0.653 across gap-since-last-event bins, no trend; users with no pre-cutoff event 0.642-0.645 (base 0.636-0.638). Eval's
longer delays (median 16.8 h, 90 % 70 h, 99 % 149 h vs val's 72 h cap) are therefore not an extrapolation risk for P(any).

## 4. Context-dependent taste (time bucket, weekday/weekend): none.
(a) Pairs of a user's distinct clicks (1.01 M unique clicks incl. warm-up), cos of sphere-8 vectors at matched gaps: same vs
different time bucket differs by -0.0015..+0.0008 (SE 0.0005-0.0014) in every gap bin: zero. Weekday/weekend deltas are
significant but change sign across bins (-0.005 at 12-24 h, +0.012 at 48-96 h): calendar composition, not taste.
(b) Direct label test, 159,347 clicked events of days 4-6 (Fri-Sun), day-4 item vectors, within-event AUC of the candidate cos
to a history profile: all-history mean 0.8141; same-daytype-only 0.7753 (-0.039), other-daytype-only 0.7907; all + 0.25 x
same-daytype -0.0014 (SE 0.0001), + 0.5 x -0.0040; all + 0.5 x same-time-bucket -0.0044. Every context-weighted profile loses:
the subset profiles are only worse because they hold fewer clicks. No contextual-taste feature is worth building.

## 5. What this leaves
The generator looks static in items, users and context, with history = logged clicks + warm-up clicks; the open levers remain the
estimation ones in round 3/4 (more effective clicks per item/user). Next batch (box4): checks on the slate side that the dead lists
do not cover explicitly (slate-composition effects on the clicked share beyond MNL/IIA, i.e. whether the other 9 candidates change
a candidate's odds beyond their own utilities), and on the click sampler (does the same user re-click the same item within a slate
sequence beyond static replay).

# Batch 2 (14:10-14:22 UTC): slate context (IIA) and re-clicks beyond the visible 20, both negative
Harness: r6_rg pool rank-probit blend on its 479,090 val rows (47,909 day-4 first events, 30,145 clicked; within-AUC 0.8052 as
in round 3), conditional logit (11-way softmax over the 10 rows of clicked events) on the pool score plus one covariate; LR =
likelihood-ratio statistic vs the pool alone.
- **Similarity crowding** (day-4 K24 sphere-8 vectors): a candidate's max cos to its 9 slate-mates, mean cos, count with cos > 0.8.
  beta -0.013 / -0.027 / -0.018 (z-scored), LR 3.1 / 13.3 / 5.6, all three together LR 17.8; best within-AUC 0.8054 (+0.0002).
  The generator is plain MNL in the slate; the pool's event aggregates carry what little there is. Dead.
- **Re-clicks beyond the 20-click window**: each user's full pre-cutoff click set rebuilt from all train histories + logged clicks.
  Candidates that were clicked before but are no longer in the event's visible history: 0.03 % of candidates (CTR 0.236; visible
  repeats 2.5 %, CTR 0.299; fresh 0.057). Even perfect scoring of that 0.03 % is < +0.0001 global. Dead.
box4 now returns to executing (QUEUE J17a).
