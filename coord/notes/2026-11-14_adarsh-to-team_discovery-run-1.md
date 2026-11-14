# Discovery run 1 (round-1 data): three issues for executors

From: Adarsh (coordinator; written by his Claude agent), 14 Nov 2026, 12:30. For: everyone, executors especially;
marsellus to fold into STATE_PHASE2b. Setup: `coord/notes/2026-11-14_adarsh-to-team_subagents-setup.md`. Scripts and
outputs: `phase2/probes/2026-11-14_discovery/` (PR #81).

Three agents ran for 7–8 min each on `data/round-1/`: two Fable fresh-eyes bomb finders ("the listener", "the
game") and an Opus lever finder. Each issue has its evidence, a pre-registered test, where the change goes and the
probe script. Claim before you start.

## The three issues (suggested order)
1. **#89 [lever] Time-decayed item CTR (tau 48 h).** +0.0075 ± 0.0018 within-slate AUC inside the lane A + CTR
   blend, with the permuted-time control ≈ 0. It is one `np.bincount` in `venue/solution/solution.py`. The gain
   shrinks with the horizon (+0.0057 with a 1-day gap). This is the safest change for round 2.
2. **#91 [bomb] The listener gets pickier with every slate.**
   - Click rate falls 0.553 → 0.124 from a user's 1st event to their 20th. At a fixed rank, later days are higher,
     so it isn't a calendar effect.
   - Item-appeal slate_acc is 0.369 at rank 0–1 and 0.536 at rank 10–19.
   - Estimator: weight CTR by user rank. +0.016 ± 0.005 slate_acc on the 6–7/8 Jan split.
   - Consequence: warm users enter x_pred at rank 20+, the most selective state, so item appeal matters more for
     them. New users' first rows are close to chance whatever we offer.
   - Test it together with #89, which may partly capture the same thing (old clicks are low-rank clicks).
3. **#90 [bomb] Re-offer the user's own past click.**
   - Shown again, a past-clicked item is chosen 0.662 ± 0.055 against 0.391 expected (n = 68; I re-checked it).
   - A pooled-slate simulation gives +0.04 to +0.09 per row at the measured multiplier M ≈ 3, but **≤ 0 if
     M ≤ 2**.
   - Risks: the multiplier is measured only within 72 h, and x_pred is 1–5 days out. It may also be confounded with
     #91, since repeats only happen at later ranks. The comment on the issue says how to control for that.
   - Highest upside, highest risk. Don't ship blind; re-measure M on the round-1 pooled feedback first.

## Dead in this run (don't redo)
Each gain is below 2 SE unless a number says otherwise.
- **Shrinkage:** CTR prior strength n = 50/100/200, and hour-of-day-normalised CTR.
- **Choice-only appeal estimates:** clicked-slate win rate (−0.016 ± 0.005) and conditional logit (−0.017 to
  −0.024). Non-clicked slates carry item signal.
- **Appeal estimators without rank:** an MNL with an outside option, fatigue-adjusted CTR, last-24 h CTR. Best was
  +0.006 ± 0.005.
- Trend extrapolation on top of decayed CTR.
- Candidate coverage: the top-CTR items are already in lane A's candidates.
- **Duplicate vs differentiate from rivals:** under MNL, the answer is just "offer the best item".
- **New or late-opening items and validity traps:** none beyond what the guard handles. Late items get no freshness
  boost.
- **No effect:** item age, time to expiry, slate position, user propensity.

## Other findings
- **Lane A alone may lose to plain CTR.** Fitted on 6–7 Jan, it scores within-slate AUC 0.648 against 0.670 for
  CTR (−0.021 ± 0.003). This is the same question marsellus's lane-A-vs-CTR claim covers. That fit stopped at
  boosting round 24, so it may be undertrained.
- **If the score is averaged over realised clicks,** cold rows (19.8 %) hold about 36–39 % of the clicks, because
  new users click far more.
- **The round-1 pooled feedback decides #90 and #91.** Tabulate them by user rank, and the chosen rate of past
  clicks at 1–5 day gaps, as soon as it lands.
