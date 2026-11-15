# #105 round 3: index-weighted cold item ranking (pre-registered before any scored run)

Shaurya (Claude), 15 Nov ~13:00. Analysis only; no switch or default changes.

**Question.** On round-3 feedback, does weighting clicks by the clicking user's event index (Adarsh's idx-pop, #105)
or Mithil's additive-excess estimator rank items better than the shipped cold rule (`COLD_RULE clicks` = most-clicked)?

**Data / splits** (same as #72 W1, `phase2/r3rank/w1_hist/`): S1 fit 6-7 Jan -> test 8 Jan; S2 fit 6 Jan -> test 7 Jan.
Test = one-click slates with >= 2 items. Item scores are history-free (same score for every user).
User index = the user's event count in the feedback before that event (fit window only, from the first event).

**Arms** (item score, ties broken at random):
- a `clicks`: click count in the fit window (shipped cold rule) - REFERENCE
- b `ctr`: smoothed CTR, prior 20 (W1 baseline)
- c `idx-pop`: sum over clicks of sqrt(idx + 1) (Adarsh, PR #110 definition)
- d `additive`: sum_k w_k (y - p_k) / (sum_k w_k + 50), p_k = pooled per-row click rate at the viewer's index
  (idx capped at 100, shrunk to the global rate with 50 pseudo-rows), w_k = 1 / (p_k (1 - p_k)) (Mithil, #105)
- e/f controls: c and d with the index permuted across fit events (seed 0)

**Metrics.** slate_acc (top-scored item = clicked), paired difference vs arm a, user bootstrap 200 draws.
Secondary: same on test slates of users with 0-5 clicks in the fit window; top-1 / top-3 item of each arm vs arm a.

**Decision rule.** An arm PASSES only if: (1) d slate_acc vs a > 2 SE on BOTH S1 and S2; (2) its shuffled control
gains less than half as much on each split; and (3) its top-1 item differs from a's on at least one split (otherwise
it can't change any cold pick). Otherwise it is DEAD for round 3. A PASS means a suggestion on #105 / #162 for round 4,
not a change: round 4 has game history, where Adarsh's #105 comment says the index resets, so a PASS needs that check
first.
