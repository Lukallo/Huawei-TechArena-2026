# #72 Baselines on real feedback: what it is, for the presenters

From: Tanmai (with Claude), 14 Nov 2026, 11:50. For: Anish and anyone presenting. Feeds deck slide 5 (#76).
**Status: in progress.** The method below is fixed. The numbers come after round-1 data is in `venue_data/round-1/`.
This note will be updated with the results table; don't present numbers until it says DONE.

## One-line version for the slide
"Before tuning anything, we checked our model against the simplest strategies on the organisers' real data,
using a time-based hold-out and the official scoring rule, split by how much history each user has."

## Why we did it
- Every number we had for lane A (SVD taste + co-click candidates + LightGBM click model) came from **synthetic** data.
- On a real public dataset (KuaiRand, short histories), "re-offer one of the user's last clicks" beat lane A by ~0.04 share
  (`phase2/market/ROUNDS.md` §C2 part 3). Phase 1 also found re-offering recent clicks was the best simple strategy.
- So the risk was: we might be submitting a model that loses to a one-line rule, and not know it.

## What we did (method)
1. **Time split.** Round-1 feedback (who was shown what, who clicked what) is cut by time: the older part is used to
   fit, the newest part is held out. Never a random split: the organisers score on *future* data, so we test on the future too.
2. **Each policy picks ONE item** per held-out event, using only data from before that event.
3. **Scored with the official rule:** a policy gets credit when its item is the one the user chose, among events where
   the user clicked something. If two policies pick the same item, both get full credit (as in the real scoring).
4. **Policies compared:**
   - lane A (our `venue-v2.1` submission)
   - most recent click
   - recent-first: best of the last 3 clicks, unless lane A is clearly more confident
   - popularity: most-clicked item that is valid at that time
5. **Split by history length:** 0, 1–5, 6–20, 20+ clicks. A simple rule can win for short histories while the
   model wins for long ones.
6. **Decision rule:** a difference smaller than 2 standard errors is treated as noise. Only a clear win changes
   anything, and then only one change for the next round (team rule: change only the part that lost).

## Honest limits (good Q&A answers)
- It's an offline estimate: in the real game our offer changes what the user sees, which a log can't show.
- It only uses round-1 data, so small groups (e.g. 20+ clicks) may be too noisy to call.

## Results
_(pending: table of policy × history-length group, with standard errors, and what we changed for round 2 because of it)_

## Likely Q&A
- **"Why not just trust the model?"** Because all its tests were on synthetic data. This is the first test on real data.
- **"Why compare to such simple rules?"** They're the bar any model must clear. In Phase 1 and on public data they were
  surprisingly strong.
- **"What did you change because of it?"** (fill in from results)

Tracking: issue #72, claim in `coord/CLAIMS.md`, branch `tanmai/baselines`.
