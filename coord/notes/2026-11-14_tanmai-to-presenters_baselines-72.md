# #72 Baselines on real feedback: what it is, for the presenters

From: Tanmai (with Claude), 14 Nov 2026, 11:50. For: Anish and anyone presenting. Feeds deck slide 5 (#76).
**Status: DONE (14 Nov).** Results below are final for round-1 data and safe to present.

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
Real round-1 feedback, last 24 h held out: 4,983 click rows from 2,997 users. Lane A = our submission
(`build_zip.sh`, venue-v2.1 defaults, pick-identical to current main defaults per #103) trained on the older part only.
Hit rate = share of held-out clicks where the policy's pick is the clicked item, ± standard error (bootstrap over users).
Columns are users' click-history length.

| policy | all (n=4983) | 0 (n=94) | 1–5 (n=3444) | 6–20 (n=1445) |
|---|---|---|---|---|
| popular | 0.0014 ± 0.0005 | 0.0000 | 0.0015 ± 0.0006 | 0.0014 ± 0.0010 |
| most recent click | 0.0010 ± 0.0005 | 0.0000 | 0.0012 ± 0.0006 | 0.0007 ± 0.0007 |
| best of last 3 / repeat top | 0.0010 ± 0.0005 | 0.0000 | 0.0012 ± 0.0006 | 0.0007 ± 0.0007 |
| **lane A** | **0.0006 ± 0.0003** | 0.0000 | 0.0006 ± 0.0004 | 0.0007 ± 0.0007 |
| recent-first, else lane A | 0.0010 ± 0.0005 | 0.0000 | 0.0012 ± 0.0006 | 0.0007 ± 0.0007 |
| *held-out click was a repeat* | 0.003 | 0.000 | 0.002 | 0.006 |

Lane A vs the best simple rule (popular): +0.0008 ± 0.0006 overall (1.3 SE), 1.1 SE for 1–5, 0.6 SE for 6–20.
None reaches 2 SE, so by our pre-set rule every gap is noise. (No user had more than 20 clicks.)

**What it means:** on the organisers' real round-1 data, nothing we tried beats anything else. Lane A, the simple
rules and the recent-first mix all pick the exact item the user clicked about 1 time in 1,000, and every gap is
smaller than 2 standard errors. So **we changed nothing for round 2 because of this test**, and in particular did
not switch to "re-offer recent clicks": only 0.3% of held-out clicks were repeats, so the Phase 1 repeat effect
isn't there in the real data.

**Slide-ready findings:**
1. First test of lane A on real data: it is not beaten by any simple rule (all differences are noise).
2. Re-offering recent clicks, our best Phase 1 trick, has no support in the real data (0.3% repeat clicks).
3. Exact-pick hit rate is ~0.1% for everyone, so round-1 logs alone can't rank strategies; the live rounds decide.

Full table with paired differences: comment on issue #72 and PR #84.

## Likely Q&A
- **"Why not just trust the model?"** Because all its tests were on synthetic data. This is the first test on real data.
- **"Why compare to such simple rules?"** They're the bar any model must clear. In Phase 1 and on public data they were
  surprisingly strong.
- **"What did you change because of it?"** Nothing, on purpose: no strategy was clearly better, and our rule is to
  change only what clearly lost. The test did stop us from adopting "re-offer recent clicks", which looked good in
  Phase 1 but has no support in the real data.
- **"Lane A scored lowest, isn't that bad?"** Its gap to the best rule is 1.3 standard errors, under our 2 SE bar:
  with only 3 to 7 hits in ~5,000 rows for each policy, that's well within chance.

Tracking: issue #72, claim in `coord/CLAIMS.md`, branch `tanmai/baselines`.
