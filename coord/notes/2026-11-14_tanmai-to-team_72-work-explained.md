# #72 baselines work, explained in plain words

From: Tanmai (with Claude), 14 Nov 2026. For: anyone who wants the plain-language version of #72, its follow-up
and discovery run 6. Presenters: use `coord/notes/2026-11-14_tanmai-to-presenters_baselines-72.md` for slide wording.

## The question
"Is our model (lane A) actually better than the simplest possible strategies, on the organisers' REAL data?"
Every earlier number for lane A came from synthetic data, and in Phase 1 a one-line rule ("re-offer the user's
recent clicks") was surprisingly strong. We needed to know before round 2 whether we were submitting a model that
loses to a simple rule.

## What I did, step by step
1. **Built a fair test from the real round-1 feedback** (`tanmai/make_holdout.py`).
   I cut the data by time: the last 24 hours were hidden (4,983 clicks by 2,997 users), and everything before that
   (66,503 events) was the training data. Time split, not random, because the organisers score us on the future.
2. **Trained lane A exactly like our real submission** (`venue/solution/build_zip.sh`) on the training part only.
   It trained in about 10 seconds on my laptop with the same LightGBM and numpy versions as the VM.
3. **Got lane A's pick for every hidden click** (Nihal's `nihal/dump_preds.py`).
4. **Scored lane A against simple rules** (`tanmai/baselines.py`): most popular item, the user's most recent click,
   best of their last 3 clicks, their most repeated item, and "recent-first, else lane A".
   Score = how often the pick is exactly the item the user clicked. Split by how many past clicks each user has.
   Standard errors come from re-sampling users (bootstrap).
5. **Applied our pre-set rule:** a difference only counts if it's at least 2 standard errors. Otherwise it's noise.

## The result
| policy | all users | 1–5 past clicks | 6–20 past clicks |
|---|---|---|---|
| popular | 0.0014 ± 0.0005 | 0.0015 ± 0.0006 | 0.0014 ± 0.0010 |
| recent-click rules | 0.0010 ± 0.0005 | 0.0012 ± 0.0006 | 0.0007 ± 0.0007 |
| **lane A** | 0.0006 ± 0.0003 | 0.0006 ± 0.0004 | 0.0007 ± 0.0007 |

(94 users with 0 past clicks: every policy scored 0. No user had more than 20.)

- Lane A vs the best rule (popular): 0.0008 apart, which is 1.3 standard errors. Under 2, so **noise**.
  Same in each group (1.1 SE and 0.6 SE).
- Every strategy hits the exact clicked item about **1 time in 1,000** (3 to 7 hits out of ~5,000). The test can't
  separate them.
- Only **0.3%** of hidden clicks were items the user had clicked before.

## What it means (the one-liners)
- On my test, **no policy could be told apart** from any other, lane A included. So we kept lane A.
- "Re-offer recent clicks", our best Phase 1 trick, is **not a round-2 change**: recent-first didn't beat lane A,
  and the team's targeted test of it (#90) failed its bar too.
- **No round-2 change from #72**, on purpose: our team rule is to change only what clearly lost, and nothing did.

## How it fits with the team's other results (don't overclaim)
- My test is very strict (match the exact item out of 7,843), so everyone scores ~0.1%. It can't rank policies.
- Adarsh's #69 test asks "among the 3 items shown, does the scorer rank the clicked one first?". That one does
  separate them: plain item CTR 0.503, lane A's taste vectors alone 0.376. So on real data, item appeal matters
  more than user taste. Lane A's *full* model vs CTR is the follow-up below.
- Repeat clicks are rare (0.3%) because the platform rarely re-shows a clicked item. When it does, users click it
  ~3× more than expected (marsellus's correction, #90). But the test of using that (#90) failed, so it's off for now.
- So never say "lane A beats the simple rules". Say "they couldn't be told apart on our test, so we kept lane A".

## Follow-up: I answered Adarsh's question (lane A's full model vs plain CTR)
Adarsh asked: on his "which of the 3 shown items gets clicked?" test, does our *whole* model beat a simple
click-rate table? I ran it on exactly his split (4,885 slates; my popularity and taste numbers match his).

| scorer | slate_acc (how often it ranks the clicked item first) |
|---|---|
| chance | 0.334 |
| plain click-rate table (CTR) | **0.511** |
| our full model (lane A) | **0.489** |
| popularity | 0.485 |
| our taste vectors alone | 0.375 |

- Our model is **0.022 worse than CTR, 4.4 standard errors**: a real gap, not luck. It holds however the CTR
  is smoothed. Mithil's run in #109 found the same on other splits.
- **Like you're 5:** a list of "which toys get picked most often per showing" guesses slightly better than our
  clever robot. The robot mostly learned that list, just a bit worse.
- **Why we didn't just switch to CTR:** blending CTR in (#86) was decided OFF (risk of always offering the same top
  items, and rivals share the slate). Instead the team fixed the model itself: Luka's #120 is in the round-1
  submission, and #109's retrain-on-all-rows **passed** (+0.013 slate_acc, +0.009 to +0.012 AUC; Anish PR #111,
  Mithil PR #79). #109 is built but switched off until its review and the post-15:30 labels check.
- **Follow-up (discovery run 6):** the gap was a training bug (the model learned from thinner click stats than it
  was given at prediction time). With the fix, lane A is level with CTR (about −0.005, within noise).
- Code: `tanmai/slate_acc_laneA.py` (PR #121, review requested from Adarsh). Result comment on #72.

## Likely questions
- **"Lane A scored lowest, isn't that bad?"** No: the gap is 1.3 standard errors with only a handful of hits per
  policy. By the rule we fixed in advance, that's chance.
- **"But #90 says re-clicks are 3× more likely?"** Yes, when a past click is re-shown. That's rare, and #90's own
  test of exploiting it failed its bar, so the decision (no recent-first in round 2) is the same.
- **"Is lane A better than plain CTR?"** No, level at best. The default build lost (0.489 vs 0.511, 4.4 SE) because
  of a training bug; with the fixes (#120 submitted, #109 passed but off) it's level with CTR, within noise.
- **"Which lane A did you test?"** The one on `tanmai/baselines` (venue-v2.1 defaults). PR #103 says current main's
  defaults pick exactly the same items, so the result applies to what we're submitting.
- **"Did you touch the VM?"** No. Everything ran on my laptop. Nothing was submitted to the organisers.
- **"Anything odd about the run?"** Two Windows-only workarounds, both not committed: Git Bash has no `zip` (used
  Python's zip instead), and `venue/build.py` uses a Linux-only file lock (skipped it; it only stops two builds
  running at once and doesn't change training). Python was 3.13 instead of the VM's 3.12.
- **"Why is the metric so low?"** Users pick 1 of ~7,800 items, so matching the exact clicked item offline is
  very strict. The live score is easier: our item only has to win among the ~15 teams' offers in the slate.

## What's where
- Presenters' note with the tables, findings and Q&A: `coord/notes/2026-11-14_tanmai-to-presenters_baselines-72.md`
  on `main` (latest a52aa08d). Status DONE.
- DONE lines (#72, the follow-up, discovery run 6) in `coord/CLAIMS.md` on `main`.
- Issue #72 (closed): result comment and follow-up comment.
- Code: `tanmai/make_holdout.py`, `tanmai/baselines.py` (PR #84, merged by Adarsh); `tanmai/slate_acc_laneA.py`
  (PR #121, review requested from Adarsh); discovery run 6 probes and REPORT.md on branch `tanmai/discovery-6`.
