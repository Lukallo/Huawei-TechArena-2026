# Tanmai's work on 14 Nov, explained in plain words

From: Tanmai (with Claude), 14 Nov 2026, last updated ~19:05. For: anyone who wants the plain-language version of
#72, its follow-ups and my afternoon checks (the summary table is in "Everything I did after #72" below).
Presenters: use `coord/notes/2026-11-14_tanmai-to-presenters_baselines-72.md` for slide wording.

> **The round-1 labels reversed one conclusion.** I concluded "re-offering recent clicks is not a round-2 change".
> The real round-1 results showed the opposite: in the live slates, the winning item was the user's own past click
> 61.8 % of the time, and re-offering a past click replays at about 39 against our 24.90 (we scored 27.17, 8th).
> Round 2's final submission (`model_r2riv.zip`, ~17:45) re-offers each user's **most-clicked** past item and only
> switches when the predicted rival slate makes another item a safe bet. My test missed the effect because the
> organisers' round-1 slates almost never re-showed a clicked item; in the real game, rival teams' offers do.
> Sources: Luka's comment on #90 (15:45), marsellus's round-1 labels note, Luka's round-2 decisions note.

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
- At the time, "re-offer recent clicks" looked like no win: recent-first didn't beat lane A here, and #90's test on
  the organiser slates failed. **The round-1 labels reversed this** (see the update at the top).
- So my test was right that nothing separated *on those logs*; the logs just couldn't show the biggest effect.

## How it fits with the team's other results (don't overclaim)
- My test is very strict (match the exact item out of 7,843), so everyone scores ~0.1%. It can't rank policies.
- Adarsh's #69 test asks "among the 3 items shown, does the scorer rank the clicked one first?". That one does
  separate them: plain item CTR 0.503, lane A's taste vectors alone 0.376. So on real data, item appeal matters
  more than user taste. Lane A's *full* model vs CTR is the follow-up below.
- Repeat clicks are rare (0.3%) because the platform rarely re-shows a clicked item. When it does, users click it
  ~3× more than expected (marsellus's correction, #90). #90's test on the organiser slates failed, but the round-1
  labels confirmed it strongly, so it's the round-2 change.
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
  Mithil PR #79). #109 and #120 are the same fix and tie; both only matter on short data, and round 2 trains on
  8 days in the standard mode, where neither changes anything.
- **Follow-up (discovery run 6):** the gap was a training bug (the model learned from thinner click stats than it
  was given at prediction time). With the fix, lane A is level with CTR (about −0.005, within noise).
- Code: `tanmai/slate_acc_laneA.py` (PR #121, merged). Result comment on #72.

## Everything I did after #72 (afternoon), in plain words
| what | question | answer | where |
|---|---|---|---|
| Discovery run 6 (a fresh-eyes agent) | Why does our model lose to a plain click-rate table? | A training bug: it learned from thinner click counts than it got at prediction time. Luka's #120 fix (in round 1) closes it to within noise. No new issues. | `phase2/probes/2026-11-14_tanmai-discovery/REPORT.md` |
| LightGBM settings check | Can bigger/smaller trees, more regularisation, a slower learning rate or averaging 3 seeds raise AUC? | **No (DEAD).** Bigger trees (63 leaves) are worse on every run; smaller trees only help when training on a single day. Keep the current settings. | `phase2/probes/2026-11-14_tanmai-gbdt-params/RESULTS.md` |
| Round-2 input check | How many round-2 rows can re-offer a past click? | **82.1 %** (round 1: 80.1 %). 13.4 % are brand-new users and 2.8 % were shown items but never clicked (both go to the cold path); 1.7 % have past clicks that all expired. | `coord/notes/2026-11-14_tanmai-to-luka_round2-input-check.md` |
| Mentor's hint, time-of-day reading | "A user who picks at a different time is not the same user": does a past click made at the same time of day win more? | **No (DEAD).** Time of day carries no signal (shuffled hours score the same). Luka's round-2 note agrees: events are spread evenly over 24 h, with no time-zone or shared-account pattern. | `phase2/probes/2026-11-14_tanmai-tod-pick/RESULTS.md` |
| Mode 3 / `tie_decay` | When two past clicks have the same count, does preferring the more recently clicked one help? | **Yes (PASS)**, +0.0054 ± 0.0021 (z 2.6), matching Adarsh's number with my own code. It only touches tied rows (1,050 of 75,000 in round 2), so worth about +0.2 points. Round 2's mode 4 doesn't use it yet; Luka plans to add it for round 3 (PR #145). | `phase2/probes/2026-11-14_tanmai-mode3/RESULTS.md` |
| `tie_decay` on the real round-2 labels | Does it still hold on round 2's real slates? | Pre-registered before the labels came out; runs when they land. | `phase2/probes/2026-11-14_tanmai-mode3-r2/` (branch `tanmai/mode3-r2`) |
| Pooled-slate AUC features | Can lane A's optional "click count" / "skip count" features raise its AUC on the real pooled slates? | Dropped before running: round 2 picks warm users' items from click counts plus the rival check, not from lane A's scores, so lane A's AUC barely moves the score. | PR #136 (closed), claim line DROPPED |

**Like you're 5:** after round 1 we learned kids mostly pick a toy they picked before. So now we hand each kid the
toy they picked **most**, and if two toys are tied, the one they picked **more recently**. Fancy extras (time of day,
bigger robots) didn't help.

## The round story (for when someone asks "how did it go?")
- **Round 1:** official 27.17, 8th of 15 (leader 38.05). On warm users our picks were about as good as random.
- **What changed:** the round-1 labels showed users mostly re-pick their own past clicks.
- **Round 2 (final `model_r2riv.zip`, ~17:45):** each user's most-clicked past item, switching only when the rival
  check says it's safe. Luka estimates about 52–56 realised share (official has run ~2 points higher). That's a
  replay, not an official score; the real round-2 score comes out later.

## Likely questions
- **"Lane A scored lowest, isn't that bad?"** No: the gap is 1.3 standard errors with only a handful of hits per
  policy. By the rule we fixed in advance, that's chance.
- **"Mithil's AUC is 0.77 and ours was 0.68. Why?"** Same lane A model, different test. 0.68 is on the organisers'
  3-item slates; 0.77 is on the real pooled round-1 slates, where the winner is usually the user's own past click,
  which is much easier to rank. It isn't a better model.
- **"Did the mentor's hint help?"** Not as "time of day" (that tested DEAD). The useful reading is that a user's
  taste drifts: recent clicks matter a bit more. `tie_decay` uses that to break ties between equally-clicked items
  (PASS, about +0.2 points).
- **"Your test said no re-offer, but round 2 re-offers. Why?"** My test used the organisers' slates, which rarely
  re-showed past clicks. The round-1 labels (pooled slates with every team's offer) showed users pick their own
  past click most of the time, so the team switched it on. The labels beat my offline test.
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
  on `main` (latest c35f8795: final round-2 submission is `model_r2riv`).
- Claim lines (DONE / DEAD / DROPPED) for every item above in `coord/CLAIMS.md` on `main`.
- Issue #72 (closed): result comment and follow-up comment. Round-2 input check and `tie_decay` results posted on
  #90 and PR #126 for Luka and Adarsh.
- Code on `main`: `tanmai/make_holdout.py`, `tanmai/baselines.py` (PR #84), `tanmai/slate_acc_laneA.py` (PR #121),
  and the probe folders `phase2/probes/2026-11-14_tanmai-*` (PR #128): discovery run 6, LightGBM settings,
  time-of-day pick, mode 3. Round-2-labels `tie_decay` check: branch `tanmai/mode3-r2`.
- All analysis ran on my laptop. Nothing touched the VM, and nothing was submitted to the organisers by me.
