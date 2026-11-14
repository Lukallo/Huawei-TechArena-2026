# #72 Baselines on real feedback: what it is, for the presenters

From: Tanmai (with Claude), 14 Nov 2026, 11:50; updated 18:53 (final round-2 submission: model_r2riv). For the presenters: Anish, Adarsh,
Shaurya. Feeds deck slide 5 (#76).
**Status: DONE, with one conclusion REVERSED by the round-1 labels (16:11).** #72's offline test said "re-offering
recent clicks is not a round-2 change". The real round-1 results say the opposite: re-offering the user's own past
click is the biggest effect in the game. Read the section right below first, and present the "Slide-ready
findings" further down (rewritten at 16:11), not any earlier wording.

## Round-1 labels (16:00): what the live game showed
Sources: Luka's 15:45 comment on #90 (labels joined to x_pred, 75,000/75,000 rows; our offers replayed from
`model_r1sf.zip`) and `coord/notes/2026-11-14_marsellus-to-team_round1-labels-decisions.md`.
- **Our round-1 score: 27.17, 8th** (our replayed offers: 24.90). On warm users we scored 22.50, about the same as
  offering a random item from the slate (21.88). Cold users: 41.55, fine.
- **In the pooled slates (about 4.7 distinct items, one per team after merging), the winner was one of the user's
  own past clicks on 61.8 % of clicked slates.** 86.6 % of slates contained a past click (rivals offered it), and
  when one was there it won 71.4 % of the time.
- **Replayed a-priori rules** (scored exactly where the pick was already in the slate, else our offer):
  "most recent valid past click" **38.79**, "user's most-clicked item" 38.93, ours 24.90. The round-1 leader scored
  38.05, about the same as the most-recent-click rule. marsellus's independent replay: 24.90 → at least 35.70.
  These are replays, not official scores.
- **What round 2 finally shipped** (Luka's note `coord/notes/2026-11-14_luka-to-team_round2-decisions-and-discovery.md`
  on `luka/r3`; only the last submission counts):

  | time | zip | policy |
  |---|---|---|
  | ~16:10 | `model_r2m2.zip` | mode 2: user's most-clicked valid past item (tie: most recent), else lane A |
  | 17:05 | `model_r2m4.zip` | mode 4 `model`: best response to the predicted pooled slate |
  | **~17:45 (FINAL)** | **`model_r2riv.zip`** | **mode 4 `rival` (br_delta 0.10)** |

  - Warm users (82 % of rows) get the user's **most-clicked** valid past item (tie: most recent click). The `rival`
    variant only switches away from it when the predicted rival slate makes that safe; the replay puts it at about
    +0.38 over plain most-clicked.
  - Why not mode 4 `model` (the 17:05 zip): three independent checks found it overconfident on items only we would
    add (exact replay −4.70 ± 0.38 vs most-clicked).
  - Estimated round-2 level: about 52–56 realised share (official has run ~2 points higher), vs 24.90 realised /
    27.17 official in round 1. Replays, not official scores.
  - **Say on stage:** "round 2 re-offers each user's most-clicked past item, and only switches to a different item
    when the predicted competing slate makes that a safe bet." (Luka's 17:05 wording on #66 described the m4 zip,
    which was replaced at 17:45.) Present the numbers as replays until the round-2 score is out.
- **Why #72's offline test missed it:** it used the organisers' 3-item round-1 slates, which almost never re-showed
  a clicked item (0.3 % of clicks were repeats). In the live game, rival teams' offers put past clicks into the
  slate, and users pick them. The log of organiser slates couldn't show that; only the pooled labels could.
- Also from the labels (marsellus): the CTR blend (#86) lost badly (raw −0.074, z −48, DEAD); cold-start by CTR
  DEAD; the cold-start "league" ranking passed its rule; round 2 trains lane A in the standard 8-day mode
  (+0.016 within-slate AUC over the short mode), where #120 / #109 don't apply.

## One-line version for the slide
"Before tuning anything, we checked our model against the simplest strategies on the organisers' real data,
using a time-based hold-out, split by how much history each user has."

## Why we did it
- Every number we had for lane A (SVD taste + co-click candidates + LightGBM click model) came from **synthetic** data.
- On a real public dataset (KuaiRand, short histories), "re-offer one of the user's last clicks" beat lane A by ~0.04 share
  (`phase2/market/ROUNDS.md` §C2 part 3). Phase 1 also found re-offering recent clicks was the best simple strategy.
- So the risk was: we might be submitting a model that loses to a one-line rule, and not know it.

## What we did (method)
1. **Time split.** Round-1 feedback (who was shown what, who clicked what) is cut by time: the older part is used to
   fit, the newest part is held out. Never a random split: the organisers score on *future* data, so we test on the future too.
2. **Each policy picks ONE item** per held-out event, using only data from before that event.
3. **Scored like the official rule, offline:** a policy gets credit when its item is the one the user chose, among
   events where the user clicked something. If two policies pick the same item, both get full credit (as in the real
   scoring). Offline, the pick has to match the clicked item out of the whole 7,843-item catalogue, which is much
   stricter than the live game, where our item competes in a slate of a few offers.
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
- The catalogue-wide exact-pick score is ~0.1% for every policy, so it can't separate them (marsellus's round-1 note
  warned about exactly this). A within-slate measure separates scorers much better; see "How it fits" below.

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

**What it means:** on this measure, nothing separates: lane A, the simple rules and the recent-first mix all pick
the exact item the user clicked about 1 time in 1,000, and every gap is smaller than 2 standard errors. At the
time we changed nothing because of this test and kept "re-offer recent clicks" out. **The round-1 labels reversed
that** (see the top section): the test's organiser slates couldn't show the effect.

### How it fits with the team's other round-1 results
- **Within-slate test (#69 note, Adarsh):** asking "among the 3 items shown, does the scorer rank the clicked one
  first?" (`slate_acc`, chance 0.334) does separate scorers: **smoothed item CTR 0.503**, popularity 0.485, lane A's
  SVD-12 taste vectors 0.376, "item in the user's last 20 clicks" 0.338. On real data, item appeal (CTR/popularity)
  carries most of the signal and user taste very little.
- **Lane A's full model vs CTR on that test (#72 follow-up, Tanmai, answering Adarsh's #69 question):** same split,
  4,885 held-out slates, lane A trained exactly like the submission on data before the cut:

  | scorer | slate_acc |
  |---|---|
  | chance | 0.334 |
  | **smoothed item CTR** (prior 20) | **0.511 ± 0.007** |
  | **lane A full model** (venue-v2.1 default build, #120 off) | **0.489 ± 0.007** |
  | popularity | 0.485 ± 0.007 |
  | lane A taste vectors only | 0.375 ± 0.007 |

  **Lane A − CTR = −0.022 ± 0.005 (z −4.4):** plain CTR ranks the clicked item first more often than our model,
  and that holds for every CTR smoothing tried (z −3.1 to −4.5). Popularity and taste reproduce Adarsh's numbers.
  This matches Mithil's discovery run in #109 (default lane A below CTR by 0.013–0.016 on two other splits).
  Script: `tanmai/slate_acc_laneA.py` (branch `tanmai/slate-acc`).
- **Why, and the fix that was actually submitted (discovery run 6, Tanmai, 15:00):** the gap is a train/serve
  mismatch. Lane A's GBDT learns from item click stats counted only up to each training event (thin: within-slate
  AUC 0.57), but at prediction time it gets the full-window stats (AUC 0.67), so it under-weights its best feature.
  Luka's **#120 (VENUE_SHORT_FIXED)** fixes this for the short round-1 data, and **round 1 was submitted with it**
  (`model_r1sf.zip`). With the #120 fix emulated, lane A vs CTR shrinks to about **−0.005** (AUC −0.0050 ± 0.0027 /
  −0.0045 ± 0.0029; slate_acc −0.0043 ± 0.0041 / −0.0057 ± 0.0043 on two splits): **within noise**. Report and
  probes: `phase2/probes/2026-11-14_tanmai-discovery/REPORT.md` (branch `tanmai/discovery-6`). Adarsh's run 7 is
  looking at better item-appeal estimators on top of this.
- Caveat for both: these rank within logged 3-item slates; the live game adds rivals' offers, so they're strong
  hints, not proof.
- **Repeat clicks (marsellus's 12:40 correction, #90):** only 0.3% of held-out clicks were repeats, but that's
  because the platform rarely re-shows a clicked item. When it does, the user clicks it about 3 times as often as
  expected (25.4% vs 8.3%, n = 177). #90 tested "re-offer the user's own past click" against a pre-registered bar
  and it **failed** (gain −0.020 ± 0.041 on the 126 slates with a repeat) on the organiser slates. **The round-1
  pooled labels then confirmed it strongly** (past click won 61.8 % of clicked slates; most-recent-click rule
  replays at 38.79 vs our 24.90), so re-offering past clicks is the round-2 change (shipped as mode 4: most-clicked
  past item plus a best response). See the top section.

**Slide-ready findings (rewritten 16:11 after the round-1 labels):**
1. Before round 1 we tested lane A against simple rules on the organisers' logged slates. Nothing could be told
   apart there, so we kept lane A.
2. The test that does separate scorers on those logs (within-slate) said item appeal beats user taste. Our default
   model even lost to a plain click-rate table (0.489 vs 0.511, z −4.4) because of a train/serve mismatch, which
   Luka's #120 fixed for round 1.
3. **The live round-1 results overturned our offline view of repeats.** In the pooled slates, the winning item was
   the user's own past click 61.8 % of the time. Re-offering a past click replays at about 39 against our 24.90
   (we scored 27.17, 8th; the leader 38.05). So round 2 re-offers **the user's most-clicked past item, switching
   only when the predicted competing slate makes another item a safe bet** (final submission `model_r2riv.zip`,
   ~17:45; estimated about 52–56 realised share).
4. **Lesson:** offline logs built from the organisers' slates couldn't show what happens when rival teams fill the
   slate. We now decide on the pooled labels, with rules written down before we look.

Full table with paired differences: comment on issue #72 and PR #84.

## Likely Q&A
- **"Why not just trust the model?"** Because all its tests were on synthetic data. This is the first test on real data.
- **"Why compare to such simple rules?"** They're the bar any model must clear. In Phase 1 and on public data they were
  surprisingly strong.
- **"What did you change because of it?"** For round 1, nothing: offline, no strategy was clearly better. For
  round 2, the live labels showed re-offering the user's own past click wins most often (replay ~39 vs our 24.90),
  so round 2 offers the user's most-clicked past item, switching only when the predicted competing slate makes
  another item a safe bet (final submission `model_r2riv.zip`).
  Our offline test was right that nothing separated *on those logs*; the logs just couldn't show the effect.
- **"Why did your test miss the biggest effect?"** It used the organisers' round-1 slates, which almost never
  re-showed a clicked item (0.3 % of clicks were repeats). In the real game, rivals' offers put past clicks in the
  slate (86.6 % of slates had one), and when present it won 71.4 % of the time.
- **"Lane A scored lowest, isn't that bad?"** Its gap to the best rule is 1.3 standard errors, under our 2 SE bar:
  with only 3 to 7 hits in ~5,000 rows for each policy, that's well within chance.
- **"So is lane A better than simple rules or not?"** Not better; level. On the strict exact-pick test they can't
  be told apart. On the within-slate test the default build lost to a click-rate table (0.489 vs 0.511, 4.4 SE);
  we traced that to a train/serve mismatch, and with the fix we submitted (#120) the gap is ~0.005, within
  noise. Don't claim lane A beats the simple rules. The honest line: "on round-1 data the signal is item appeal;
  we found a training bug that made our model under-use it, fixed it, and now it matches a click-rate table."
- **"Then why not submit plain CTR?"** The CTR blend (#86) was decided OFF before round 1, and the round-1 labels
  confirmed it: it would have lost badly (raw −0.074, z −48). The top-CTR items are the ones every team offers.
- **"Didn't users re-click items in Phase 1?"** Yes, and they do in the real game too: a re-shown past click is
  chosen far more often than other items (0.299 vs 0.130 in marsellus's labels check). Our pre-round test on the
  organisers' slates missed it because those slates rarely re-showed past clicks.

Tracking: issue #72, claim in `coord/CLAIMS.md`, branches `tanmai/baselines` (merged, PR #84) and `tanmai/slate-acc`.
