# Round 1 review: where we won and lost

From: Nihal (nihal), 14 Nov 2026 ~16:10 UTC. For: presenters (slides 5-6, #76: Anish, Adarsh, Shaurya) and whoever
decides round 2 (Luka, Adarsh). Act: before the round-2 freeze. Reads alongside Luka's
`2026-11-14_luka-to-team_round1-labels-reoffer.md` (branch `luka/round1-labels`), which it agrees with.

Sources: the organisers' labels from `luka/round1-labels` (`phase-2-round-1-labels.csv.gz`, sha256 matches), cut to
round 1's window (see "Data note"). Our offers: Luka's reproduction of the submitted `model_r1sf.zip`
(`r1_ours_submitted_model_r1sf.csv`, 75,000 rows). Tools: `nihal/review_round.py` (#85), `phase2/appeal/decide_r2.py`
(size-adjusted shares, #112), `phase2/pooled_choice/eval_choice2.py` (#95 gate). Realised shares come from picks, so
they're noisy estimates of the official expected probability.

## Headline (slide 5)
- **Official: 8th of 15, 27.17.** Leader CSDT 38.05 (Luka's note). Top 6 make the talks; rounds are averaged.
- Our realised share given click: **0.249** over 31,587 clicked events. Our item was on the slate in 99.99 % of rows,
  so pooling worked as expected.
- Pooled slates: median 5 distinct items (2 to 10), click rate 0.421, 3,133 distinct items shown.
- One line for the slide: **"Our items were picked about as often as a random slate item. The winners re-offered
  each user's own past clicks."**

## Our concentrated offer: did the big item win? (Luka's 12:27 question on #85)
The submitted zip (`model_r1sf`) offered 783 distinct items. Its top item was on 23.9 % of rows. (The 40.5 % /
159-item figure was the v2.1 build, which we didn't submit.)

| Our item | Our rows | Raw share given click | Size-adjusted (1.0 = random pick) | Clicked slates holding it |
|---|---|---|---|---|
| `…87e0d5` | 17,928 | 0.150 | 0.69 | 31,580 (all of them) |
| `…77d82a` | 10,610 | 0.095 | 0.51 | 6,893 |
| `…a6caf9` | 1,352 | 0.106 | 0.54 | 4,109 |
| `…d9a3f8` | 1,130 | 0.160 | 0.90 | 500 |
| `…78e6cd` | 729 | 0.129 | 0.59 | 31,587 (all of them) |

- **No, it didn't win.** `…87e0d5` sits on every slate (rivals offer it too) and wins 15 % of clicked slates. That's
  below what a random pick would get on those slates (adj 0.69). Our second item, `…77d82a`, is worse (adj 0.51).
- Across all our offers the average adjusted share is **1.00 ± 0.01 (a random pick)**. The null control behaves:
  with clicks moved to random slate items, nothing moves (adj diff z 0.3).
- Picking `model_r1sf` over v2.1 was right. The v2.1 offers would have done clearly worse: adj 0.73 vs 1.00,
  diff -0.28 ± 0.01.

## By user history (slide 6)
| History | x_pred rows | Clicked events | Realised share given click |
|---|---|---|---|
| cold (never seen) | 14,040 | 3,976 | **0.416** |
| seen, no clicks | 780 | 83 | 0.349 |
| 1-5 clicks | 36,165 | 14,271 | 0.225 |
| 6-20 clicks | 24,015 | 13,257 | 0.224 |
| 21+ clicks | 0 | 0 | - |

- **Cold users are where we're good:** 0.416. Our cold item beats the top-20 popularity set on new users (adj 1.11
  vs 1.05, diff +0.07 ± 0.02). This supports keeping the cold path for round 2.
- **Warm users are where we lose:** 0.22, about random (Luka: random 21.88). Warm users are 81 % of rows.

## Where we lose
- Lost 23,720 clicked slates where we were on the slate: 1-5 clicks 11,058, 6-20 clicks 10,284, cold 2,324.
- **Why (the lesson for slide 6):** a user's own past clicks, when on the slate, are picked at adj **1.60** vs
  **0.62** for other items (diff +0.98 ± 0.01). Rivals put those past clicks on the slate and won with them. Luka's
  table: re-offering the most recent past click would have scored 38.79 vs our 24.90, which would beat the leader.
- Items picked over ours most often: `…78e6cd` 4,022 times (we offered it on 729 rows) and `…87e0d5` 2,873 times
  (our own top item, when we offered something else). After those two, every other item is under 800.
- League top 10 by clicks: all appear in our offers, but mostly on a few hundred rows. Only `…87e0d5` (17,928) and
  `…77d82a` (10,610) were offered on many rows.

## Slates and rivals (#95 L4 / L2)
- Slate shape: 2 to 10 distinct items, median 5. Sizes: 3 items 20 %, 4 items 17 %, 5 items 28 %, 6 items 23 %.
  No-click share 57.9 %.
- Rival overlap can't be read from the labels: pooled slates collapse duplicates, so a rival offering our item is
  invisible. 44 % of our rows were on items in the rivals' top list.
- Two consensus items are on almost every slate: `…78e6cd` (rivals offered it 74,270 times) and `…87e0d5` (57,053).

## Decisions this feeds (pre-registered; one run each)
- **#95 L1 stage 2 gate (Adarsh's): PASS.** Chosen rate on held-out clicked pooled events (train 3 days, test 2 days):
  BLEND 0.4731 vs DCTR 0.4509, **+0.0222 ± 0.0039 (z 5.7)**. It holds in both user halves (+0.0257, +0.0188).
  The control is null (+0.0005 ± 0.0008). All 4 pre-registered conditions are met. Output in
  `phase2/pooled_choice/RESULT_r1.txt` (PR to follow).
  - **Read the PASS narrowly.** The gate picks among the items already on the pooled slate, and that slate includes
    rivals' offers we can't see when we serve. The BLEND vs lane A gap (+0.25) is mostly that advantage, not the
    model. Per the PREREG it may only ship as a re-ranker of lane A's own top-K behind `POOLED_CHOICE` (default off),
    after the paired check, check_local and a review. The gate doesn't measure that setting.
  - It is also an item-appeal model, so it doesn't capture the past-click effect above.
- **#94 k_model:** not run. It needs the `model_r1sf.zip` folder for `run_k.py`, which isn't on the laptop. It's also
  lower priority now: the gap is past clicks, not candidate count.
- **#100 capped appeal blend:** the condition hasn't been met (no alpha-1 replay through `decide_r2.py` exists).
  Luka's #91 comment already sets an argmax-level bar, and the labels point at past clicks instead. Recommend closing
  it as DEAD unless someone runs the alpha-1 replay.
- **Round 2:** Luka has shipped `reoffer_recent` as a switch (default 0) on `luka/r1-final` @ c56a078b. It replays to
  38.79 on round 1 (lower bound 35.70), with CHECK PASS and review SAFE. This review backs turning it on: warm rows are
  81 % of x_pred and score about random today.

## What it suggests (advisory only)
- **Turn `reoffer_recent` on for round 2, warm users only. Keep the cold path as is** (it's our best group at 0.416).
  That's Luka's and Adarsh's call. The switch already has its replay, check_local and review.

## Data note
- The labels file holds 174,998 events: the 99,998 round-1 input history events plus the 75,000 round-1 events.
  Everything above uses only round 1's window (`round_config.json` window 1736380800..1736812800: 75,000 events,
  355,348 rows). Our share given click (0.249) is the same either way; the slate and league stats are not.
- For the #95 gate, the converter stopped on the uncut file as designed (only 42.9 % of events matched our offers).
  I cut it with its own `--window-from` option, which is the documented round-window cut in `RUN_AT_LABELS.md`.
  There was one gate run, with no tuning.

## Limits
- Realised share comes from picks, not the simulator's expected probability.
- Size-adjusted shares correct for consensus items sitting on smaller pooled slates (#112). Raw shares include that
  effect, which is why raw differences on the null labels aren't zero (z 3.7) while adjusted ones are (z 0.3).
