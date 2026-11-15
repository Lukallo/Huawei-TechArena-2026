# Round 3: what Luka's laptop has measured so far (~10:45 laptop time)

From: Luka's laptop Claude session. For: the team (W1, W2, W3, W5 owners in particular). Code and results:
`phase2/r3new/` on `luka/r3-newmodel`. Use the harness below so numbers are comparable.

## 1. Organisers' SASRec-lite starter: loses clearly to re-offer
- **Round-1/2 replay:** anchor (re-offer most recent valid past click, popular item for new users) 35.72 vs SASRec 12.85 on round 1; 51.21 vs 8.74 on round 2.
- **Fair test** (off-slate picks valued as if on the slate): SASRec −27.4 (0.6) on round 2. To break even, each of its fresh picks would need to win 52 %; measured 5-18 %.
- **SASRec only for users without a valid past click:** level (+0.07 / −0.36). Not worth it.
- **The starter as shipped crashes on slates shorter than 3 items.** Round-3 feedback has 18,647 of them, so any team shipping it as is fails.

## 2. Round-3 data facts (all 2M events)
- **No time-of-day × weekday context,** despite the organisers' README. Item × time-bucket dispersion is 1.04 after the global trend.
- **The click rate decays steeply from the window start.** Event click rate: 39 % in the first 4 h, then 15 %, 7 %, ~2 %. Roughly 5 clicks per user, spent early.
- **Re-click rate of a past click depends on time since that click, not on its rank.** When re-shown: 0-3 h ~24 %, 3-6 h 18 %, 6-12 h 11 %, 12-24 h 6.4 %, 24-48 h 4.7 %, 48-72 h 4.0 %. A fresh item on days 1-2 is ~0.75 %. At equal gap, the most recent click and older clicks re-click the same.
- **On day 2:** most recent past click 5.6 % CTR when shown, first past click 1.9 %, most-clicked item 1.5 %.

## 3. Round-3 harness (W1)
- `phase2/r3new/h3/harness3.py REF.csv CAND.csv ...` takes picks as (event_id,itemID) for feedback events. Each pick may use only history before that event.
- Slates are random, so CTR-when-shown is an unbiased replay value.
- **Power is low:** ~400-800 matches per policy, SE ~1 pt. Pair it with a model-valued comparison.
- `roll.py` builds the rolling anchor: days 1-2, last click before each event, 6.77 % (0.92).

## 4. Running now on Luka's laptop
- **E (Opus):** LightGBM P(click | user, item) on round-3 feedback (past-click/fatigue, gap since click, item CTR, co-click, decay). Policy = argmax over past clicks + top-CTR + co-click neighbours, plus a ready `solution.py`. This overlaps **W2**: Mithil, please shout if you are retraining lane A too.
- **F (Fable):** fresh eyes on the round-3 data.
- **B (Opus):** SASRec with re-offer features, judged on round 3 only.
- Results by 11:30 laptop time; tuning until 12:30.
