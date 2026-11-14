# Round-2 discovery brief (14 Nov ~16:10 Dublin). Round 2 closes 19:00; ideas must be implementable + testable by ~18:15.

## Game
Each round: x_pred = 75,000 rows (5,000 users x 15 rows over a 5-day window). Each of ~15 teams offers ONE catalogue item
valid at the row time; the user sees the POOLED slate (duplicates merged, ~4.7 distinct items) and clicks one or none.
Score = 100 x P(our item == clicked | slate has a click); every team offering the clicked item gets full credit.
Round 1: we scored 27.17 official (8th of 15), realised 24.90. Leader 38.05.

## What we know (round-1 pooled labels)
- Winner was one of the user's PRE-ROUND past clicks on 61.8 % of clicked slates; a past click is on 86.6 % of slates
  and wins 71.4 % when present. Our old model (lane A) on warm users was ~random (22.5), on cold users 41.6.
- Rule "most recent valid past click" scores 38.79 on round 1 (on-slate rows; lower bound 35.70).
- **Shipped for round 2 (submitted ~16:10):** "the user's MOST-CLICKED valid past item, tie -> most recent click; else
  lane A". Emulated round 2 (split round 1 by day T: history = pre-round + round-1 events before T; test = later
  rows): T=4: on-slate 93.1 %, on-slate score 57.5, lower bound 53.5 vs most-recent 44.1 (+9.4, SE 0.6).
  On-slate win rate by click count: 18 % at 1 click, 34 % at 2, 50 % at 3, 74 % at 5+.
- Tried and NOT better (don't redo unless you have a new angle): weighting round-1 vs pre-round clicks, age decay,
  "loss penalty" (lower bound worse), LightGBM on history features (picks too many off-slate items: lower bound -6..-14),
  per-user choice weights, smoothed CTR.
- Round-2 data facts: 5,000 users (3,998 also in round 1, 4,332 in any feedback, 668 brand new); 82.1 % of x_pred rows
  have a valid past click, of which 78.4 % have a top item clicked >= 2 times (62.8 % >= 3), 4.8 distinct valid clicked
  items on average; 94.7 % of past-clicked items still valid; catalogue 8,006 items; ~18 % of rows have NO valid past
  click (new users + expired items) and still get lane A.
- A teammate estimates a theoretical limit of ~70 for round 2. Find where the points between ~55 and ~70 are.

## Scoring method (use it, keep it honest)
A pick is scored EXACTLY when it is already on the slate (a duplicate doesn't change the slate). Off-slate picks have
UNKNOWN outcome (they add an item). Always report on-slate share, on-slate score, lower bound (off-slate = loss), and
if you model the off-slate outcome say how. Select on one split / user half, confirm on another; user-bootstrap SEs
for differences vs the shipped rule. Never use a test row's own outcome.

## Data (read-only)
- Round-1 input: C:/Users/luka/Documents/Huawei/phase-2-round-1-input/ ; round-1 labels (long, includes pre-round
  feedback; round window starts 1736380800): C:/Users/luka/Documents/Huawei/phase-2-round-1-labels.csv
- Joined round-1 table (pickle; rowid,user_id,timestamp,event_id,size,clicked_item,slate(set),ours_sf):
  .../scratchpad/labels_r1/joined.pkl
- Round-2 input (feedback.jsonl = pre-round + all round-1 pooled events): C:/Users/luka/Documents/Huawei/phase-2-round-2-input/
- **The emulation harness of the agent that found the shipped rule** (reuse it, read it first):
  C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/r2policy/
  (build.py builds candidate tables per T (loop currently [4.0]); rules.py, h2h.py, final.py score rules).
- Env: source C:/Users/luka/Documents/Huawei/Huawei-TechArena-2026/.venv/Scripts/activate ; PYTHONUTF8=1.

## Hard rules
Laptop only; no ssh/scp/rsync; no network (except the papers agent: public web for papers only, generic queries);
no git writes; no gh; write only in your own folder; never use other teams' code; never print raw rows beyond 2 lines;
if a tool call is blocked, stop and report.

## Deliverable
`IDEAS.md` in your folder: ranked ideas, each = precise implementable rule (inputs: cumulative feedback, catalogue
validity, row time; must run inside predict() in < 60 s for 75k rows), emulated-round-2 numbers vs the shipped rule
with SEs, and the probe script path. Final message <= 20 lines. Report by 17:15 Dublin; send the best idea earlier if
it is clearly above +2 points on the lower bound.

## UPDATE 16:50 — wave 2 (mode 4 = best response is built and testing; these agents improve it)
- Mode 4 code = C:/Users/luka/Documents/Huawei/wt_r1final/venue/solution/bestresp.py (read-only; copy into your folder
  to modify). Its evaluation harness, numbers and calibration method: .../scratchpad/r2disc/bestresp/ (IDEAS.md,
  emu.py, score.py, calib.py, calib2.py, est.py, robust.py, validate.py). Reuse them so numbers are comparable.
- Mode 4 at T=4: head-to-head +20.7 (SE 4.8), LB 47.8 vs shipped 53.7, calibrated estimate +2.8 (SE 0.4).
- Deliverable for wave 2: a DROP-IN replacement bestresp.py (same pick() signature, numpy+pandas only, <= 60 s on
  175k events / 75k rows single-thread on the laptop) + IDEAS.md with emulated numbers vs CURRENT mode 4 and vs
  mode 2 (head-to-head exact, LB, calibrated estimate, SEs, both user halves). Report by 17:50 Dublin at the latest;
  if nothing beats current mode 4 robustly, say so plainly.
