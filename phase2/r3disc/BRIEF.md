# Round-3 discovery brief (14 Nov ~22:20 Dublin). Round 3 runs Sun 10:00-13:00; findings needed by ~01:00.

## Game (unchanged)
Each round: x_pred = 75,000 rows (5,000 users x 15 rows over 5 days). ~15 teams each offer ONE item valid at the row
time; the user sees the POOLED slate (duplicates merged) and clicks one or none. Score = 100 x P(our item == clicked |
slate clicked); every team offering the clicked item gets full credit. Final = average of 4 rounds.

## Results so far
Round 1: we 27.17 official (8th). Round 2: we 48.53 (field 41.8-52.2; best "What?!" 52.16). Overall 8th, 37.85; 6th 37.94.
Our round-2 submission `model_r2ad`: user's most-clicked valid past item (tie: decayed recency), switch to a
rival-offered item via a choice model if gain >= 0.10 and rival share > 0.7, hits for no-history users.
REALISED on round-2 labels (exact): ours 42.40 % of clicked slates; plain mode 2 (most-clicked, tie most recent)
would have scored 43.02 (+0.62 ± 0.16). New users 16.8 %, known users with no valid past click 22.6 %.

## What the competition did (round 2 vs 1)
Distinct items per slate 4.74 -> 3.04. Share of slate entries that are the user's most-clicked past item 4.6 % -> 24.2 %.
Round-2 winners on clicked slates by item class (win rate when present / share of winners): most-clicked past 49.4 % / 38 %;
OTHER past click (not most-clicked, not most-recent) 30.5 % / 30.5 %; most-recent past 31.8 % / 9.3 %; never shown to
user 28.8 % / 9.7 %; consensus top-2 items 14.1 % / 10.8 %; shown-never-clicked 13.8 % / 1.7 %.

## Data (read-only, laptop)
- Round-2 input: C:/Users/luka/Documents/Huawei/phase-2-round-2-input (feedback.jsonl = pre-round + round-1 pooled events)
- Round-2 labels: C:/Users/luka/Documents/Huawei/phase-2-round-2-labels.csv (long event_id,user_id,timestamp,itemID,clicked;
  includes all earlier events; round-2 window [1736812800, 1737244800); one event per x_pred row, join on user_id+timestamp)
- Our round-2 offers: C:/Users/luka/Documents/Huawei/wt_data2/venue_data/round-2/r2_ours_submitted_model_r2ad.csv (rowid,itemID)
- Round-1 equivalents: phase-2-round-1-input, phase-2-round-1-labels.csv, venue_data/round-1/r1_ours_submitted_model_r1sf.csv
- Round-3 feedback will = pre-round + round-1 + round-2 pooled events (~250k events).
- Code (read-only): C:/Users/luka/Documents/Huawei/wt_r3 (venue/solution/solution.py, bestresp.py); prior work and harnesses:
  .../scratchpad/r2disc/ (bench/bench.py, calib_br/, etc.; phase2/r2disc/ on branch luka/r3 has the write-ups).
- Env: source C:/Users/luka/Documents/Huawei/Huawei-TechArena-2026/.venv/Scripts/activate ; PYTHONUTF8=1.

## Scoring (honest)
A pick is scored EXACTLY when it is on the realised slate (merged duplicates don't change the slate). Off-slate picks:
unknown outcome; report on-slate share, on-slate score, lower bound (off-slate = loss), and an estimate only with a
stated calibration. Select rules on one part (user half / days), confirm on the other; user-bootstrap SEs. For round-3
relevance, also test in an emulation: history = round-2 input + round-2 events before day T, test = round-2 rows after T.

## Hard rules
Laptop only; no ssh/scp/rsync; no network; no git writes; no gh writes (read-only gh is fine); write only in your folder;
never use other teams' code; never print raw rows beyond 2 lines; if blocked, stop and report.

## Deliverable
IDEAS.md in your folder: findings with numbers + SEs, ranked implementable round-3 rules (inputs: cumulative feedback,
catalogue validity, row time) with exact on-slate evidence and emulation numbers vs plain mode 2, and probe scripts.
Final message <= 25 lines.
