# Discovery run 12 common brief (15 Nov, round-4 prep). Coordinator: Nihal's Claude session.

Machine: Windows laptop, 12 cores, ~18 GB free RAM, shared by 3 agents. Use the Bash tool (Git Bash). Python:
`C:/Users/reddy/OneDrive/Desktop/Huawei/.venv/Scripts/python.exe` (pandas 3.1, numpy, pyarrow, lightgbm 4.7).
Each job under 4 GB and under 10 min; one heavy job at a time. **Hard stop: report by 12:50 UTC** (check `date -u`).
Load parquet, not CSV (the CSVs are 700 MB).

## The task (Huawei TechArena 2026, Phase 2 final, today)
- Each round the organisers give `x_pred` (rowid, user_id, timestamp). For every row we output ONE item from the
  catalogue, valid at row time (`valid_from <= t < valid_to`). Invalid item = 0; duplicate rowid / off-catalogue stops the run.
- **Score per row = P(our item is the one chosen | the user clicks on the pooled slate).** Pooled slate = the set of items
  ALL teams (~15) offered for that row, duplicates merged; every team offering the chosen item gets full credit.
  Organiser hint: "scored on a probability, not guessing the exact item" -> expected share.
- 240 s incl. model load, CPU, no network. Rounds 3 and 4 count double.
- **Round 4 runs 14:00-16:00 today.** Its input will look like round 2's: feedback = round-3 organiser logging
  (2.0M 3-item slates, 6-8 Jan) PLUS ~400k round-3 game events (pooled slates of all teams, 9-13 Jan, 1-9 items).
  x_pred probably 13-18 Jan, ~400k rows, ~80 % of users with round-3 game history. Feedback has NO team column.
- Organiser hints for round 3/4: (1) "displayed slates in feedback are everyone's"; (2) scored on a probability;
  (3) "best item per user and time, not best item overall"; (4) anytime/watchdog.

## Data (read only)
- Round 3 input: `C:/Users/reddy/OneDrive/Desktop/Huawei/phase-2-round-3-input/` (feedback_long.parquet: event_id,
  user_id, timestamp, itemID, clicked; x_pred.parquet; catalog.parquet; round_config.json). 2.0M slates, 6-8 Jan,
  5.5 % click rate per slate. No round-3 labels yet (released ~13:00).
- **Round-4 analogue = round 2**: `C:/Users/reddy/OneDrive/Desktop/Huawei/work/disc12/shared/venue_data/round-2/`
  (input: feedback = round-1 logging 6-8 Jan + round-1 pooled game slates 9-13 Jan, detect game slates by
  `timestamp >= 1736380800`; labels csv.gz = the round-2 pooled slates + clicks). Round 1 labels:
  `.../shared/venue_data/round-1/phase-2-round-1-labels.csv.gz`. Our submitted round-2 picks: `r2_ours_submitted_*.csv`.
- Harness and code: `.../work/disc12/shared/phase2/r3new/` (h3/harness3.py = CTR-when-shown replay on round-3
  feedback; r4fast/solution.py = round-4 candidate; r4plan/ = Luka's round-4 decision kit, cut replays, make_fake_r4.py).

## Facts and scores so far
- Round 3 feedback: re-click of a past click when re-shown decays with time since that click: 0-3 h 24 %, 3-6 h 18 %,
  6-12 h 11 %, 12-24 h 6.4 %, 24-48 h 4.7 %, 48-72 h 4.0 %; fresh item ~0.75-1.85 %. Shown-not-clicked: 0.65 %.
  Most recent past click 5.6 % CTR on day 2. Click rate decays steeply from window start (39 % first 4 h, ~2 % later).
  Item appeal flat. No time-of-day context. 0.31 % of clicks are repeats. 14.6 % users zero clicks.
- Round-3 rolling replay anchor (submitted rule): 6.77 % (SE 0.92), power low (~400-800 matches).
- Round 2 (game): re-offer the most recent valid past click beats everything; learned rankers -0.65..-6.9;
  deviating from the item rivals converge on loses (-12.9 h2h). Realised share round 1 0.249.
- **Shipped round 3 (r3c):** warm = most recent valid past click; cold = most-clicked whole-window item not shown to user.
- **Round-4 candidate (r4fast):** r3c + optional missdecay warm rule (num = c - m*(shows-c), /(1+d*since)), warm_early_h,
  NU_WINDOW_DAYS cold ranking over the game window. Luka's kit decides among L1/MD/MDE/MDS/MC/L1B on round-3 labels.

## Dead (don't re-propose)
SASRec starter and SASRec+features (-27 fair test; level as cold-only); learned past-click rankers (r1->r2 blind -0.65..-6.9);
lambdarank lane A; VENUE_SHORT_FIXED; lane A vs CTR (split-dependent); time-local cold item (hint 3, -0.50+-0.20);
tie_decay / mode 3 on real r2; 171 override rules on top of mode 2 (h2h selection artefact); rival-consensus tie-break
(#147, needs game history - only re-test with round-3 game); valid_to tie-break; rotation across a user's rows;
MF-MNL priors; diffusion; refit missdecay constants on round-3 logging (identical picks); zero-click user tweaks.

## Taken (don't duplicate)
Luka r4plan configs D1/D2 (warm rule choice, cold item from round-3 game) and r4fast watchdog; Adarsh user types /
two-pass routing (hints 2-4); Shaurya co-click candidates for stale past clicks; Mithil lane A refits; Anish cold users.

## Bars
- **Bomb:** >= +1.0 share point per row (or >= +0.03 slate_acc) over the shipped rule on a held-out time split, z >= 3,
  both user halves positive, shuffled control ~0.
- **Lever:** >= +0.3 share points (or +0.005 slate_acc) at z >= 2, both halves positive, downside small.
- Below 2 SE is noise. Write the pass bar in your log BEFORE running the confirming test.

## Hard rules
- No git commands that write. No VM (no ssh/scp). No submissions. No other teams' code. No GitHub writes.
- Write only inside your own folder. Leak-free: fit strictly before held-out time.
- Every claim gets a number with an SE. If a tool call is blocked, stop and report.
- **Report (<= 15 lines):** per hypothesis: what, number +- SE, halves, control, PASS/FAIL. For each PASS, also write
  `ISSUE_<n>.md` in your folder: a self-contained GitHub issue body (title line `[bomb] ...` or `[lever] ...`, evidence
  with SEs, the pre-written bar, where the change goes in r4fast/solution.py, the probe script path). The coordinator posts it.
