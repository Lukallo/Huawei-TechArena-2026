# Fresh-eyes brief (blind on purpose)
Limits, hard rules and report format: C:/ta/night-adarsh/phase2/loop/night-adarsh/BRIEF_COMMON.md sections "Limits", "Hard rules", "Report" bind you. Ignore its policy/anchor sections.

## Task
Each round x_pred has 75,000 rows (5,000 users x 15). ~15 teams each offer ONE valid catalogue item per row. The user sees the pooled slate (duplicates merged, ~5 items) and clicks one or none. Official score = mean over rows of P(our item is the clicked one | slate has a click) x 100 (equal weight per row); every team offering the clicked item gets full credit. Invalid item (outside [valid_from, valid_to)) = 0. 240 s CPU, no network. Rounds averaged. Remaining: round 3 (now, its feedback = pre-round + rounds 1-2 pooled events) and round 4 (feedback adds round 3).

## Scores
Round 1: us 27.17 (8th); 6th 29.93; 1st 38.05. Round 2: us 48.53 official (realised 42.40 on clicked rows). Goal: top 6.

## What's built (round-3 candidate, PR #151, copy at C:/ta/r3build/venue/solution/)
Known users with a valid past click: offer the past click ranked by `missdecay` (click count with a penalty for times it was shown and not clicked since). New users: the item clicked by the most distinct users in the previous round (`new_user_item prev_round`). Users with history but no valid past click: lane A (a LightGBM scorer). Optional: `alt_hits`, `warm_early_h` 36 (first 36 h use a stronger miss penalty; C:/ta/r3early/venue/solution/).
Replay on round-2 labels: this config 50.74 realised (+6.20 official over our round-2 submission).

## Data
Round-2 input C:/ta/data/r2in/ (feedback.jsonl = pre-round + round-1 pooled events; catalog; x_pred; round_config.json), round-2 labels C:/ta/data/r2lab/phase-2-round-2-labels.csv.gz (cut to the round window), our round-2 offers C:/ta/data/r2ours/r2_ours_submitted_model_r2ad.csv. Round 1 equivalents: C:/ta/data/r1in/, C:/ta/data/r1lab/. Replay kit: C:/ta/r3build/phase2/r3prep/ (score_round.py, sweep.py; README.md).

## Dead (don't redo without a new angle; say what it is)
C:/ta/night-adarsh/phase2/loop/night-adarsh/DEAD.md; and `git -C C:/ta/night-adarsh show origin/luka/night-loop:phase2/loop/night-luka/DEAD.md`.
