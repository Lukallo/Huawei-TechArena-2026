# BRIEF_COMMON: night loop 'luka' (15 Nov 2026). Every agent gets this.

## Situation (current; supersedes playbook §1's round-3 GO line)
- Game: per round x_pred has 75,000 rows (5,000 users × exactly 15 rows over 5 days). Each of ~15 teams offers ONE valid
  catalogue item per row (valid_from <= t < valid_to). The user sees the pooled slate (duplicates merged, ~3.0 items in round 2)
  and clicks one or none. Realised score = share of clicked rows where our item is the clicked one (credit shared fully).
  The OFFICIAL score is best fit as the mean over ALL rows (incl. no-click) of the simulator's P(our item chosen | slate):
  official-scale gains are ~75 % of realised, consensus rows weigh ~1.4x, light/new users weigh more.
  240 s limit, CPU, no network. Invalid item = 0; duplicate rowid/off-catalogue = run stops.
- Standing: R1 8th 27.17 (6th 29.93). R2 we scored 48.53 official (realised 42.40); R2 top ~52.16. Goal: top 6.
- Round-3 policy (GO, read-only; branch luka/r3-build, PR #151, solution.py `_r3_rules`):
  {"reoffer_recent":2,"tie_decay":0,"warm_rule":"missdecay","new_user_item":"prev_round"} (+ optional alt_hits, +0.15)
  - warm users: among valid past clicks maximise num/(1+0.1*since) (num = c - 0.1*misses; numerator alone if <= 0), tie -> most recent
  - new users (no event at all): last 5 days' most-clicked item valid at the row time
  - known users with no valid past click: lane-A model's cold item
- ANCHOR (round-2 labels, exact on-slate scoring, our pick on the slate 99.8 %): r3 policy 50.74 realised (new 48.70, known 51.00);
  r2ad (submitted) 42.40; mode 2 42.87; official-scale estimate r3 policy 55.19 (r2ad 48.99).
- Error map (r3 policy, known users, round 2): misses 49 pts; 37.2 = user clicked a different own past click (mostly 1-click
  items); 5.7 = item never shown to the user; 4.2 = global top-10 hit never shown; 1.8 = shown, never clicked.
  70.7 % of clicked rows repeat a click the same user made earlier in the same round (in-round lock-in, unobservable).
  New users: 27 % hit on their 1st row -> 70 % by row 9+. Known no-valid-click users (3,370 rows): ~15.8 %.

## Data (absolute paths; read-only)
- C:/Users/luka/Documents/Huawei/phase-2-round-{1,2}-input/ (feedback_long.csv event_id,user_id,timestamp,itemID,clicked;
  catalog.csv itemID,valid_from,valid_to; x_pred.csv rowid,user_id,timestamp). Round-2 feedback is cumulative (incl. round 1).
- Labels: C:/Users/luka/Documents/Huawei/phase-2-round-{1,2}-labels.csv (same long format; join to x_pred on (user_id,timestamp)).
- Offers of the r3 policy on round 2: S/r3test2/p_miss.csv ; our submitted r2ad: S/r3test/p_r2ad.csv
  (S = C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad)
- Official-scale estimator (item-level GBM q over all rows): S/r3disc/official/cand3.py (wq2.pkl, evq2.pkl, load.py there).

## Tools (reuse so numbers are comparable)
- Python: C:/Users/luka/Documents/Huawei/Huawei-TechArena-2026/.venv/Scripts/python.exe (pandas numpy pyarrow lightgbm sklearn)
- C:/ta/night-luka/phase2/r3prep/score_round.py INPUT LABELS a.csv b.csv ... (realised, paired diff vs first, SE, halves, PASS flag)
- C:/ta/night-luka/phase2/r3prep/sweep.py BASE_ZIP INPUT LABELS OUTDIR configs.json (replays the real solution per config, ~45 s each)
  BASE_ZIP: S/r3test2/miss.zip (the r3 code; config.json gets replaced)
- Code to read (do not edit): C:/ta/night-luka/venue/solution/solution.py

## Bars (playbook §8, written before the test)
- Probe bar: paired diff >= +0.2 at >= 2 SE on the select split.
- Lever PASS: >= +0.3 pooled at >= 2 SE, positive on both splits (user halves md5(user_id)%2, AND early/late days), shuffled control
  within 1 SE of 0, selected on one split and confirmed on the other; discount for number of variants tried.
- Bomb: >= +2.0 at >= 3 SE on both splits.
- Off-slate picks count as a loss in the realised score (lower bound); report on-slate share of changed picks.
- Leak rule: features only from the round's INPUT; never the test row's own outcome.

## Hard rules
No git writes, no GitHub issues/comments, no VM (no ssh/scp/rsync/techarena-*), no submissions, no other teams' code/files,
no network except public papers with generic queries, never print more than 2 raw data rows, don't kill processes you didn't
start, write only in your own folder, one heavy job at a time (< 3 GB RAM, < 15 min), never edit solution.py or luka/r3-build.
If a tool call is blocked: stop that line of work, write BLOCKED in your RESULTS.md, carry on with something else.
