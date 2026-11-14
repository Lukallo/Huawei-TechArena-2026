# BRIEF_COMMON (night loop, Adarsh). Numbers updated each round.

## The situation
- Game: each round x_pred has 75,000 rows (5,000 users x 15). ~15 teams each offer ONE valid catalogue item per row. The user sees the pooled slate (duplicates merged, ~4.7 items) and clicks one or none. Score = 100 x P(our item is the clicked one | slate has a click). Every team offering the clicked item gets full credit. Rounds are averaged. Invalid item (outside [valid_from, valid_to)) = 0. 240 s, CPU, no network.
- Standing after round 1: us 8th 27.17; 6th 29.93; 1st 38.05. Goal top 6: about +0.9/round over 6th. Low-downside gains first; never risk a 0 round.
- Shipped round 2: mode 4 `rival` (user's most-clicked valid past click; may switch to an item rivals offered on > 50 % of the user's slates).
- Round-3 policy (GO, branch adarsh/r3-combined @ 922ce245): {"reoffer_recent": 4, "br_mode": "rival", "br_rival_thr": 0.7, "tie_decay": 0.95, "tie_consensus": 0} (+ alt_hits optional). Code: C:/ta/night-adarsh/venue/solution/bestresp.py (pick()), solution.py. Emulated ~52-56 realised.
- Ceiling: same user, identical slate repeats the same click only 52-54 % of the time; realistic ceiling ~57-62.
- Rounds left: R3 Sun 10:00-13:00, R4 Sun 14:00-16:00 UTC.

## Anchor (every probe reports a paired difference against the round-3 policy)
- Shipped rule (most-clicked valid past click, tie -> most recent), T=4: on-slate 93.06 %, LB 53.69 (phase2/r2disc/bestresp/IDEAS.md).
- Round-3 policy (rival thr 0.7 + tie_decay 0.95), REPRODUCED by Robin r0: T=4 on-slate 93.78 / os 57.58 / LB 54.00 (dLB vs anchor +0.31, SE 0.26); T=3 93.62 / 56.01 / 52.44 (+0.76, SE 0.26). Nulls ~0 (sign-flip placebo sd 0.25 = bootstrap SE).
- Ready-made harness (use it, don't rebuild): C:/ta/night-adarsh/phase2/loop/night-adarsh/r0/robin/HARNESS.md — ev.pkl, emu_r3.py (`metrics()` gives paired dLB with SE), bestresp_r3.py, rows_T{1,2,3,4}.0.pkl per-row tables. Import from there; don't write into that folder.
- Error map: r0/robin/ERRORMAP.md.

## Data (absolute paths, read-only; never copy into git)
- Round-1 input: C:/ta/data/r1in/ (catalog.csv/parquet, feedback.jsonl, feedback_long.*, x_pred.*, round_config.json)
- Round-1 labels + our round-1 offers: C:/ta/data/r1lab/ (phase-2-round-1-labels.csv.gz, r1_ours_submitted_model_r1sf.csv)
- Round-2 input (feedback is cumulative: pre-round + all round-1 pooled events): C:/ta/data/r2in/
- Our round-2 offers: C:/ta/data/r2ours/r2_ours_submitted_model_r2riv.csv (final), plus r2ad/r2alt/r2m4 variants
- Round-2 labels: NOT YET AVAILABLE.

## Harness to reuse (copies; Luka's hard-coded paths S=/I= must be repointed)
- C:/ta/harness/phase2/r2disc/bestresp/{core,emu,score,est,calib,validate}.py — emulation: history = events before day T, test = clicked round-1 rows on/after T. Reports on-slate share, on-slate score, LB (off-slate pick = loss), h2h, calibrated estimate. R0 = 1736380800.
- C:/ta/harness/phase2/r2disc/r2policy/build.py — builds the per-user event lists (needs labels joined to our r1 offers).
- C:/ta/harness/phase2/r3prep/{review_r2,make_own_prev}.py; C:/ta/harness/nihal/{review_round,profile_round}.py
- Other r2disc subfolders (ceiling, pick, rivals, nohist, ...) have IDEAS.md files with dead ideas and numbers.

## Bars (points on the 0-100 scale)
- Metric: paired difference vs the round-3 policy, splits T=3 and T=4. Report on-slate share, LB, h2h, user-bootstrap SE.
- Probe bar (finder -> queue): dLB >= +0.2 at >= 2 SE on the select split.
- Lever PASS (executor): dLB >= +0.3 pooled at >= 2 SE, positive on both splits, shuffled/random control within 1 SE of 0, selected on one split and confirmed on the other; count variants tried and discount.
- Bomb: >= +2.0 at >= 3 SE on both splits, replicated by a second executor.
- Safety: LB must not be negative. A gain only in h2h or only in a calibrated estimate is a BET: report gain, SE, P(gain>0), worst plausible case.
- Under 2 SE is noise. Leak rule: fit only on events strictly before the held-out time; never use a test row's own outcome; features computable at x_pred time.

## Limits
- Write only in your own folder (given in your brief). One heavy job at a time, < 3 GB RAM, < 15 min each; about 45 min of work total. Long jobs: write a script, run it in the background with output to a log and a done-marker file.
- The machine has ~3 GB free RAM: load only the columns you need; prefer parquet.

## Hard rules
No git writes. No GitHub issues/comments. No venue VM (no ssh/scp/rsync). No submissions. No other teams' code or files. No network except public papers with generic queries. Never print more than 2 raw data rows. No leaks. Don't kill processes you didn't start. Don't edit anything under C:/ta/night-adarsh except your own folder. If a tool call is blocked, stop and report it.

## Report
<= 15 lines: numbers with SEs, file paths. Details stay in your folder.
