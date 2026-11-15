# D: round-3 build stress tests (run-it), loop 'luka', 15 Nov

Build: S/r3test2/miss.zip. Zips: D/zips/R3.zip (config as briefed), D/zips/R3A.zip (R3 + alt_hits ec17/80aa).
Files solution.py reads: catalog.csv (+catalog.parquet for dtype only), x_pred.csv, **feedback.jsonl** (not feedback_long.*),
round_config.json. Each case in D/inputs/<case>/ rewrites these consistently (parquet regenerated, round_config window/rows/sha
updated, unchanged files hard-linked; feedback_long.* left out because nothing reads it).
Each case x config was run twice: D/code/_run.py (predictions -> D/runs/p_*.csv, log_*.txt) and venue/solution/check_local.py
(VENUE_WORK=D/work; chk_*.log/json). Analysis: D/code/analyze.py -> D/runs/analysis.json. Builder: D/code/build_cases.py.

## Result: no defects that break a run. All 20 runs CHECK PASS. No '!!' lines and no Traceback anywhere.

| case | cfg | rows | dup | off-cat | invalid (item valid elsewhere) | invalid, no valid item exists | wall s (run / check) | r3 rules: warm changed / new-user rows | notes |
|---|---|---|---|---|---|---|---|---|---|
| c0 base (r2 input) | R3 / R3A | 75000 | 0 | 0 | 0 | 0 | 24.4 / 27.2, 25.4 / 28.2 | 12660 / 10020 | R3A alt_hits changes 812 rows |
| c1 every clicked item expires at x_pred start (5309/8006 items) | both | 75000 | 0 | 0 | 0 | 0 | 26.9 / 27.7, 25.4 / 25.7 | 0 / 0 | **degenerate: all 75000 rows get ONE item** (finding 1) |
| c2 new-user #1 expires +12 h, #2 +36 h | both | 75000 | 0 | 0 | 0 | 0 | 25.8 / 26.4, 24.7 / 26.1 | 12314 / 10020 | new users: #1 before 12 h (100 %), #2 from 12-36 h (100 %), #3 (ec17) after 36 h; 0 rows with an expired top item. Correct |
| c3 50 % of x_pred users renamed to unseen ids | both | 75000 | 0 | 0 | 0 | 0 | 22.9 / 24.5, 20.7 / 20.4 | 6474 / 42255 | all 42255 new-user rows got the prev-round item (#1 while valid, then #2) |
| c4 empty feedback.jsonl + 120-row x_pred | both | 120 | 0 | 0 | 0 | 0 | 1.0 / 1.1, 1.4 / 1.2 | (no 'r3 rules:' line) | r3 rules skipped when there are no events (expected; build-time popular.json used: 2 items, 81 % one) |
| c5 5 % of x_pred rows after every valid_to | both | 75000 | 0 | 0 | 0 | 3750 (unavoidable) | 21.3 / 23.8, 22.1 / 23.3 | 12019 / 9530 | the 3750 rows have no valid item at all; Guard 'none_valid' 3750; not a bug |
| c6 20 % of feedback items renamed off-catalogue; +500 catalogue items never in feedback | both | 75000 | 0 | 0 | 0 | 0 | 21.3 / 22.4, 21.4 / 22.6 | 13000 / 10020 | R3A alt changes 1834 rows |
| c7 round-3 scale: feedback x2 (copy +7 d, new event_ids), catalogue/x_pred/window +7 d, new rowids | both | 75000 | 0 | 0 | 0 | 0 | 30.1 / 30.5, 27.2 / 26.1 | 12660 / 10020 | picks identical to c0 row-by-row (0 diffs); r3 rules 2.2 s; first batch 8.9 s |
| c8 alt_hits items removed from catalogue | both | 75000 | 0 | 0 | 0 | 0 | 22.6 / 21.6, 21.5 / 22.5 | 12750 / 10020 | 0 rows yield an alt item; R3A == R3 (alt_hits safely inert) |
| c9 extra: 50 % / 90 % of clicked items expire | R3 | 75000 | 0 | 0 | 0 | 0 | 20.9, 21.1 | 10248 / 1205 | lane A copes: all picks 'model', 1818 / 485 distinct items |

Max wall 30.5 s (flag threshold 60 s, limit 240 s).

## Findings
1. **Degenerate fallback when every past-clicked item has expired (c1). Not a crash: output stays valid, quality drops.**
   Guard picks: model 0, fallback 75000, so all 75000 rows get the same single item.
   Cause: lane A takes the model's top `k_model`=50 candidates *before* the validity filter (solution.py line 1153
   `cand = m.candidates(hs, int(self.s["k_model"]))`). The k_pop extension filters validity only *inside* the top
   `top_m`=256 popularity items (line 1156 `top = self.state[0][: int(self.s["top_m"])]`). When every one of those is
   expired, score_rows returns [] and every row falls back to the sweep's single best valid item (`_set_popularity` ->
   `first_valid_by_time`). Repro: `python D/code/build_cases.py c1_clicked_expired`, then run R3.zip on D/inputs/c1_clicked_expired.
   Relevance: low. At 50 % or 90 % expiry (c9) lane A still scores every row. The problem needs almost total catalogue turnover.
   A fix, if wanted (not made): make the k_pop slice over valid items, e.g. raise top_m or filter validity before truncating.
2. The brief named the new-user top item wrongly. On round-2 input the actual #1 is itm_26ec3536... (4749 clicks; it expires at
   1736910800, 27 h into round 2). itm_034de... is #2 (4086). c2 expired both of them, and the fallback down the ranking was correct.
3. With empty feedback (c4) there is no 'r3 rules:' log line, because the rules only run when events exist. This is expected, not a defect.
