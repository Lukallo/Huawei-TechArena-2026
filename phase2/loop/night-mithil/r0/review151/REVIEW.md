# Review of PR #151 (luka/r3-build @ 07c11c8; venue/solution identical to b572462, the VM tarball commit)
Written 2026-11-15 08:04 UTC. Reviewer: Fable subagent, Mithil's night loop. All files in this folder.

## Verdict
No defect found in _r3_rules / warm_rule / new_user_item that costs points or validity on the round-2 input or on a
round-3 emulation. One latent, pre-existing reader defect (D1) now matters more; two operational notes (D2, D3).

## Defects / risks, most severe first
D1 (latent, low probability, high cost; pre-existing in d664a8ca, solution.py:682-684 read_events). If ANY feedback line
   lacks a key (e.g. a no-click event written without "clicked_item" instead of null), the column map is re-picked from
   that line and the column stays None for every later line. Test v7: one line (no. 100,000 of 249,998) without
   clicked_item -> log "cols {... 'clicked': None}", "top previous-round items [] ... 0 new-user rows", valid past click
   on 44,969 rows instead of 62,687; 67,902 of 75,000 picks differ from the clean run. Output stays valid (0 dup, 0 invalid).
   Same mechanism with displayed_items (test v4): "warm_rule changed 0 rows" = silent mode 2.
   Rounds 1-2: all 174,998 lines carry all 5 keys, so this needs a schema change to fire.
   GO check: the "events:" log line must show all five cols non-None; "r3 rules" N > 0 and M = new-user rows.
D2 (operational). Defaults score 34.33 on round-2 labels vs 50.74 with the config (score_round.py). The runbook step-4
   one-liner only rewrites an existing config.json entry; nothing fails if the settings are not applied. The GO check
   "r3 rules: line present" covers it. Keep it mandatory.
D3 (minor). test_solution.py / check_local.py have no case with warm_rule / new_user_item / reoffer_recent on (grep: 0 hits).
   The rules were verified here by an independent re-implementation instead (below).
D4 (minor). The model still scores all 75,000 rows although 73,402 picks come from the precompute: wall 59 s on the
   round-3-size emulation (37.5 s on round 2), local 4 cores. Far below 240 s; a slow model falls back to the same picks.
D5 (minor). score_round.py needs feedback_long.csv unzipped (r2in ships .gz only here); its x_pred join matched 75,002 / 75,000
   (one duplicate (user, timestamp) pair), harmless.

## Checks
| check | result |
|---|---|
| test_solution.py from the copy (pr/) | PASS 28/28, 5 min 30 s (it writes its work dir to /root/e2e_logs/solution/test, its default) |
| defaults vs base d664a8ca, round-2 input, same model files | byte-identical (md5 d88d42ab... both), 75,000 rows |
| proposed config on round-2 input | 75,000 rows, 0 dup, 0 invalid, 0 not in catalogue, wall 37.5 s; byte-identical to analyst/r3_offers_r2.csv; 50.74 on labels (r2ad 42.40, +8.34 SE 0.51 realised) |
| independent re-implementation (indep.py: missdecay B(0.1,0.1), since/miss/shows, strict < row time, per-row validity, new-user ranking) | 61,610 / 61,610 warm rows and 10,020 / 10,020 new-user rows equal; 3,370 known-no-valid-click rows equal the base (lane A) |
| mid-round expiry | round 2: top item 87e0d5 expired mid-round; 7,726 of 10,020 new-user rows correctly moved to rank 2; 0 invalid |
| round-3 emulation dry3 (feedback + round-2 labels = 249,998 events, x_pred/catalogue +5 d, 1/7 rows new users) | 75,000 rows, 0 dup, 0 invalid, wall 59.2 s with model, 6.1 s without; indep.py 62,687 / 62,687 warm, 10,715 / 10,715 new; new-user item 78e6cd (3,674 clicks), as the risks note says |
| fallback path (no model files) | same picks as the rules (indep 100 %), so model missing/late keeps the rules |
| v1: last round's winner absent from the catalogue | falls to 3e94ad (2,313), 0 invalid |
| v4: 1/3 of lines without displayed_items, null users/timestamps, unknown clicked item, string list | no crash, 0 invalid; warm rule silently = mode 2 (D1) |
| v5 no feedback file, v6 empty file | 75,000 valid rows, all fallback, no crash |
| leakage | none found: only events strictly before the row time; new-user ranking uses feedback only |

## Not checked
The VM build/zip itself and its timing; a real round-3 input (catalogue churn, schema); the 'ratio' alternative and
warm_guard > 0 (read only, not run); bestresp / mode 4 (not in the proposed config); the official-scale +6.20 figure.
Model files reused from analyst/build/stage (trained locally on round-2 input, not the VM venv).
