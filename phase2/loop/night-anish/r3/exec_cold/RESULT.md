# cold_items: offer a fixed list of items to never-seen users (executor, 14 Nov night)

Patch: `cold_items.patch` (unified diff against venue/solution @ adarsh/r3-combined 922ce245, `patch -p1` from the repo
root; dry-run applies cleanly). Touches `venue/solution/solution.py`, adds `venue/solution/cold_pick.py`.
Patched copies: `repo/venue/solution/`. No git writes made.

## Setting
`"cold_items": []` in SETTINGS (default OFF; picks identical to today). A list of item keys, best first. A row whose user
is not in the events (same test as cold_k / `seen_users`) gets the first listed item that is in the catalogue and valid
at the row's time; none valid -> today's pick. Also small fix: a list setting given by env `SOLUTION_<NAME>` is now parsed as
JSON (before it stayed a string; affects only env overrides of list settings, e.g. alt_hits).

How: `_precompute_cold` runs in the worker straight after the events are read (before popularity / histories / bestresp
/ model), filling `self.cold_key[row]`. Used on:
- model path: `score_rows` puts the key first (after cold_k, before alt_hits; alt_hits never touches cold users);
- every fallback path via `_ro_ranked`: early safe batches (once the events are read, ~2 s), model missing / failed /
  late / deadline, and `_rescue` after an exception.
- NOT covered: early batches yielded before the events file is read (events slower than early_s) and the "no events at
  all" case (seen set empty -> off, like cold_k). Then today's behaviour.
Every pick still goes through Guard.emit (dup rowid skip, catalogue + validity check).

## Checks (round-2 input $D/r2in, model trained by build_zip.sh here, python 3.13 / lightgbm 4.7.0, not the VM venv)
GO config `{"reoffer_recent": 4, "br_mode": "rival", "br_rival_thr": 0.7, "tie_decay": 0.95, "tie_consensus": 0}`.
- test_solution.py (patched solution.py, cold_items off): SOLUTION TESTS PASS 28/28 (2 m 40 s).
- check_local, cold_items OFF: CHECK PASS 75000/75000, invalid 0, dup 0, not-in-catalogue 0, first batch 20.7 s, wall 44.3 s.
- check_local, cold_items ON [0778e6cd, 6c3e94ad]: CHECK PASS 75000/75000, invalid 0, dup 0, not-in-cat 0, first batch
  21.0 s, wall 44.7 s. Log: 10020 cold rows, 10020 get a listed item; 10020 via model path.
- no model (model_* removed), ON: CHECK PASS 75000/75000, invalid 0, dup 0, wall 19.9 s; "MODEL UNAVAILABLE"; cold_items
  rows 10020 via fallback path. (no model, original solution.py: CHECK PASS, wall 20.2 s.)
- late model (hook LOAD_DELAY_S=60, SOLUTION_EARLY_S=25), ON: CHECK PASS 75000/75000, invalid 0, dup 0, wall 105.3 s;
  7168 rows yielded early; cold_items rows 9057 model path + 963 early fallback = 10020.

## Pick dumps (nihal/dump_preds.py, 75,000 rows each)
- patched OFF vs original solution.py (same model, GO config): identical on 75000 / 75000 rows.
- ON vs OFF: 10020 rows change, all 10020 cold (13.4 % of rows); 0 warm rows change.
  Cold picks today: efb34042 7794, 6c3e94ad 2226 (0778e6cd 0). ON: 0778e6cd on all 10020 (valid all window).
- no-model ON: cold rows all 0778e6cd (10020 / 10020).

## cold_pick.py on round 2 (what it would say for round 3; NEW_IN = r2in since the round-3 catalogue isn't out yet)
`python venue/solution/cold_pick.py $D/r2in $D/r2lab/phase-2-round-2-labels.csv.gz --prev-in $D/r2in --split-day 3`
(2.7 s). Round 2: 668 cold users, 3899 clicked cold slates, only 5 items on them (>= 200 slates):

| item | slates | wins | share (SE) | days 1-3 | days 4-5 | valid share of new rows |
|---|---|---|---|---|---|---|
| itm_034de95054a99da3614748f30778e6cd | 3889 | 1872 | 0.481 (0.008) | 0.407 | 0.665 | 1.000 |
| itm_26ec3536f5917e5e62dce7312387e0d5 | 1406 | 417 | 0.297 (0.012) | 0.297 | - | 0.228 |
| itm_80aaf0d0c7b07f6e4f37baa26c3e94ad | 3899 | 846 | 0.217 (0.007) | 0.234 | 0.174 | 1.000 |
| itm_ec1704e050af0e1a5138d716efb34042 | 3315 | 552 | 0.167 (0.006) | 0.178 | 0.106 | 0.777 |
| itm_7ad0c193ba7c002a8af2147ae346987b | 1738 | 212 | 0.122 (0.008) | 0.139 | 0.112 | 1.000 |

Output: `{"cold_items": ["itm_034de95054a99da3614748f30778e6cd", "itm_26ec3536f5917e5e62dce7312387e0d5", "itm_80aaf0d0c7b07f6e4f37baa26c3e94ad"]}`.
Caveats: the validity column here is against round 2's catalogue; for round 3 run it with NEW_IN = the round-3 input
folder (--prev-in r2in keeps round 2's window and seen users). The share is a win share on POOLED slates where we offered
efb34042/6c3e94ad; how 0778e6cd does when WE offer it (and what rivals put next to it in round 3) is untested. With
--prev-window instead of --prev-in, cold = no label event before the window start (same result on round 2).
The script uses pandas (+ numpy, which pandas brings).

Files: zips `zips/{today,off,on,on_nomodel,today_nomodel}.zip`, logs `checks/*.log`, picks `preds/*.csv`,
test log `work/test1.log`.
