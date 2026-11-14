# Round-3 pipeline readiness (r3prep), 14 Nov

Base: `wt_r1final` @ fc63d05c (`venue/solution/solution.py`, `bestresp.py`, `own_prev.json`), which is what
`model_r2m4.zip` shipped. The zip's `solution.py` matches the worktree except for CRLF line endings, and its `bestresp.py` is byte-identical.
The worktree was not edited. Everything below is in this folder. Env: `.venv` activated, `PYTHONUTF8=1`.

## Files

| file | what |
|---|---|
| `bestresp.py` | **Drop-in replacement** for `venue/solution/bestresp.py` (diff vs `orig/bestresp.py`, +7 lines). (1) `MIN_TRAIN = 500`: if the feedback has fewer than 500 pooled clicked events, `pick()` prints one plain stderr line (`bestresp: N pooled clicked events (< 500): no best response, caller keeps mode 2`) and returns `{}`, where before it raised IndexError in `_clogit`. (2) A diagnostic stderr line `bestresp: own_prev covers X/Y pooled events`. In round 3 it must read 150000/150000; 75000/150000 means own_prev is missing round 2. (3) The POOLED_FROM comment now says rounds 1, 2, ... (the value is unchanged). Picks are otherwise unchanged. |
| `make_own_prev.py` | `make_own_prev.py ROUND_INPUT_DIR ROUND_LABELS_CSV OURS_CSV OLD_OWN_PREV OUT_JSON` (`OLD_OWN_PREV` may be `-`). It maps x_pred rows to label events by (user_id, timestamp), using only labels inside the x_pred time range. It merges the result into the old own_prev by event_id and writes compact JSON in the same format. It exits 1 if any row is unmapped or mapped twice. Duplicate (user, ts) keys (round 1 has one pair) are paired in order, and a pairing that puts our item on the slate is preferred. |
| `review_r2.py` | `review_r2.py LABELS_CSV OURS_CSV ROUND_INPUT [--own-prev JSON] [--no-br] [--boot 200]`. Prints the realised score and splits it by warm vs cold, mode-4 switched vs kept mode 2, and switched-to class ('added' = no rival ever offered it on the user's earlier pooled slates; 'rival<=50%'; 'rival>50%'). For switched rows it also gives the mode-2 counterfactual (exact when the mode-2 item was on the realised slate anyway). It then gives hit rate by slate size vs 1/size, and a reproduction line (ours == recomputed mode-4 pick). All splits have user-bootstrap SEs. |
| `orig/` | Untouched copies of the worktree's `bestresp.py` and `solution.py`, kept for diffs and tests. |
| `tests/test_pick.py` + `test_pick.log` | Task 1: original vs patched `pick()`. |
| `tests/make_synth_r3.py`, `tests/run_predict.py` | Task 3: builds the synthetic round-3 input, and runs an in-process predict that reports wall time and Windows peak memory. |
| `tests/*.log` | Logs of every run quoted below. |

`solution.py` needs **no change**. It already treats `{}` from `pick()` as "mode 2 for all rows" and logs a plain line in that case.

## 1. bestresp robustness: PASS
`python tests/test_pick.py C:/Users/luka/Documents/Huawei/phase-2-round-2-input C:/Users/luka/Documents/Huawei/wt_r1final/venue/solution/own_prev.json` (log: `tests/test_pick.log`)
- (a) Sample like check-submission's (120 rows, 240 events, all < 1736380800): the original raises `IndexError: index 0 out-of-bounds in maximum.reduceat [0, 0)`. The patched version returns `{}`.
- (b) Pre-round + 300 pooled events (143 clicked) returns `{}`. Pre-round + 2000 pooled events (843 clicked) fits and returns 3573 picks with no error.
- (c) Real round-2 input with the worktree `own_prev.json`: the dicts are **identical** in modes model, rival and shipped (61610 picks, about 11 s).
- End to end (shipped zip contents in `tests/stage_r2orig`, the same with the patched bestresp in `tests/stage_r2new`, run via `tests/run_predict.py`):
  - On the 120-row sample, the original logs `!! bestresp failed (IndexError ...); reoffer mode 2 instead`. The patched version logs `bestresp: 0 warm rows picked from 240 events, own_prev yes`. Both give 120 rows with identical lane-A + mode-2 output (`tests/sample120_*.log`).
  - On round-2 input, the patched predictions are **byte-identical** to the shipped ones, and the shipped ones are byte-identical to `r2_ours_submitted_model_r2m4.csv` (`tests/mem_r2*.log`).

## 2. POOLED_FROM / own_prev for round 3: PASS
- Round 1 is not hard-coded anywhere else. `POOLED_FROM = 1736380800` is a lower bound only (ts >= round-1 start), so round-2 events count as pooled. A grep of solution.py and bestresp.py finds no round constants or windows. `lastday`/`hits` use tmax and the data.
- The one real dependency is own_prev. The `d[4]` "rival-offered" count and `f_pool` exclude our own item only for events listed in own_prev. Without round-2 entries, our round-2 offers would count as rival offers and inflate `f_pool`. The new coverage line makes this visible.
- Round-1 test: `python make_own_prev.py C:/Users/luka/Documents/Huawei/phase-2-round-1-input C:/Users/luka/Documents/Huawei/phase-2-round-1-labels.csv C:/Users/luka/Documents/Huawei/wt_data2/venue_data/round-1/r1_ours_submitted_model_r1sf.csv - tests/own_prev_r1_repro.json`
  gives 75000 entries, exit 0, **byte-identical** to the worktree `own_prev.json` (md5 80c901f900c1c05d8ad2b50ac5bc9fe2).
  Merging onto the existing own_prev is idempotent and byte-identical. 8 of 75000 events don't have our item on the labelled slate; the existing file has the same 8, and they are reported as info only.
- Merge test: round-1 labels and offers shifted +5 days with new event_ids, merged onto the round-1 own_prev, give 150000 entries. That equals the expected synthetic own_prev (`tests/test_make_own_prev.log`).
- **Tonight, once round-2 labels exist:**
  `python make_own_prev.py C:/Users/luka/Documents/Huawei/phase-2-round-2-input <ROUND2_LABELS_CSV> C:/Users/luka/Documents/Huawei/wt_data2/venue_data/round-2/r2_ours_submitted_model_r2m4.csv C:/Users/luka/Documents/Huawei/wt_r1final/venue/solution/own_prev.json own_prev_r3.json`
  - Expect `rows without a label event 0`, exit 0 and about 150000 entries. Ship it as `own_prev.json` next to the patched `bestresp.py`.
  - Tomorrow the run log must show `own_prev covers 150000/150000` (or whatever the true pooled count is). If round-3 feedback event_ids differ from the label event_ids, this is where it shows.
- **Pitfall:** `build_zip.sh` writes `config.json = {"settings": {}}`, and `solution.py`'s default is `reoffer_recent: 0`. The shipped r2m4 zip's config.json is `{"settings": {"reoffer_recent": 4}}`. The round-3 zip needs the same edit, or the default changed.

## 3. Scale test (round-3 size): PASS, far below 240 s
`python tests/make_synth_r3.py C:/Users/luka/Documents/Huawei/phase-2-round-2-input C:/Users/luka/Documents/Huawei/wt_r1final/venue/solution/own_prev.json tests/synth_r3`
- Input: 249998 events (round-2 feedback plus 75000 round-1 pooled events shifted +5 days with new ids), x_pred and catalogue shifted +5 days, and a 150k-entry own_prev.
- Zip: shipped r2m4 contents + patched bestresp + 150k own_prev (`tests/r3synth.zip`; MANIFEST.md5 not regenerated).

| run | wall | bestresp | peak memory |
|---|---|---|---|
| `check_local.py tests/r3synth.zip tests/synth_r3 --timeout 240` (fresh process, as at the venue) | **37.6 s, CHECK PASS** 75000/75000, invalid 0, first batch 18.5 s | 15.1 s | n/a |
| `run_predict.py` in-process, synthetic round 3 | 35.9 s | 14.6 s (61610 warm rows, own_prev covers 150000/150000) | **2217 MiB** working set, 2672 MiB private |
| same, shipped zip on real round-2 input (baseline) | 34.2 s | 12.2 s | 1916 MiB working set, 2366 MiB private |

The extra ~75k events cost about 2-3 s and about 300 MiB. Note: check_local uses `~/venue_work/check` (temp, cleaned) unless `VENUE_WORK` is set.

## 4. Labels review: PASS on round 1
`python review_r2.py C:/Users/luka/Documents/Huawei/phase-2-round-1-labels.csv C:/Users/luka/Documents/Huawei/wt_data2/venue_data/round-1/r1_ours_submitted_model_r1sf.csv C:/Users/luka/Documents/Huawei/phase-2-round-1-input` (4.5 s; `tests/review_r1.log`)
- Realised **24.90** (SE 0.45) on 31587 clicked rows, matching the known 24.90. Warm 22.45 (SE 0.44), cold 41.39 (SE 1.56).
- There are 0 switches: round-1 feedback has no pooled events, so bestresp returns `{}`. Plain mode-2 lower bound on warm rows is 34.96.
- Hit rate by slate size: size 2: 50.5 vs 50.0; size 4: 32.2 vs 25.0; size 6: 17.1 vs 16.7; size 8: 8.6 vs 12.5. Mean slate 5.00; random-on-slate expectation 21.88.
- The mode-4 reproduction was checked on round 2 with fake labels (`tests/review_fake_r2.log`): ours == recomputed mode-4 pick on **100.0 %** of 61610 warm rows, 19958 switches (8421 added, 10524 rival<=50 %, 1013 rival>50 %).
- The switch-split plumbing was exercised on shifted round-1 data (`tests/review_synth_r2.log`). Those numbers are meaningless because of the leak.
- **Tonight:** `python review_r2.py <ROUND2_LABELS_CSV> C:/Users/luka/Documents/Huawei/wt_data2/venue_data/round-2/r2_ours_submitted_model_r2m4.csv C:/Users/luka/Documents/Huawei/phase-2-round-2-input --own-prev C:/Users/luka/Documents/Huawei/wt_r1final/venue/solution/own_prev.json`
- Assumption: the round-2 labels use the round-1 long format (`event_id,user_id,timestamp,itemID,clicked`; earlier feedback rows are ignored).
