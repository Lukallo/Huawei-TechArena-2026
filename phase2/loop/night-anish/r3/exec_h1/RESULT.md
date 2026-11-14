# warm_ratio_k (rule H1): executor result, 14 Nov 2026

Patch: `warm_ratio.patch`, a unified diff against `venue/solution/solution.py` (branch adarsh/r3-combined @ 922ce245), applied with `patch -p1` from the repo root. Only solution.py changes (+86 lines). I checked that it applies cleanly to the original.

## What it does
- New setting `warm_ratio_k`, default `0.0` (OFF). It is placed after `tie_consensus` in SETTINGS, away from cold_k/cold_items.
- When `warm_ratio_k > 0` and `reoffer_recent >= 2`, `Solver._precompute_h1(evs)` runs in the worker right after the events load, before `_precompute_reoffer` and before bestresp. For every x_pred row it stores the catalogue key of the user's past-clicked item, valid at the row's time (`cat.valid1`, the venue's [from, to) window), with the highest clicks / (shows + k).
  - clicks: the user's clicks on that item.
  - shows: the number of distinct events whose displayed_items held the item (each event counts once).
  - Both are counted over all events the solution loads, deduplicated by event_id.
  - Ties go to more clicks, then the more recent click, then catalogue order.
  - It never raises. On any failure `h1_key = None`, which gives today's picks.
- Model path (`score_rows`): on rows with an H1 key, the ranking becomes [H1, mode-2 pick, lane A...], and the bestresp (mode 4) branch is skipped.
- Fallback paths (`_ro_ranked`, used by the early safe batches, a late model, no model or a load failure, the deadline fallback and `_rescue` after an exception): the ranking is [H1, mode-2 key].
- Rows with no valid past click are unchanged. The Guard still re-checks catalogue membership, validity and duplicate rowids for every row.

## Checks (round-2 input, zip built by build_zip.sh, VENUE_PY = python 3.13 / lightgbm 4.7, GO config)
| run | result | dup | invalid | not-in-cat | first batch | wall |
|---|---|---|---|---|---|---|
| original solution.py, GO | CHECK PASS 75000/75000 | 0 | 0 | 0 | 21.0 s | 54.8 s |
| patched, switch off | CHECK PASS 75000/75000 | 0 | 0 | 0 | 20.1 s | 45.1 s |
| patched, warm_ratio_k 6 | CHECK PASS 75000/75000 | 0 | 0 | 0 | 21.6 s | 52.2 s |
| patched k 6, no model_* files | CHECK PASS 75000/75000 | 0 | 0 | 0 | 25.6 s | 27.1 s |
| patched k 6, late model (hook LOAD_DELAY_S 100) | CHECK PASS 75000/75000 | 0 | 0 | 0 | 60.0 s | 164.9 s |

- The H1 precompute takes 0.4-0.7 s.
- test_solution.py passes 28/28 with the patch. I ran it in a mirror tree, `mirror/venue/solution`, with the rest of the repo symlinked. Note: the test writes its logs to /root/e2e_logs, which is its default.
- Because the four configs differ only in solution.py and config.json, I built the zip once with the original source and then swapped those two files in.
- The check_local runs shared the 4-core box with the test suite, so the wall times are noisy.

## Pick diffs (nihal/dump_preds.py)
- Switch off vs the original: identical on 75000/75000 rows.
- Switch on (k 6) vs off: 18651 rows change. All are warm rows; 0 cold rows change.
- Warm rows (a valid past click) number 61610 of 75000. H1 handled all 61610 of them:
  - normal run: all on the model path;
  - no-model run: all on the fallback path;
  - late-model run: 54360 on the model path and 7250 on the early fallback batches.
- On warm rows the no-model picks equal the model-path picks (61610/61610).
- The original build vs our submitted round-2 file: 74068/75000 agree. This is a retrained model, not the submitted one.

## Parity
`parity_score.py` computes H1 independently, straight from feedback.jsonl and catalog.csv (dedup by event_id, the same tie rules, validity [from, to)). It agrees with the solution on 61610/61610 warm rows (100.000 %).

## Score on the round-2 labels
Rows are joined on (user_id, timestamp), with the 2 duplicated (user, ts) events dropped; 100 % of rows matched. The metric is realised share given a click (pick == clicked item). SEs come from a 1000-draw user bootstrap.

| subset | clicked rows | off | on (k 6) | paired diff |
|---|---|---|---|---|
| overall | 33930 | 42.24 ± 0.60 | 47.54 ± 0.58 | **+5.30 ± 0.45** |
| warm | 29267 | 46.31 ± 0.66 | 52.46 ± 0.62 | +6.15 ± 0.52 |
| cold | 4663 | 16.66 | 16.66 | 0.00 |

- By day: days 1-3 +5.44 ± 0.46 (n 21747), days 4-5 +5.06 ± 0.62 (n 12183).
- The replicator measured +5.16 ± 0.45 against the submitted file. This comparison is against a rebuilt baseline, so the two numbers are consistent.
- Caveat (from the replicator's analysis): this is the naive counterfactual, which assumes the slates would have been the same. The pooled slates would change, so the real gain lies somewhere between the pessimistic and optimistic bounds the replicator computed (-6.1 / +11.2).

## Files
- `warm_ratio.patch`: the patch.
- `src/solution.py`: the patched copy.
- `orig/`: the untouched source.
- `parity_score.py`, `parity_score.out`: independent H1, parity and score.
- `picks_*.csv`: picks for orig_go, new_off, new_on and new_on_nomodel.
- `zips/*.zip`, `zips/check_*.log`: the zips and their check logs.
- `test_on.log`: the test suite output.
- `build.log`: the zip build log.
