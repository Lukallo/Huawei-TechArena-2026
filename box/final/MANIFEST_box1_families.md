# box1 families in the final file (box2_a2_combo10bag4.csv, md5 69fce54c): provenance and rebuild

Companion to `MANIFEST_combo10.md` (weights, blend command). Covers the two Russ-YANG-lineage families box1 built:
**rgxg6** (refit weight 9/48 in combo10) and **rggen** (2/48). Both are on release `box-results`.

| family | val file | md5 | eval file | md5 | rows |
|---|---|---|---|---|---|
| rgxg6 | box1_rgxg6_va.npy (= ../jobs/j8/out_j8/va_rgxg6.npy) | 9479d457f2ab198dcb8efd54bfc48e0c | box1_rgxg6_ev.npy (= out_j8/ev_rgxg6.npy) | fe3d1ca3453a36e7bbceb77ab6ba6c1d | val: pool va_rowidx order (box1_rgxg6_Rva = pool_Rva, md5 08eba41f6862255af07424855daec849); eval: pool ev_rowid order (box1_rgxg6_Rev = pool_Rev, md5 3b2e12bd137fd26ec7f84044002d9edb) |
| rggen | r7jr_rggen_val.npy (= out_j8/va_rggen.npy) | see box/final/MANIFEST.md | r7jr_rggen_ev.npy | see box/final/MANIFEST.md | same row files |

## Code pins
- Russ-YANG `hw_comp` @ **3af1b2d** (public, github.com/Russ-YANG/hw_comp), cloned into `../jobs/adarsh-r7-1/data/rg/repo`.
  Two local edits, both semantically neutral, needed on the box's py3.9 venv:
  `choice_head.py:249` nested-quote f-string -> single quotes (rgch only, not in the final file).
- Adarsh's round-7 scripts @ **adarsh-p-p-pushed-that 6822198** (read-only worktree `../jobs/j8`): `r7_expo_frames.py`,
  `r7_rg_lgbx.py`, `r7_box_map.py`. Unmodified.
- box1 code on claude-dev: `box/rgg6_frames.py` + `box/drivers/j24.sh` (commit cbff9e3), `box/box3_g5.py` (`g6_cols`).
  **`g6_cols` reads `origin/loop-magpie:mg_l1_sals.py` at run time.** The blob used for the shipped frames is
  **4e99ad28202de01ae030b10b00630692a7344694** (last change loop-magpie 089c3b0, 1 Nov 23:37 UTC; frames built 2 Nov).
  To rebuild exactly, check that `git rev-parse origin/loop-magpie:mg_l1_sals.py` still prints that hash, or replace the
  `git show origin/loop-magpie:mg_l1_sals.py` call by `git show 089c3b0:mg_l1_sals.py`.

## Rebuild chain (box repo root unless noted; leak rule: every column at a frame's cutoff uses data strictly before it)
1. rg4 frames + gen features (`box/drivers/job_adarsh-r7-1.sh`, steps prep / gen / lgb_val / lgb_sub): hw_comp
   `prep.py`, `gen_features.py <7 cutoffs>`, `train_lgb.py --mode val --val-cutoff 1737676800 --days 3 --target both
   --tag rg4 --gen --event-aggs` and `--mode submit` (these build and cache the rg4 frames; their own models are unused).
2. rggen: `gen_<cutoff>.parquet` gen_p -> `r7_box_map.py` (box/drivers/j8.sh step 1).
3. rgx exposure columns: `r7_expo_frames.py val|submit` (box/drivers/j8.sh).
4. G6 columns per rg4 frame at that frame's cutoff + merge with rgx: `python box/rgg6_frames.py val|submit`
   (writes rgg6_* and rgxg6_*; 35 G6 columns).
5. LightGBM: `r7_rg_lgbx.py --mode val --seeds s --extra rgxg6 --pred-out ...` and `--mode submit --seeds s --extra rgxg6
   --out ...` for s = 0..6 (in ../jobs/j8, OMP 10 threads each).
6. Map: rank-mean of the 7 seeds onto pool rows (inline python in box/drivers/j24.sh; 70 pool val rows absent from the rg
   val frame are mean-filled per seed, as r7_box_map.py does).
Wall time on a 96-core box: frames ~1.5 h (step 1 dominates), steps 3-6 ~1.5 h.

## Licence note
rgxg6 and rggen are built on Russ-YANG's public code (no LICENSE file in hw_comp), the same position as rglgb/rgxe in the
r6_rg pool. The licence-safe fallback (JOB-magpie-26 / L32, box_norg_LUKA_DECISION_ONLY.csv on box1) drops them.
