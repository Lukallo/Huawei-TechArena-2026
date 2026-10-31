# Track A queue (Round 6 BLENDER)

Baseline: `submission_r5b_team_greedy_k24.csv`, **board 0.829024**, team held-out 0.81538 (`logs_r5b/team_greedy_final.log`).
Target: top 15 at 0.830684, a gap of +0.00166; aim for +0.002. Deadline 4 Nov. Validation carries over to the
board about 1:1 on this split.

**Keep gate (lowered):** a family is kept if the held-out team delta from `r5b_team_greedy.py` is ≥ +0.00005 and at
least 3 of 4 folds are positive. **Candidate CSV:** write `submission_r6_<tag>.csv` once the cumulative held-out gain
over 0.81538 is ≥ +0.00015, then report it in `RESULTS.md`. Never upload.

**Rules.**
- Every heavy job goes through `r6_ramgate.sh` (`run`/`run_bg NAME LOG PEAK_GB cmd...`), in a driver
  `logs_r6/driverN.sh` launched with nohup so it survives the agent. Peaks: cache rebuild 6.6, GBDT bag about 5 (unmeasured),
  Measured (31 Oct, logs_r6/ram.log): MNL net val 2.5 (gate 2.5), Q17 weighted greedy 1-2 (team greedy gate 3).
  Estimated: MNL final about 3.6 (gate 4); Q28 GBDT bag val about 3 (gate 3.5), final about 4 (gate 4.5).
- All final-mode work is at K24: `grep -q '^K_SVD=24$' data/final_meta.txt` before any final run (the Q31 guard).
- Check `logs_r6/done/` and the existing `data/` files first. Never rerun finished work.
- No git, nothing written to `agent-exchange/`, no leaks (impressions before each row's cutoff only).

Status is OPEN, RUNNING, KEPT, DROPPED or WAITING.

## A1 [DROPPED 31 Oct: held-out +0.00000; seeds 2,3 replace 0,1] More exposure net seeds: mnlx_tsf_k24 seeds 2, 3
`LOSS=mnl SEED=s TAG=mnlx_tsf_k24 DATA_DIR=data r5b_slatenet_expo.py val|final`. Follow the seed-1 val path in
`logs_r5b/night_driver3.sh` (CACHE_PRE=spec/pt2tsn24_, then the Rva equality check and the copy to
`data/pt2tsx24e_*`). The glob in `r5b_team_greedy.py` picks them up. Seeds 0 and 1 have weights 7 and 4 today.

## A1b [DROPPED 31 Oct: −0.00000, 0/4 folds] tsfx24g extra LightGBM seeds 3, 4 (no rebuild)
Added by the blender: same family as tsfx24g (Q11 + Q23 columns, own n*) with seeds 3 and 4, as a separate family
`tsfx24s34g` (`r6_q28_family.py TAG=tsx24s34 SEEDS=3,4 ARMS=g`). tsfx24g holds 24/48 of the blend, so a second seed bag
is the cheapest variance cut. Val-only paired greedy (`r6_team_greedy.py VALONLY=1`) first, then the K24 final.

## A2 [KEPT k14 31 Oct: +0.00017 held-out, 4/4; final via logs_r6/driver7.sh → submission_r6_w14.csv; k12/k16 still open] Exposure term on the warm nets (k12, k14, k16)
`mnl_warm_k12_seed0` is in the blend with weight 3, with no exposure term. Build `mnlx_warm_k{12,14,16}` with the
exposure branch from `r5b_slatenet_expo.py` on the warm caches (see how `mnl_warm_*` was built in the pt2 scripts).
Seed 0 first, then add seed 1 for whichever passes.
Blender notes (31 Oct): warm caches share one Rtr (1.27M rows, not the tsf 3.16M), so the exposure columns are
rebuilt for those rows (`r6_expo_dump.py`); val rows equal tsn24's. k14 (`pt2wb_`) still has its Xtr, so its val net
runs first and is gated val-only; k12/k16 val and every warm final need cache rebuilds (6.6 GB, separate DATA_DIR
via `logs_r6/mkfk.sh` so `data/final_*` stays K24), only for a val pass.

## A3 [QUEUED in logs_r6/driver7.sh after the warm final (driver3 crashed on a gate race, fixed)] More GBDT lineages with exposure + Q28 rounds (tsf K20, K16), plus Q23 group-share columns
Use the `r5b_q11_family.py` exposure columns and the `r5b_q28_family.py` n* rounds on the tsf K20 and K16 caches
(diversity: `mnl_tsf_k16_seed1` already has weight 3). As a separate arm, add Q23's 13 non-categorical group-share
columns (`r5l_q23_feats.py`) to `tsfx24g`: +0.00015 residual, which passes the lowered gate.
Blender notes (31 Oct): the Q23 arm is already in: `tsfx24g` *is* tsfx24q + the 13 Q23 columns (arm g of
`r5b_q28_family.py`, Q23 gain ranks in `logs_r5b/q28_final.log`), so there is nothing left to add. The K20/K16 part
needs the val Xtr (deleted) and a K20/K16 final cache: built in `data/fk20`, `data/fk16` (hardlinked inputs, so
`data/final_*` stays K24) with `r6_q28_family.py` / `r6_slatenet_expo.py` (FINAL_DIR, FINAL_K). tsn Rtr/Rva are
identical across K, so the r5b exposure files are reused as they are.

## A4 [RUNNING: driver4, waits for RAM] Luka's SLATE=1 co-show columns inside the exposure bag
`pipeline.py SLATE=1` (`origin/claude-dev` 1287591: pool_cos, cooc_cos) gated +0.00027 on his bag. Merge only those
feature lines into our `pipeline.py` behind the same flag (check `git show 1287591 -- pipeline.py`; ask the coordinator
to fetch). Then build a `tsfx24g` variant with SLATE=1.
Blender note (31 Oct): Luka's diff builds `pool_cos_all` / `cooc_cos_all` from **all** eval slates and the build's own
later slates. Under our rule (impressions before the cutoff plus the scored slate only) the `_all` columns are a leak;
only the `_tr` pair (`T["r_ts"] < c`) may be merged. His +0.00027 includes `_all`, so expect less. 1287591 is
available locally (no fetch needed).

## A5 [WAITING on Luka] His sf/lw families with exposure
Asked on `main` (31 Oct). When `luka-to-adarsh` files land in `data/luka_v94`-style layout, add them to `fams` in
`r5b_team_greedy.py` (lines 66–69). Today they're 12% of the blend with no exposure.

## A6 [DROPPED step 3: weighted greedy −0.00000 (logs_r6/q17_wgreedy.log); steps 1–2 + Q24 need a day-6 rebuild, after A3/A4] Eval-volume calibration (Q17, then Q24)
The exposure family and greedy weights read at VAL_DAY=6. See QUEUE.md Q17 and Q24 for the specs.

## From Track B
GATE EXECUTOR adds items here (≥ +0.0001 residual over the exposure bag), each with a heavy build spec.
