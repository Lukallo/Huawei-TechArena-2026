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

## A3 [KEPT 1 Nov: K20 +0.00015, K16 +0.00026 held-out (4/4 each); finals via driver7 → submission_r6_all.csv] More GBDT lineages with exposure + Q28 rounds (tsf K20, K16), plus Q23 group-share columns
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

### Discoverer round 11 audit (31 Oct 22:00): which pool families still lack the exposure term or Q28 rounds

After k14 the greedy picks only exposure families plus Luka (`logs_r6/gv_w14.log`): tsfx24g 23, mnlx_warm_k14 13,
L_mnlsf_k20 8, mnlx_tsf_k24 s0+s1 4. Exposure lifted every family it touched by +0.0017 to +0.0028 val
(GBDT tsf 0.81298 → 0.81485, net tsf k24 0.81286 → 0.81459, net warm k14 0.81091 → 0.81367). So any lineage still
without it is worth nothing to the blend as it stands. Status of each lineage:

| lineage in the pool | exposure | Q28 rounds | covered by |
|---|---|---|---|
| tsf K24 GBDT | yes | yes | tsfx24g (in) |
| tsf K20 / K16 GBDT, nets | no | no | A3 (driver3: tsfx20g/16g + mnlx_tsf_k20/16) |
| tsf K24 SLATE=1 | yes | yes | A4 (driver4) |
| warm MNL nets k12/k14/k16 | k14 only | n/a | A2 + driver8 |
| **warm GBDT bags k12–k28** (warm_k12 had weight 1) | **no** | **no** | **B1** |
| **warm BCE net** `bce_warm_k14_seed0` | **no** | n/a | **B2** |
| tsfs K20/K24 GBDT, mnl_big, mnl_reg_* | no | no | not queued: same lineage as tsf, no cache (see note) |
| Luka sf/lw (12–17% share) | no | ? | A5 (waiting on Luka) |
| structural / posterior scorers | they're GBDT and net input columns (postU_*, post6/10, sph_*), not pool members | | Q12/Q35 |

Not queued: (1) **Net epoch count (the nets' Q28).** The exposure nets are flat over epochs 6–8 (mnlx s1 0.81454 /
0.81457 / 0.81459; warm k14 0.81361 / 0.81371 / 0.81370), and the round-5 reg/EMA nets peak at epoch 7–8 and then
decline (`logs_pt2/nn_val_reg_*.log`). EPOCHS=8 is already at n*. (2) tsfs / mnl_big / mnl_reg_* with exposure: same
features as tsf, val ≤ plain tsf, and each needs a 6.6 GB cache. Seeds 2–3 and the s34 GBDT seeds added +0.00000, so
another copy of the tsf lineage won't add anything.

## B1 [KEPT 31 Oct: +0.00005, 3/4; final in driver9] Warm GBDT bag with exposure + Q23 + Q28 rounds (`tsfxw14g`), on the existing warm k14 caches
**Why.** The warm lineage is the one that gained most from exposure on the net side: +0.0028 val, against +0.0017 on
tsf. It's also the most diverse lineage once exposure is in (13 of 48 greedy weight). Its GBDT twin (`warm_k14` bag,
0.81059, fixed 1500/1200 rounds) is the last warm family with neither exposure nor Q28 rounds.
**Expected.** Standalone val about 0.8125–0.8130 (+0.002 over warm_k14, as tsf gained +0.0019). Team held-out
+0.00005 to +0.00012, central +0.00008. It competes for the warm slot with mnlx_warm_k14, but the GBDT and the net
were complementary on tsf (both kept).
**Build.** No cache rebuild: val uses `data/pt2wb_` (Xtr present: 1,267,230 × 141, blocks days 1–3, checked;
Rva == pt2tsx24e_Rva, checked; postU_pclick is col 66, so the backbone init works). Final uses driver7's
`data/fw14` (K_SVD=14 checked, final_Xtr 2,810,320 rows). `r6_q28_family.py` recomputes the exposure and Q23 columns
from `r5b_expo.exposure_feats` per cutoff for whatever Rtr it is given, so nothing warm-specific is needed. Driver
(new `logs_r6/driverB1.sh`; don't edit driver7/8):
```
. ./r6_ramgate.sh; L=logs_r6
G="TAG=wbx14 ETAG=tsfxw14 ARMS=g SEEDS=1,2"
[ -f data/pt2wbx14g_pva_bag.npy ] || run b1_val $L/b1_val.log 3 $G VAL_DIR=data VAL_PRE=pt2wb_ MODE=val "$PY" -u r6_q28_family.py
run gv_b1 $L/gv_b1.log 3 VALONLY=1 EXTRA=tsfxw14g:pt2wbx14g:data/l1/tsfxw14g_ev.npy NEW=tsfxw14g \
    DROP=tsfx24s34g,mnlx_tsf_k24_seed2,mnlx_tsf_k24_seed3 "$PY" -u r6_team_greedy.py
"$PY" $L/passed.py $L/gv_b1.log || exit 0
grep -q '^K_SVD=14$' data/fw14/final_meta.txt || exit 1
[ -f data/l1/tsfxw14g_ev.npy ] || run b1_final $L/b1_final.log 4.5 $G FINAL_DIR=data/fw14 FINAL_K=14 MODE=final "$PY" -u r6_q28_family.py
```
Then add `tsfxw14g` to the next combined greedy (driver7's `add` list or the final A-round greedy).
Before the val run, check two things in `r6_q28_family.py`. (a) Its hard-coded `K = 24` is the **exposure** SVD
basis, not the cache K, so keep it. (b) The val `pe = pt2tsx24e_pva_bag` comparison is only a printed reference. It
asserts Rva equality, which holds.
**RAM.** Val peak about 2.5 GB (Xtr mmap 0.7 GB + LightGBM dataset + 51 columns × 1.27M), gate 3. Final about
3.5–4 GB (2.81M rows), gate 4.5. About 25 min val, 30 min final at 8 threads.
**Leak.** Same columns as tsfx24g: impressions with ts < each block's cutoff, plus the scored slate. Nothing new.
**Rider (optional).** If driver8's warm k16 val cache `data/fw16/v_Xtr.npy` still exists when B1 val passes, run the
same family with `VAL_DIR=data/fw16 VAL_PRE=v_ TAG=wbx16 ETAG=tsfxw16` *before* driver8 deletes it. warm_k16 is
0.81120 val, above k14.

## B2 [OPEN] Exposure branch on the warm BCE net (`bcex_warm_k14_seed0`)
**Why.** `bce_warm_k14_seed0` (0.81106) is the only per-row-loss net in the pool, and it has no exposure term. With
LOSS=bce, `r6_slatenet_expo.py` adds the exposure MLP to the row logit, so it isn't share-only there. That's harmless:
Q18 showed the bag's P(any) isn't contaminated by the exposure columns. The value is loss diversity against
mnlx_warm_k14 (same cache, same exposure file).
**Expected.** Val about 0.8137; team +0.00003 to +0.00008 (central +0.00004). Cheap, so it's worth one val run.
**Build.** No rebuild; same files as A2 k14:
```
[ -f data/pt2wb_bcex_warm_k14_va_seed0.npy ] || run b2_val $L/b2_val.log 2.5 LOSS=bce SEED=0 TAG=bcex_warm_k14 \
    CACHE_PRE=pt2wb_ DATA_DIR=data EXPO=r6_expo_warm "$PY" -u r6_slatenet_expo.py val
run gv_b2 $L/gv_b2.log 3 VALONLY=1 NEW=bcex_warm_k14_seed0 DROP=tsfx24s34g,mnlx_tsf_k24_seed2,mnlx_tsf_k24_seed3 "$PY" -u r6_team_greedy.py
"$PY" $L/passed.py $L/gv_b2.log || exit 0
until [ -f data/r6_expo_warm_final_tr.npy ]; do sleep 120; done     # written by driver6
[ -f data/bcex_warm_k14_ev_seed0.npy ] || run b2_final $L/b2_final.log 4 LOSS=bce SEED=0 TAG=bcex_warm_k14 \
    FINAL_DIR=data/fw14 FINAL_K=14 DATA_DIR=data EXPO=r6_expo_warm "$PY" -u r6_slatenet_expo.py final
```
The greedy glob picks up `pt2wb_bcex_warm_k14_va_seed0.npy` + `bcex_warm_k14_ev_seed0.npy` automatically.
**RAM.** Val 2.5 GB (measured for the mnlx warm val), final 4 GB. About 6 min val, 15 min final.
**Leak.** Same exposure file as mnlx_warm_k14. Nothing new.

**Order for Track A:** B1 val first (largest expected gain, no rebuild), then B2 val. Both fit beside one 6.6 GB
cache rebuild only if free RAM ≥ 4.5 GB. The gate handles that. Then run one combined greedy with every passing
family. Both B items together: about +0.0001 central, which would take the held-out total to about +0.00027 + A3/A4.
