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

## A4 [DROPPED 1 Nov: −0.00000 (1/4); the `_tr` co-show pair adds nothing] Luka's SLATE=1 co-show columns inside the exposure bag
`pipeline.py SLATE=1` (`origin/claude-dev` 1287591: pool_cos, cooc_cos) gated +0.00027 on his bag. Merge only those
feature lines into our `pipeline.py` behind the same flag (check `git show 1287591 -- pipeline.py`; ask the coordinator
to fetch). Then build a `tsfx24g` variant with SLATE=1.
Blender note (31 Oct): Luka's diff builds `pool_cos_all` / `cooc_cos_all` from **all** eval slates and the build's own
later slates. Under our rule (impressions before the cutoff plus the scored slate only) the `_all` columns are a leak;
only the `_tr` pair (`T["r_ts"] < c`) may be merged. His +0.00027 includes `_all`, so expect less. 1287591 is
available locally (no fetch needed).

## A5 [SUPERSEDED by B6: we rebuilt Luka's sf lineage with exposure ourselves] His sf/lw families with exposure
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

## B2 [DROPPED 31 Oct: +0.00000 (0/4)] Exposure branch on the warm BCE net (`bcex_warm_k14_seed0`)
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

### Discoverer round 13 audit (1 Nov ~11:00): exposure coverage of the kw pool, with a proxy value for each gap

**Pool (`logs_r6/greedy_kw.log`, 48 steps):** tsfx16g 16, mnlx_tsf_k16 6, tsfx24g 5, mnlx_warm_k12 5, L_mnlsf_k24 5,
mnlx_tsf_k20 4, tsfx20g 2, L_sf_k24 2, tsfxw14g 1, mnlx_tsf_k24 s0/s1 1+1. Every one of our picked families has the
exposure term. The only picked families without it are **Luka's (7/48, share 0.15)**.

**Proxy method (`docs/R5_LOOP/diag/r13_proxy.py`, outputs `r13_proxy_{a,b,c}.out`, < 1 GB, no ramgate).** A synthetic
exposure twin in probit-rank space, z(exposure sibling) + z(target without exposure) − z(our sibling without
exposure), added to the kw pool; paired held-out greedy (same 2×2 event folds and 48-step Caruana as
`r6_team_greedy.py`). **Calibration:** on K16, the real pair (tsfx16g + mnlx_tsf_k16) gives +0.00011 (4/4) over the
kw pool without it, while its synthetic version gives −0.00002 (2/4). The proxy adds noise, so it **under-reads by
about +0.0001**. Read each proxy as a lower bound.

| gap in the pool | proxy delta over kw | folds | real estimate | item |
|---|---|---|---|---|
| **Luka sf K24 GBDT + mnlsf K24 net, with exposure** | **+0.00015** | 4/4 | **+0.0002 to +0.0003** | **B6** |
| Luka sf K16 pair, with exposure | +0.00008 | 4/4 | +0.0001 to +0.0002 alone; less after K24 | B6 step 2 |
| Luka sf K20 pair, with exposure | +0.00007 | 4/4 | below K16 | not queued |
| Luka K24 + K20 + K16 all with exposure | +0.00015 | 4/4 | about K24 alone (K16 takes part of the slot) | |
| Luka sf/mnlsf K14/K16/K18 without exposure (his val files exist, no eval files) | +0.00000 | 1/4 | 0 | dead |
| tsf K28 GBDT with exposure | +0.00003 | 4/4 | about +0.0001 | B7 (low) |
| tsf K14 GBDT with exposure | +0.00001 | 3/4 | ≤ +0.0001 | B7 (low) |
| warm GBDT k12 with exposure | −0.00001 | 1/4 | ≤ +0.00005 | not queued |
| bce warm net with exposure | −0.00000 | 1/4 | 0 (the real B2 gate was 0/4 too) | dead |
| mnl_big / mnl_reg_ema with exposure | +0.00001 / −0.00000 | 3/4 / 1/4 | 0 | dead |
| mnlx_tsf_k16 seed 1 | not run: extra seeds were 0 (A1, w14s1) | | 0 | dead |
| blend in probit-z space instead of rank (`r13_blend.py`, no new family) | +0.00001 | 4/4 | +0.00001, free | rider in the next greedy |
| Caruana 144 steps instead of 48 | +0.00000 | 3/4 | 0 | dead |

**Why Luka's lineage, and not another K (`diag/r13_corr.out`).** At the same K, L_sf_k24 vs tsf_k24 has within-event
correlation 0.973, as far apart as tsf K24 vs K20 (0.976), and in a different direction from K (L_sf_k24 vs
warm_k24 0.964). The difference is the fine-tune, not the seed: tsfs_k24 (pipeline seed only) vs tsf_k24 is 0.994.
Luka's ft (`softmax_ft.finetune_log`, FT_LOGW=0.3, 16 epochs) uses all the user's logged clicks before the cutoff,
leaving the example's own click out, as the query, plus the slate-less warm-up clicks as extra examples, and his
`sphfit.py` refits the sphere from those vectors (`_lw`). Ours uses last-20 history plus warm pseudo-slates.
Exposure lifted every one of our families by +0.0017 to +0.0028 val. In the proxy greedy, his family with exposure
takes the tsfx24g slot outright (weights 10 + 5; tsfx24g drops to 0).

## B6 [K24 KEPT 1 Nov: +0.00013 over kw (4/4), in submission_r6_kl24.csv; K16 DROPPED −0.00001] Luka's sf lineage rebuilt on our machine with exposure + Q28 rounds (`lsfx24g` + `mnlx_lsf_k24`), K24 first, then K16
**Expected.** K24 pair +0.0002 to +0.0003 held-out (proxy +0.00015, 4/4, which under-reads by about +0.0001). K16
pair after it: +0.00005 to +0.0001 more. **Peak RAM:** ft/sphfit prep about 3–4 GB (unmeasured; gate 4), val cache
5.5, GBDT val 4, net val 3.5, final cache 6.6 (HEADROOM=1.0), GBDT final 5, net final 4.5. H1 goes first; the gate
handles that. **Time:** K24 about 6 h end to end (7 ft builds × 10–20 min + 7 sphere fits × 3–5 min, then the
driver3 chain). **Disk:** about 6 GB per K (val cache about 2 GB, deleted after the gate; final cache 4 GB). 16 GB
free at 11:00.

**Step 0, the code port (no change in behaviour at default flags).** His code is read-only on `origin/claude-dev`:
1. `git show origin/claude-dev:softmax_ft.py`, lines 263–312 (`finetune_log`): append them to our `softmax_ft.py`
   (ours ends at line 262; the shared functions match).
2. `pipeline.py`: add `FT_LOGW = float(os.environ.get("FT_LOGW", 0))` next to `FT_EPOCHS`, and import
   `finetune_log` beside `finetune`. At the top of `get_ft`, add `if FT_LOGW > 0:` with his path
   `f"{DATA}/ft_c{int(c)}_k{K_SVD}_r{SVD_ROW}_c{SVD_COL}_e{FT_EPOCHS}_lw{FT_LOGW:g}.npz"`: load it if it exists,
   otherwise `return get_ft_log(c, Vn, path)`. Copy `get_ft_log` verbatim from his `pipeline.py` (`git show
   origin/claude-dev:pipeline.py`, the function after `get_ft`). It uses only `L_u/L_i/L_ts`, `T`, `NU/NI`, `F32`,
   which our pipeline has. With FT_LOGW unset nothing changes.
3. `git show origin/claude-dev:sphfit.py > lsphfit.py`. It imports `pipeline as P`, reads `P.FT_LOGW`,
   `P.L_ts/L_u/L_i`, `P.padded_hist` and `P.SPH_D`, and writes `data/sphfit_c{c}_k{K}_lw.npy`. Check those names
   resolve (`FT_LOGW=0.3 python -c "import lsphfit"` dies at the missing-ft check if they do).
4. Leak check: `get_ft_log` takes clicks with `L_ts < c` and slate rows with `e_ts < c` / `r_ts < c`. Clean.

**Driver (`logs_r6/driverB6.sh`, nohup; same shape as driver3; don't edit driver3/7/8):**
```
cd "/c/Users/Adarsh Arun/Downloads/Huawei-TechArena-2026" || exit 1
. ./r6_ramgate.sh; . logs_r6/mkfk.sh; L=logs_r6; R="$PWD"
LW="FT_LOGW=0.3 FT_EPOCHS=16"
PRODL="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 MF=1 FT=1 EV=1 TARGETS=all SPHFIT=1 SPHFIT_TAG=_lw PIPE_SEED=3 $LW N_THREADS=8"
DR=tsfx24s34g,mnlx_tsf_k24_seed2,mnlx_tsf_k24_seed3,mnlx_warm_k14_seed1,bcex_warm,mnlx_warm_k16
for k in 24 16; do
  for d in 1 2 3 4 5 6 7; do c=$((1737331200 + d*86400))
    [ -f data/ft_c${c}_k${k}_r0.4_c0.35_e16_lw0.3.npz ] || run lft_k${k}_d$d $L/lft_k${k}_d$d.log 4 env K_SVD=$k $LW N_THREADS=8 "$PY" -u build_ft.py $d || exit 1
    [ -f data/sphfit_c${c}_k${k}_lw.npy ] || run lsph_k${k}_d$d $L/lsph_k${k}_d$d.log 4 env VAL_DAY=$d K_SVD=$k $LW N_THREADS=8 "$PY" -u lsphfit.py || exit 1
  done
  D=data/fl$k; mkfk $D $k; mkdir -p $L/run_vl$k $L/run_fl$k     # mkfk globs ft_c*_k$k_* / sphfit_c*_k$k_*, so the _lw files link too
  G="TAG=lsx$k ETAG=lsfx$k ARMS=g SEEDS=1,2"
  if [ ! -f data/pt2lsx${k}g_pva_bag.npy ] && [ ! -f $D/v_Xva.npy ]; then
    run cache_vl$k $L/cache_vl$k.log 5.5 bash -c "cd $L/run_vl$k && env $PRODL K_SVD=$k VAL_DAY=4 CACHE_X=1 CACHE_PRE=v_ DATA_DIR='$R/$D' '$PY' -u '$R/pipeline.py' val" || continue
  fi
  "$PY" -c "import numpy as np; assert (np.load('$D/v_Rva.npy')==np.load('data/spec/pt2tsn24_Rva.npy')).all()" || continue
  EX=r5b_expo
  if ! "$PY" -c "import numpy as np,sys; sys.exit(0 if (np.load('$D/v_Rtr.npy')==np.load('data/spec/pt2tsn24_Rtr.npy')).all() else 1)"; then
    EX=r6_expo_l$k; [ -f data/${EX}_spec_tr.npy ] || run expo_l${k}_tr $L/expo_l${k}_tr.log 3 "$PY" -u r6_expo_dump.py ${EX}_spec_tr $D/v_Rtr.npy || continue
    [ -e data/${EX}_spec_va.npy ] || ln data/r5b_expo_spec_va.npy data/${EX}_spec_va.npy
  fi
  [ -f data/pt2lsx${k}g_pva_bag.npy ] || run lq28_k${k}_val $L/lq28_k${k}_val.log 4 $G VAL_DIR=$D VAL_PRE=v_ MODE=val "$PY" -u r6_q28_family.py
  if [ ! -f data/pt2lsx${k}g_mnlx_lsf_k${k}_va_seed0.npy ]; then
    run lmnlx${k}_val $L/lmnlx${k}_val.log 3.5 LOSS=mnl SEED=0 TAG=mnlx_lsf_k$k CACHE_PRE=v_ DATA_DIR=$D EXPO=$EX "$PY" -u r6_slatenet_expo.py val && \
      cp $D/v_mnlx_lsf_k${k}_va_seed0.npy data/pt2lsx${k}g_mnlx_lsf_k${k}_va_seed0.npy
  fi
  EXK="tsfxw14g:pt2wbx14g:data/l1/tsfxw14g_ev.npy,tsfx20g:pt2tsx20g:data/l1/tsfx20g_ev.npy,tsfx16g:pt2tsx16g:data/l1/tsfx16g_ev.npy,lsfx${k}g:pt2lsx${k}g:data/l1/lsfx${k}g_ev.npy"
  run gv_l$k $L/gv_l$k.log 3 VALONLY=1 EXTRA=$EXK NEW=lsfx${k}g,mnlx_lsf_k$k DROP=$DR "$PY" -u r6_team_greedy.py
  "$PY" $L/passed.py $L/gv_l$k.log || { rm -f $D/v_Xtr.npy; continue; }
  rm -f $D/v_Xtr.npy
  [ -f $D/final_meta.txt ] || HEADROOM=1.0 run cache_fl$k $L/cache_fl$k.log 6.6 bash -c "cd $L/run_fl$k && env $PRODL K_SVD=$k CACHE_X=1 CACHE_ONLY=1 DATA_DIR='$R/$D' '$PY' -u '$R/pipeline.py' final" || continue
  grep -q "^K_SVD=$k\$" $D/final_meta.txt || continue
  "$PY" -c "import numpy as np; assert (np.load('$D/final_Rev.npy')==np.load('data/final_Rev.npy')).all()" || continue
  EXF=r5b_expo
  if ! "$PY" -c "import numpy as np,sys; sys.exit(0 if (np.load('$D/final_Rtr.npy')==np.load('data/final_Rtr.npy')).all() else 1)"; then
    EXF=r6_expo_l$k; [ -f data/${EXF}_final_tr.npy ] || run expo_l${k}_ftr $L/expo_l${k}_ftr.log 3 "$PY" -u r6_expo_dump.py ${EXF}_final_tr $D/final_Rtr.npy || continue
    [ -e data/${EXF}_final_ev.npy ] || ln data/r5b_expo_final_ev.npy data/${EXF}_final_ev.npy
  fi
  [ -f data/l1/lsfx${k}g_ev.npy ] || run lq28_k${k}_final $L/lq28_k${k}_final.log 5 $G FINAL_DIR=$D FINAL_K=$k MODE=final "$PY" -u r6_q28_family.py
  [ -f data/mnlx_lsf_k${k}_ev_seed0.npy ] || run lmnlx${k}_final $L/lmnlx${k}_final.log 4.5 LOSS=mnl SEED=0 TAG=mnlx_lsf_k$k \
      FINAL_DIR=$D FINAL_K=$k DATA_DIR=data EXPO=$EXF "$PY" -u r6_slatenet_expo.py final
  rm -f $D/final_Xtr.npy
done
echo "$(date +%T) DRIVERB6 finished"
```
Check before launch: (a) `r6_q28_family.py` finds `postU_pclick` in `$D/v_cols.txt` (SPHFIT_TAG changes values,
not columns); (b) `build_ft.py` with FT_LOGW set reaches the new `get_ft` branch (its log line prints the old
filename pattern; the `_lw0.3` file is the one written); (c) TARGETS=all without WARM should give the tsn24 Rtr
(WARM only changes the ft vectors), and the driver checks this. K16 runs only if K24's gate passes, through
`continue` on a fail. Then put both into the next combined greedy with the probit-z rider. Keep Luka's own L_*
files in the pool: the proxy kept L_sf_k24 at weight 0–3 beside the synthetic twin.
**Leak.** Same exposure columns as tsfx24g. The ft uses clicks before each cutoff only. Nothing from later slates.

## B7 [OPEN, low; only after B6 and H1] tsf K28 and K14 exposure lineages (driver3 with `for k in 28 14`)
Proxy +0.00003 (K28, 4/4) and +0.00001 (K14, 3/4). With the +0.0001 under-read that is about +0.0001 each, which
is at the keep gate. Every input exists: `ft_c*_k{14,28}_r0.4_c0.35_e8_w0.5s1t0.npz` and `sphfit_c*_k{14,28}_prod.npy`
for all 7 cutoffs. Copy `logs_r6/driver3.sh` with the loop changed to `28 14` and the DRIVER1 wait removed; nothing
else changes. RAM and disk as for A3 (val cache 5.5 GB, final 6.6 GB, about 6 GB of disk per K). K12 is not worth
it: no `sphfit_c*_k12_prod` exists (7 more fits), and K14 already proxies near zero.

# Round 7 (executor, from 1 Nov 21:40): rinse the H1 lineage
Base pool for every gate = the rg pool (EXTRA/DROP of `logs_r6/rg_driver3.sh` + `rglgb`). Keep at >= +0.00005, 3/4.

## R1 [DROPPED: gate +0.00001, 3/4; val bag 0.81181] rg LightGBM seeds 1-3 (`rgsd`), `logs_r6/r7_driver1.sh`
`r7_rg_lgbx.py` (their train_lgb on the cached rg4 frames; their `--params seed` is overwritten in their loop, so a
wrapper sets the seed). Frames are streamed into float32 (the first try ran out of memory concatenating them).
## R2 [RUNNING] our exposure columns inside rg LightGBM (`rgxe`), `logs_r6/r7_driver2.sh`
`r7_expo_frames.py val|submit`: r5b_expo.exposure_feats per rg4 frame, base = our train rows before the frame cutoff,
plus the frame's own slates -> `data/rg/repo/data/feat/rgx_*.parquet` (38 `o_ex*` columns). Check: the val frame
matches `data/r5b_expo_spec_va.npy` exactly (corr 1.0000). Then `r7_rg_lgbx.py --extra rgx --seeds 0`.
## R3 [ON BOX: JOB-adarsh-r7-1 @5c0579b; local driver3 stopped by coordinator] rg choice head, seeds 0+1 (`rgch`), `logs_r6/r7_driver3.sh`
`r7_rg_choice.py`: same Head / loss / EMA / preprocessing as choice_head.py, streamed float32 inputs (expected about
7 GB, against 10 GB for theirs). Declared 8 GB, HEADROOM 0.6.
## R4 [DROPPED: cut: low expected gain] rg columns (`wals9_dotavg*`, `wals8b_*`, `gen_p`, `gen_dot`) in our tsfx24g bag

## Round 7 (rinse): discoverer ranking, 1 Nov 22:30
Evidence: `docs/R5_LOOP/diag/r7r_rinse.py` / `.out` and `r7r_raw.py` / `.out` (light, cached val predictions only;
the 10 families the rg greedy picked reproduce its gate exactly: +0.00139, folds [0.00125 0.00154 0.00115 0.00161]).
**Gate base for every item = the rg pool**: `EX`/`DR` of `logs_r6/rg_driver3.sh` (incl. `rglgb:pt2rglgb:data/rglgb_ev.npy`),
`NEW=<item>`. Keep at ≥ +0.00005, 3/4. Ranked by expected gain per hour:

| rank | item | expected gain vs rg pool | evidence | cost |
|---|---|---|---|---|
| 1 | **R6 gen_p raw family** (new) | **+0.00013** measured | r7r_raw: +0.000131, 4/4, weight 4/48 | 20 min, 3 GB, 30 MB disk, no build |
| 2 | R2 rgxe (running) | +0.00010 to +0.00025 | proxy (OOF stack of rglgb + our 38 expo cols) +0.00012 4/4 with weight 11 vs rglgb 6; both controls (recal only, user-permuted expo) +0.00000; standalone +0.00122 vs null −0.00064 | as driver2 |
| 3 | R3 rgch (running) | +0.0002 to +0.0005 (uncertain) | their log: +0.0012 blended over their LGB at both cutoffs; their simple `ch_p` model adds 0 as a raw family, so all of the value has to come from the MLP head | as driver3 |
| 4 | R7 probit-z + 96 steps in the final greedy (new) | +0.00003 to +0.00004 | probit-z vs rank +0.00003 4/4; 96 vs 48 steps +0.00001 4/4; 24 steps −0.00001 | 30 min, 3 GB, no build |
| 5 | R1 rgsd (running) | +0.00003 to +0.00006 | rg-weight curve flat at the optimum (a = 0.25 / 0.30 / 0.33 / 0.40: 0.81738 / 0.81745 / 0.81746 / 0.81739), so seeds only cut noise in a 1/3 share; their log has multi-seed at +0.0001 standalone | as driver1 |
| 6 | R8 rg variant `--userprop --histdisp`, seed 4 (new) | +0.00002 to +0.00005 | their log: userprop +0.00014, histdisp +0.00008 standalone (absorbed in their blend); it is also one more seed | 15 min val + 15 min final, 7 GB (as R1) |
| 7 | R4 rg columns in our tsfx24g bag | ≤ +0.00005 beyond R6 | residual over r6_rg with 14 rg frame columns −0.00045 against a null near −0.0006; R6 takes the same information at zero cost and keeps the bags decorrelated | val cache 5.5 GB plus final 6.6 GB, about 6 GB disk: **do it only after R6 and only if there is time** |
| — | dead or not worth it now | ~0 | `--days 4` (the val frame at 01-20 is empty; their "later cutoffs only" is flat, and final-mode days 4 can't be validated); `--target day` (first-only cost us −0.0003; both is right); SVD/ALS at other ranks (their WALS 9 / ALS 10 are optimal; `als10_dotavg` raw family +0.00000); `--cos` (flat in their log); `ch_p` raw family (+0.00000); AA full source (197 files, a 31-version chain, more than a day of work; Fable's +0.0003 to +0.0007 does not fit before 4 Nov alongside R2/R3) | |

Rough sum of the live items (they overlap): +0.0004 to +0.0008, against the +0.00052 gap.

## R6 [KEPT: +0.00012 4/4; rgw8 rider DEAD 0/4] (logs_r6/r7_driver6.sh) Russ-YANG generative choice likelihood `gen_p` as its own family (`rggen`), no build
`gen_features.py` outputs already exist for the val cutoff (`gen_1737676800.parquet`, every row from 24 Jan on, 0
val rows missing, AUC 0.79714) and for eval (`gen_1737936000.parquet`, 529,390 rows). It is a separate estimator
(WALS-anchored choice model fit with warm-up clicks) that rglgb uses only as one column of 204; as a family it
gets weight 4/48 and **+0.000131 held-out, folds [+0.00017, +0.000085, +0.000106, +0.000164], 4/4**. Rider:
`wals8b_dot` (raw rg column) +0.000048, 4/4; gate it as a second family after R6 (the six raw columns together scored
+0.000124, i.e. gen_p carries it all; gen_dot +0.00003, wals9_dotavg +0.00003, ch_p and als10 0).
```
cd "/c/Users/Adarsh Arun/Downloads/Huawei-TechArena-2026"; L=logs_r6; FEAT=data/rg/repo/data/feat; . ./r6_ramgate.sh
EX="<EX of rg_driver3.sh>"; DR="<DR of rg_driver3.sh>"
"$PY" -c "import polars as pl; F='$FEAT'
for c, o in ((1737676800, 'rggen_val'), (1737936000, 'rggen_eval')):
    pl.read_parquet(f'{F}/gen_{c}.parquet', columns=['rowid', 'gen_p']).rename({'gen_p': 'pred'}).write_parquet(f'{F}/{o}.parquet')"
run r7_gen_fam $L/r7_gen_fam.log 3 "$PY" -u r7_rg_fam.py $FEAT/rggen_val.parquet rggen
run r7_gen_ev  $L/r7_gen_ev.log  2 "$PY" -u r7_rg_ev.py $FEAT/rggen_eval.parquet data/rggen_ev.npy data/rglgb_ev.npy
run gv_rggen   $L/gv_rggen.log   3 VALONLY=1 NEW=rggen DROP=$DR EXTRA=$EX,rggen:pt2rggen:data/rggen_ev.npy "$PY" -u r6_team_greedy.py
# rider: same three steps with name rgw8, column wals8b_dot from $FEAT/rg4_1737676800_val_0.parquet and
# $FEAT/rg4_1737936000_eval_0.parquet (rowid + wals8b_dot -> pred); gate with NEW=rgw8 over rg pool + rggen.
```
Then add `rggen` (and `rgw8` if it passes) to driver5's combined greedy. Peak 3 GB (the train.csv rowid scan in
`r7_rg_fam.py`); 30 MB disk. Check that `r7_gen_ev` reports 0 missing.
**Leak.** Same file rglgb already consumes through `--gen`: fit on impressions before each cutoff plus warm-up
clicks from the history lists (no post-cutoff clicks in any history, their audit 0/708k). rglgb with it carried 1:1.

## R7 [RUNNING in logs_r6/r7_driver5.sh: r7_team_greedy.py Z=1 STEPS=96 -> submission_r7_allz.csv] probit-z columns + 96 Caruana steps
Copy `r6_team_greedy.py` to `r7_team_greedy.py` (don't edit drivers or the r6 file). Add env `Z=1`: build
`Xva`/`Xev` columns as `norm.ppf(rankdata(s)/(len(s)+1))` instead of `rk(s)`. Add env `STEPS` (default 48)
passed to `caruana`. The output stays `rankdata(Xev @ w)/(n+1)`. Run driver5's combined greedy twice (rank/48 and
Z=1 STEPS=96) and keep the higher held-out. Measured on the 10 picked families: Z +0.00003 4/4, 96 steps +0.00001 4/4.
3 GB, about 60 min at 96 steps (twice the 48-step time). Leak: none (blending only).

## R8 [DROPPED: cut: low expected gain (user, 1 Nov night); driver7 stopped while waiting] rg LightGBM with `--userprop --histdisp`, seed 4 (`rgfx`)
Both flags are computed at load time from files that already exist (`events.parquet`, `din_wals_<cutoff>.npz` for
every cutoff incl. the final 24–26 Jan and 27 Jan), so no frame rebuild. If `r7_rg_lgbx.py` does not pass these
flags through, add them by calling `train_lgb.add_userprop` / `add_histdisp(df, cutoff)` on each part after
`add_gen`, the way train_lgb.main does. Val: `r7_rg_lgbx.py --mode val --seeds 4 --userprop --histdisp --pred-out
$FEAT/val_pred_rg4fx_1737676800.parquet` (7 GB gate, as R1) → `r7_rg_fam.py … rgfx` → gate `NEW=rgfx` over the rg
pool + rgsd. Final as R1 (`--mode submit`, ~15 min on the cached frames). Disk: 30 MB. Leak: userprop uses warm-up
history before TRAIN_START plus pre-cutoff events; histdisp uses the cutoff's WALS and the row's own history.

## R4 spec (discoverer) [DROPPED: cut: low expected gain]: rg columns inside our tsfx24g bag
If there is RAM and time after R2/R3/R6: join `wals9_dotavg, wals9_dotavg_dev, wals8b_dot, wals8b_dot_dev,
wals8b_dotavg_dev, gen_p, gen_p_dev, gen_dot` (rowid-keyed from the rg4 val/day/first frames and `gen_<cutoff>`
parquets, mapped to our cache rows with `data/rg/repo/data/rows.parquet` row order = train.npz) into the
tsfx24g val cache as extra columns, rerun `r6_q28_family.py` val, gate. Proxy says ≤ +0.00005 beyond R6, and it moves
our bag toward rglgb (lower diversity). Cost: val cache 5.5 GB, final 6.6 GB, about 6 GB of disk (14 GB free now).
