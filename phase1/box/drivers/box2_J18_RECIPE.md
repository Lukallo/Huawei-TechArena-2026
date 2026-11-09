# box2 J18 / J20 / J21 recipe (exact commands, 2 Nov)

All of it runs in a loop-magpie worktree at **d874297** (`git worktree add --detach ../job_j18 d874297`), with `BOX` = the box repo
root (its `.venv`, `data/{train,eval,meta}.npz`, `adx/`, and the K24 caches in `box/work/k24` from `box/drivers/fam2.sh k24 24`).
In the worktree: `ln -s $BOX/adx adx` (box3_g5_extra G6 reads `adx/pool_rg/pool_r6_rg.npz`). The driver scripts live in the worktree
root; copies are here in `box/drivers/box2_*.sh` (paths inside point at `/home/dcvetkovic/work/perftest/...`: edit `B`/`BOXR`).

1. **Columns (L1 + L14 b0 per day, L1+L14 pack, Q11/Q23 expo, L28 expoB), val days 1-4 and final days 1-7:**
   `BOX=$BOX ARMS="l15_l14h l15_l1l14" FINAL_ARMS="l15_l1" bash mg_l15_driver.sh dry` -> `... smoke` (SMOKE_LIN=l14 SMOKE_EXPOB=1) ->
   `BOX=$BOX ARMS="l15_l14h l15_l1l14" FINAL_ARMS="l15_l1" CP=22 NT=16 ARM_P=2 nohup bash mg_l15_driver.sh run`.
   Default L1CFG / L14CFG of the driver (L1: K=16 INIT=svd WS=0.1 LAM=3 SW=20 A=0.3 BIAS=0; L14 b0: K=24 SPH=8 SPH_MODE=end ...).
   Outputs: `data_l15/{l1,l14,l1l14}/mg_head_<lin>_<mode>_c<d>.npz`, `box/work/l15/expoB_{val,final}.npz`; the expo block is
   `$BOX/box/work/k24/expo_{val,final}.npz` (built by box/family.py EXPO step, e.g. stage A `box/drivers/box2_j18A.sh`).
   ~15 min val + final together on 96 cores; cols ~2.3 GB per process.
2. **G5 / G6 extra block (box3), merged with L28:** for m in val final:
   `[G6=1] MODE=$m CACHE=$BOX/box/work/k24 [PRE=v_] MERGE=box/work/l15/expoB_$m.npz OUT=box/work/l15/expoBg{5,6}_$m.npz DATA_DIR=data .venv/bin/python -u $BOX/box/box3_g5_extra.py`
3. **J18 single model** = mg_head.py STEP=head with LIN=l1l14, **XCOLS='.'** (every production cache column), EXPO = the k24 expo
   npz, EXPO_EXTRA = expoBg5/expoBg6, MNL=0, NSEED=4, NT=24: `NR=600 bash box2_j18_head.sh val box2_j18g6 EXPO_EXTRA=box/work/l15/expoBg6_val.npz`
   and final `NR=850 bash box2_j18_head.sh final box2_j18g6 EXPO_EXTRA=box/work/l15/expoBg6_final.npz` (600 = per-seed val peak,
   x1.42 for the final). Frame 3,158,600 rows x 318 cols (val); 9.4 GB val, 18 GB final; ~10 min val / 35 min final.
   Results: G5 0.81678, G6 0.81687 (stage A prod+expo family 0.81435).
4. **J20 / J21 heads** (l15_l14h head + G5 / G6): `bash box2_j20_head.sh val|final`, `ARM=l15_l14hg6 XF=expoBg6 bash box2_jg_head.sh val|final`.
For K20: point CACHE at a K20 cache (fam2.sh k20 20) and rerun steps 1-3 in a separate worktree (the column files are per cache rows).
