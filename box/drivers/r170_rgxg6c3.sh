#!/usr/bin/env bash
# box1 R170: rgxg6 member at origin C3 (box2 10:00 split). rg4 frames at SC = C3 (cuts C0/C1/C2 x {day, first}, end C3; score C3 val)
# -> rgx (box1_r7_expo_frames_d6.py c3) -> rgg6 / rgxg6 (box1_rgg6_frames_d6.py c3) -> r7_rg_lgbx.py val --val-cutoff C3 --extra rgxg6, seeds 0..6
A=/home/dcvetkovic/work/nesto/jobs/adarsh-r7-1; J8=/home/dcvetkovic/work/nesto/jobs/j8; H=/home/dcvetkovic/work/nesto/Huawei-TechArena-2026
PYA=$A/.venv/bin/python; PYH=$H/.venv/bin/python; L=$H/box/logs; D=86400; S=1737590400
cd $A/data/rg/repo; export POLARS_MAX_THREADS=4 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
specs=""; for k in 3 2 1; do c=$((S - k*D)); for t in day first; do specs="$specs $c,$t,$S"; done; done; specs="$specs $S,val,0"
pids=""; for s in $specs; do IFS=, read c t e <<< "$s"; f=data/feat/rg4_${c}_${t}_${e}.parquet; [ -f $f ] && continue
  ($PYA -u train_lgb.py --build "$s" --tag rg4 > $L/r170c3_build_${c}_${t}_${e}.log 2>&1) & pids="$pids $!"; done
for p in $pids; do wait $p || { echo BUILD_FAIL; exit 1; }; done; echo "$(date -u +%T) rg4 frames done"
export POLARS_MAX_THREADS=16 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 POOL=$H/adx/pool_rg/pool_r6_rg.npz
cd $J8 || exit 1
$PYH -u $H/box/box1_r7_expo_frames_d6.py c3 > $L/r170c3_rgx.log 2>&1 || { echo RGX_FAIL; exit 1; }; echo "$(date -u +%T) rgx done"
$PYH -u $H/box/box1_rgg6_frames_d6.py c3 > $L/r170c3_g6.log 2>&1 || { echo G6_FAIL; exit 1; }; echo "$(date -u +%T) rgxg6 done"
O=$H/box/work/r170/rgxg6c3; mkdir -p $O
for s in 0 1 2 3 4 5 6; do (OMP_NUM_THREADS=12 .venv/bin/python -u r7_rg_lgbx.py --mode val --val-cutoff $S --extra rgxg6 --seeds $s --pred-out $O/val_pred_rgxg6c3_s$s.parquet > $L/r170c3_lgbx_s$s.log 2>&1) & done; wait
ls $O/val_pred_rgxg6c3_s*.parquet | wc -l; echo "$(date -u +%T) R170_RGXG6C3_DONE"
