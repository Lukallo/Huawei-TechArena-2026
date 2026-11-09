#!/usr/bin/env bash
# QUEUE J8: rebuild Adarsh's rggen + rgxe (adarsh-p-p-pushed-that@6822198, worktree ../jobs/j8, read-only use) on the rg4 frames
# JOB-adarsh-r7-1 built (../jobs/j8/data/rg/repo -> ../jobs/adarsh-r7-1/data/rg/repo). Outputs: ../jobs/j8/out_j8/{va,ev}_{rggen,rgxe}.npy
#   nohup bash box/drivers/j8.sh > box/logs/j8.log 2>&1 &        markers: ../jobs/j8/{RGGEN,RGXE_VAL,RGXE_SUB,J8}_DONE
set -e
W=/home/dcvetkovic/work/nesto/jobs/j8; PY=$W/.venv/bin/python; L=/home/dcvetkovic/work/nesto/Huawei-TechArena-2026/box/logs
F=data/rg/repo/data/feat; T="/usr/bin/time -v"; cd $W; mkdir -p out_j8
export POLARS_MAX_THREADS=8 OMP_NUM_THREADS=10
say() { echo "$(date '+%F %T') $*"; }
step() { local n=$1; shift; say "start $n"; $T "$@" > $L/j8_$n.log 2>&1; say "end $n $(grep 'Maximum resident' $L/j8_$n.log)"; }
# 1. rggen (gen_p of the rg gen features), as JOB-adarsh-r7-1's map_rggen step
if [ ! -f RGGEN_DONE ]; then
  $PY -c "import polars as pl; F='$F'
for c, o in ((1737676800, 'rggen_val'), (1737936000, 'rggen_eval')):
    pl.read_parquet(f'{F}/gen_{c}.parquet', columns=['rowid', 'gen_p']).rename({'gen_p': 'pred'}).write_parquet(f'{F}/{o}.parquet')"
  step map_rggen $PY -u r7_box_map.py pool_r6_rg.npz data/rg/repo/train.csv out_j8 rggen $F/rggen_val.parquet $F/rggen_eval.parquet
  grep -v '^\s' $L/j8_map_rggen.log; touch RGGEN_DONE
fi
# 2. rgxe val: exposure columns per val frame, then LightGBM seed 0 with --extra rgx
if [ ! -f RGXE_VAL_DONE ]; then
  step rgx_val $PY -u r7_expo_frames.py val
  step lgbx_val $PY -u r7_rg_lgbx.py --mode val --seeds 0 --extra rgx --pred-out $F/val_pred_rgxe.parquet
  grep -E 'AUC|auc' $L/j8_lgbx_val.log | tail -3; touch RGXE_VAL_DONE
fi
# 3. rgxe submit: wait for lgb_sub's submit frames (first-target frames + eval frame), all quiet for 3 min
need="rg4_1737676800_first_1737936000 rg4_1737763200_first_1737936000 rg4_1737849600_first_1737936000 rg4_1737936000_eval_0
      rg4_1737676800_day_1737936000 rg4_1737763200_day_1737936000 rg4_1737849600_day_1737936000"
if [ ! -f RGXE_SUB_DONE ]; then
  until ok=1; for n in $need; do f=$F/$n.parquet; { [ -f $f ] && [ $(( $(date +%s) - $(stat -c %Y $f) )) -gt 180 ]; } || ok=0; done; [ $ok = 1 ]; do sleep 60; done
  say "submit frames present"
  step rgx_sub $PY -u r7_expo_frames.py submit
  step lgbx_sub $PY -u r7_rg_lgbx.py --mode submit --seeds 0 --extra rgx --out data/rg/repo/submission_rgxe.csv
  $PY -c "import polars as pl; d=pl.read_csv('data/rg/repo/submission_rgxe.csv', schema_overrides={'rowid': pl.String}); c=[x for x in d.columns if x!='rowid'][0]; d.rename({c:'pred'}).select('rowid','pred').write_parquet('$F/rgxe_eval.parquet'); print('submit cols', d.columns, len(d))"
  touch RGXE_SUB_DONE
fi
step map_rgxe $PY -u r7_box_map.py pool_r6_rg.npz data/rg/repo/train.csv out_j8 rgxe $F/val_pred_rgxe.parquet $F/rgxe_eval.parquet
grep -v '^\s' $L/j8_map_rgxe.log
touch J8_DONE; say "J8 done"
