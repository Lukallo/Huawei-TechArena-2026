#!/bin/bash
# J12: Russ-YANG LightGBM with --extra rgxl1 / rgl1, seeds 0,1,2 (MODE val|submit), then map onto pool rows.
R=/home/dcvetkovic/work/nesto/Huawei-TechArena-2026; W=/home/dcvetkovic/work/nesto/jobs/j8; L=$R/box/logs; F=data/rg/repo/data/feat
PY=$W/.venv/bin/python; cd $W; export POLARS_MAX_THREADS=8 OMP_NUM_THREADS=10; MODE=${MODE:-val}
run() { x=$1
  if [ $MODE = val ]; then /usr/bin/time -v $PY -u r7_rg_lgbx.py --mode val --seeds 0,1,2 --extra $x --pred-out $F/val_pred_j12_$x.parquet > $L/j12_lgbx_val_$x.log 2>&1 && touch J12_${x}_VAL_DONE
  else /usr/bin/time -v $PY -u r7_rg_lgbx.py --mode submit --seeds 0,1,2 --extra $x --out data/rg/repo/submission_j12_$x.csv > $L/j12_lgbx_sub_$x.log 2>&1 && \
    $PY -c "import polars as pl; d=pl.read_csv('data/rg/repo/submission_j12_$x.csv', schema_overrides={'rowid': pl.String}); c=[k for k in d.columns if k!='rowid'][0]; d.rename({c:'pred'}).select('rowid','pred').write_parquet('$F/j12_${x}_eval.parquet')" && touch J12_${x}_SUB_DONE; fi; }
for x in ${ARMS:-rgxl1 rgl1}; do run $x & done; wait
