#!/usr/bin/env bash
# J8 add-on: rgxe seeds 3-6 (val now, submit once J8's submit frames exist), to bag with seed 0. Markers ../jobs/j8/RGXE_S{1,2}_{VAL,SUB}_DONE
W=/home/dcvetkovic/work/nesto/jobs/j8; PY=$W/.venv/bin/python; L=/home/dcvetkovic/work/nesto/Huawei-TechArena-2026/box/logs; F=data/rg/repo/data/feat
cd $W; export POLARS_MAX_THREADS=8 OMP_NUM_THREADS=10
run() { s=$1
  [ -f RGXE_S${s}_VAL_DONE ] || { /usr/bin/time -v $PY -u r7_rg_lgbx.py --mode val --seeds $s --extra rgx --pred-out $F/val_pred_rgxe_s$s.parquet > $L/j8_lgbx_val_s$s.log 2>&1 && touch RGXE_S${s}_VAL_DONE; }
  until [ -f RGXE_SUB_DONE ]; do sleep 60; done          # J8 main driver has built rgx_ submit frames + seed 0
  [ -f RGXE_S${s}_SUB_DONE ] || { /usr/bin/time -v $PY -u r7_rg_lgbx.py --mode submit --seeds $s --extra rgx --out data/rg/repo/submission_rgxe_s$s.csv > $L/j8_lgbx_sub_s$s.log 2>&1 && touch RGXE_S${s}_SUB_DONE; }
}
run 3 & run 4 & run 5 & run 6 & wait; echo "seeds done $(date +%T)"
