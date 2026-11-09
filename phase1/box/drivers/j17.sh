#!/usr/bin/env bash
# QUEUE J17 (box1): more Russ-YANG training frames. Clean test (box4 design): their val mode at --val-cutoff 1737849600
# (26 Jan), --days 3 vs --days 5 (frames 21-25 Jan, all with real past), plain rglgb (gen + event-aggs), standalone AUC
# on the day-6 first events. Frames are built one process per frame (their builder is single-threaded per frame).
# Uses hw_comp@3af1b2d in ../jobs/adarsh-r7-1/data/rg/repo (frames cached there, new names only).
#   nohup bash box/drivers/j17.sh > box/logs/j17.log 2>&1 &      markers ../jobs/adarsh-r7-1/J17_{FRAMES,D3,D5}_DONE
R=/home/dcvetkovic/work/nesto/jobs/adarsh-r7-1; PY=$R/.venv/bin/python; L=/home/dcvetkovic/work/nesto/Huawei-TechArena-2026/box/logs
cd $R/data/rg/repo; export POLARS_MAX_THREADS=4 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
D=86400; S6=1737849600; S7=1737936000
specs=""
for k in 1 2 3 4 5; do c=$((S6 - k*D)); for t in day first; do specs="$specs $c,$t,$S6"; done; done
specs="$specs $S6,val,0"
for k in 4 5; do c=$((S7 - k*D)); for t in day first; do specs="$specs $c,$t,$S7"; done; done   # submit --days 5 extras
echo "$(date +%T) frames to build:"; pids=""
for s in $specs; do
  IFS=, read c t e <<< "$s"; f=data/feat/rg4_${c}_${t}_${e}.parquet
  [ -f $f ] && { echo "  have $f"; continue; }
  echo "  build $s"; (/usr/bin/time -v $PY -u train_lgb.py --build "$s" --tag rg4 > $L/j17_build_${c}_${t}_${e}.log 2>&1) & pids="$pids $!"
done
for p in $pids; do wait $p; done; touch $R/J17_FRAMES_DONE; echo "$(date +%T) frames done"
export OMP_NUM_THREADS=10
for d in 3 5; do
  [ -f $R/J17_D${d}_DONE ] && continue
  /usr/bin/time -v $PY -u train_lgb.py --mode val --val-cutoff $S6 --days $d --target both --tag rg4 --gen --event-aggs --pred-tag rg4d$d > $L/j17_val_d$d.log 2>&1 && touch $R/J17_D${d}_DONE &
done; wait
grep -h "validation AUC" $L/j17_val_d3.log $L/j17_val_d5.log; echo "$(date +%T) J17 clean test done"
