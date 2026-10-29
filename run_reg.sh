#!/usr/bin/env bash
# 29 Oct: does regularisation let the MNL net train past its epoch-6 peak (0.81302) instead of overfitting?
# Arms on the tsf K24 cache (pt2tsx24_), 12 epochs each, one at a time, after cutoff_test.py.
set -u; cd "$(dirname "$0")"; PY="${PY:-$HOME/AppData/Local/Python/pythoncore-3.14-64/python.exe}"
until grep -q "recency  vs all" logs_pt2/cutoff_test.log 2>/dev/null; do sleep 60; done
run () { env LOSS=mnl SEED=0 EPOCHS=12 CACHE_PRE=pt2tsx24_ DATA_DIR="$PWD/data" N_THREADS=8 TAG=mnl_reg_$1 "${@:2}" "$PY" slatenet.py val > "logs_pt2/nn_val_reg_$1.log" 2>&1
  echo "$1 (${*:2}): $(grep -o 'val AUC [0-9.]*' logs_pt2/nn_val_reg_$1.log | tr '\n' ' ')"; }
run cocktail WD=0.05 WD_EMB=0.05 DROP=0.2 EMA=0.999 NOISE=0.1
run ema EMA=0.999
echo REG_DONE
