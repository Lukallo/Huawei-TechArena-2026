#!/usr/bin/env bash
# Single-LightGBM VAL_DAY=4 gates queued after run_sphfit.sh (one pipeline at a time to stay within RAM).
set -u
cd "$(dirname "$0")"
PY="${PY:-$HOME/AppData/Local/Python/pythoncore-3.14-64/python.exe}"
R="$PWD"
until grep -q "SPHFIT_DONE" logs_pt2/sphfit.out 2>/dev/null; do sleep 60; done
BASE="PSKIP=1 UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 K_SVD=14 SPH=1 MF=1 FT=1 EV=1 WARM=1 WARM_W=0.5"
gate () { # $1 = prefix, rest = extra env
  mkdir -p "logs_pt2/run_g_$1"
  ( cd "logs_pt2/run_g_$1" && env $BASE "${@:2}" VAL_DAY=4 CACHE_X=1 CACHE_PRE=$1 DATA_DIR="$R/data" "$PY" "$R/pipeline.py" val ) > "logs_pt2/gate_$1.log" 2>&1
  rm -f "data/$1Xtr.npy"
  echo "gate $1 (${*:2}): $(grep 'VAL LightGBM' logs_pt2/gate_$1.log | tail -1)  (warm baseline 0.81068)"
}
gate pt2cc_ COCLICK=1
gate pt2cct_ COCLICK=1 TARGETS=all
echo GATES_DONE
