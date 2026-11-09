#!/usr/bin/env bash
# Section 13 follow-up: pipeline validation at cutoff day 6 on real data and on the pinned twin, same flags as
# run_twin_overnight.sh, caches with prefix d6_. Compare the day-4 -> day-6 gain in reality vs the twin.
set -u
cd "$(dirname "$0")"; REPO="$(pwd)"
PY="${PY:-$HOME/.venvs/techarena/Scripts/python.exe}"
LOGDIR="$REPO/data/twin_logs"; mkdir -p "$LOGDIR"
MODEL="PSKIP=1 UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 K_SVD=14 SPH=1 MF=1 FT=1 EV=1"
for d in "$REPO/data" "$REPO/data/twin_b5.75"; do
  n=$(basename "$d"); mkdir -p "$d/run6"
  ( cd "$d/run6" && env $MODEL VAL_DAY=6 CACHE_X=1 CACHE_PRE=d6_ DATA_DIR="$d" "$PY" "$REPO/pipeline.py" val ) > "$LOGDIR/day6_$n.txt" 2>&1
  rm -f "$d/d6_Xtr.npy"
  echo "$n: $(grep -ho 'VAL LightGBM AUC: [0-9.]*' "$LOGDIR/day6_$n.txt" | tail -1)"
done
