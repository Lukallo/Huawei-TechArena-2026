#!/usr/bin/env bash
set -u; cd "$(dirname "$0")"; PY="${PY:-$HOME/AppData/Local/Python/pythoncore-3.14-64/python.exe}"
run () { VAL_DAY=$1 K_SVD=14 N_THREADS=6 "$PY" sphere_fit.py --epochs 40 --tag "_$2" "${@:3}" 2>&1 | grep -v -i "warn\|detach\|say(f" > "logs_pt2/s1b_d$1_$2.log"
  echo "d$1 $2 (${*:3}): $(grep 'best dev' logs_pt2/s1b_d$1_$2.log | sed -E 's/.*val within ([0-9.]+) .*vs start ([0-9.]+).*/val \1 start \2/')"; }
run 4 ucu1  --lr 0.001 --ucu 1.0
run 4 ucu01 --lr 0.001 --ucu 0.1
run 4 ucu10 --lr 0.001 --ucu 10
echo S1B_DONE
