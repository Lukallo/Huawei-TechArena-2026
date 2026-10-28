#!/usr/bin/env bash
# 28 Oct: does iterate averaging (SWA) lift the sphere fit past its +0.001 ceiling? Control: prod fit, day 4 within 0.7942
# (start 0.7931). Gate (RESEARCH_PLAN_2): +0.001 over the control at day 4 and day 6.
set -u; cd "$(dirname "$0")"; PY="${PY:-$HOME/AppData/Local/Python/pythoncore-3.14-64/python.exe}"
run () { VAL_DAY=$1 K_SVD=14 N_THREADS=4 "$PY" sphere_fit.py --dev random --tag "_$2" "${@:3}" 2>&1 | grep -v -i "warn\|detach\|say(f" > "logs_pt2/swa_d$1_$2.log"
  echo "d$1 $2 (${*:3}): $(grep 'best dev' logs_pt2/swa_d$1_$2.log | sed -E 's/.*best dev ([0-9.]+): val within ([0-9.]+) .*vs start ([0-9.]+).*/dev \1 val \2 start \3/')"; }
run 4 swa1 --lr 0.001 --swa 3 --patience 4 --epochs 40
run 4 swa2 --lr 0.0005 --swa 4 --patience 5 --epochs 60
echo SWA_DONE
