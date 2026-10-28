#!/usr/bin/env bash
# Stage 1 (RESEARCH_PLAN_2.md): uncertainty-aware item fitting arms, day 4 then day 6. Summary lines in logs_pt2/stage1.out.
set -u
cd "$(dirname "$0")"
PY="${PY:-$HOME/AppData/Local/Python/pythoncore-3.14-64/python.exe}"
run () { # $1 = day, $2 = tag, rest = args
  VAL_DAY=$1 K_SVD=14 N_THREADS=${N_THREADS:-6} "$PY" sphere_fit.py --epochs 60 --tag "_$2" "${@:3}" 2>&1 \
    | grep -v -i "warn\|detach\|say(f" > "logs_pt2/s1_d$1_$2.log"
  echo "d$1 $2 (${*:3}): $(tail -1 logs_pt2/s1_d$1_$2.log)"
}
run 4 loo    --lr 0.001
run 4 xfit   --lr 0.001 --xfit 1
run 4 fixb   --lr 0.001 --fixbeta 4.5
run 4 xfixb  --lr 0.001 --xfit 1 --fixbeta 4.5
run 4 noise  --lr 0.001 --unoise 0.3
run 4 xnoise --lr 0.001 --xfit 1 --unoise 0.3
run 4 prior  --lr 0.001 --prior 2.0
for t in loo xfit xnoise; do
  case $t in loo) args="--lr 0.001";; xfit) args="--lr 0.001 --xfit 1";; xnoise) args="--lr 0.001 --xfit 1 --unoise 0.3";; esac
  run 6 $t $args
done
echo STAGE1_DONE
