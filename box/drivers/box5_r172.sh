#!/usr/bin/env bash
# R172 box5 share (osprey 13:00): twin seeds 4-7 at origins C4 / C6 / C7 = box/box6_r172_twin.py + box6_r172_fmt.py (code read by box5),
# QS .23 QRHO .12, OMP 4 each. Args: list of "d cut" pairs. Output box/work/r172/c<d>_s<seed>/.
set -uo pipefail; cd "$(dirname "$0")/../.."; . .venv/bin/activate; mkdir -p box/logs/r172
run() { d=$1; cut=$2; s=$3; O=box/work/r172/c${d}_s${s}; mkdir -p $O; [ -f $O/train.npz ] && return
  TWIN_OUT=$O TWIN_CUT=$cut TWIN_QS=.23 TWIN_QRHO=.12 TWIN_SEED=$s OMP_NUM_THREADS=4 python -u box/box6_r172_twin.py > box/logs/r172/c${d}_s$s.log 2>&1 \
  && TWIN_OUT=$O TWIN_CUT=$cut python -u box/box6_r172_fmt.py >> box/logs/r172/c${d}_s$s.log 2>&1; echo "c$d s$s exit $?"; }
for pair in "$@"; do set -- $pair; for s in 4 5 6 7; do run $1 $2 $s & done; done; wait
echo "R172 box5 batch done $(date -u +%T)"
