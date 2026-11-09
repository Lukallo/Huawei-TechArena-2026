#!/usr/bin/env bash
# GRID C phase 1 (Marsellus 01:37): R95's 11-way softmax LGB on the r84v_ frames, leaves {15,31,63} x min_data {200,500,1000} x seeds {0,1},
# n* and n*/2 saved per run (box/work/box5_gridC/<frame>_l<L>_m<M>/box5_r95clogit_s<S>{,_half}_va.npy). 6 runs in parallel x 16 threads.
set -uo pipefail; cd "$(dirname "$0")/../.."; . .venv/bin/activate; G=box/work/box5_gridC; mkdir -p $G box/logs/gridC
FRAME=${FRAME:-r84v}; FR=${FR:-../box5_dl/r84r/x}; SEEDS=${SEEDS:-"0 1"}
run() { L=$1; M=$2; S=$3; O=$G/${FRAME}_l${L}_m${M}; mkdir -p $O; [ -f $O/box5_r95clogit_s${S}_va.npy ] && return
  MODE=val SEED=$S FR=$FR OUT=$O LEAVES=$L MINDATA=$M NT=${NT:-16} NMAX=600 python -u box/box5_r95_clogit.py > box/logs/gridC/${FRAME}_l${L}_m${M}_s$S.log 2>&1; }
export -f run; export G FR FRAME NT
for L in 15 31 63; do for M in 200 500 1000; do for S in $SEEDS; do echo "$L $M $S"; done; done; done | xargs -P ${PAR:-6} -L 1 bash -c 'run $0 $1 $2'
echo "GRID C phase 1 ($FRAME) training done $(date -u +%T)"; grep -h "VAL R95" box/logs/gridC/${FRAME}_*.log | wc -l
