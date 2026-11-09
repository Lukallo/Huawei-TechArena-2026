#!/usr/bin/env bash
# GRID C phase 3: caches (K24 cache alone; K16 cache + J26 arm-a inputs), 9 configs x seeds {0,1}, after phase 1 frees its threads.
set -uo pipefail; cd "$(dirname "$0")/../.."; . .venv/bin/activate; G=box/work/box5_gridC; mkdir -p box/logs/gridC
# licence-safe line B (Marsellus 02:00): started immediately; phase 2 (rg frames) paused meanwhile
run() { F=$1; D=$2; L=$3; M=$4; S=$5; O=$G/${F}_l${L}_m${M}; mkdir -p $O; [ -f $O/box5_r95clogit_s${S}_va.npy ] && return
  FEAT=$( [ $F = k24cache ] && echo cache || echo j26 ) DIR=$D SEED=$S LEAVES=$L MINDATA=$M OUT=$O NT=16 NMAX=600 python -u box/box5_clogit_cache.py > box/logs/gridC/${F}_l${L}_m${M}_s$S.log 2>&1; }
export -f run; export G
for F in k24cache k16j26; do D=$([ $F = k24cache ] && echo box/work/k24 || echo box/work/k16); for L in 15 31 63; do for M in 200 500 1000; do for S in 0 1; do echo "$F $D $L $M $S"; done; done; done; done | xargs -P ${PAR:-4} -L 1 bash -c 'run $0 $1 $2 $3 $4'
echo "GRID C phase 3 (caches) training done $(date -u +%T)"
