#!/usr/bin/env bash
# Marsellus 08:08 (fan 11-way runs to >= 64 workers): GRID C seeds 2-7 on the leading configs, so each is read as an 8-SEED BAG (pre-declared object).
# Order: r84v all 9 configs (leads the P5 swap read), then rgxg6cv / rgxg6r9192v at 31 leaves. Same script/params as phase 1; NT=8 x PAR=11.
set -uo pipefail; cd "$(dirname "$0")/../.."
for spec in "r84v ../box5_dl/r84r/x 15 31 63" "rgxg6cv ../box5_dl/r6c 31" "rgxg6r9192v ../box5_dl/r6r 31"; do
  set -- $spec; F=$1; P=$2; shift 2; LS="$*"
  for L in $LS; do for M in 200 500 1000; do for S in 2 3 4 5 6 7; do echo "$F $P $L $M $S"; done; done; done
done | xargs -P ${PAR:-11} -L 1 bash -c '. .venv/bin/activate; O=box/work/box5_gridC/${0}_l${2}_m${3}; mkdir -p $O; [ -f $O/box5_r95clogit_s${4}_va.npy ] && exit 0
  MODE=val SEED=$4 FR=$1 OUT=$O LEAVES=$2 MINDATA=$3 NT=${NT:-8} NMAX=600 python -u box/box5_r95_clogit.py > box/logs/gridC/${0}_l${2}_m${3}_s$4.log 2>&1'
echo "GRID C seeds 2-7 done $(date -u +%T)"
