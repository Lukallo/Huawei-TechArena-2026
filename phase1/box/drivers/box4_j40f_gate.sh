#!/usr/bin/env bash
# box4 J40f stage gate (day-4 cutoff): sphfit_x arms ctrl / bu (SF_BU=0.3) / is (SF_ISCALE=30), full fit + two user halves each,
# reading box/work/k24's ft file with the production flags; outputs to box/work/box4_sf (production sphfit files untouched).
#   nohup bash box/drivers/box4_j40f_gate.sh > box/logs/box4_j40f_gate.log 2>&1 &
set -uo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); cd $B; . .venv/bin/activate
O=$B/box/work/box4_sf; PK="python $B/box/drivers/box4_peak.py"
run() { a=$1; h=$2; env=$3; o=$O/$a$([ $h -ge 0 ] && echo _h$h).npy; [ -f $o ] && return 0
  env DATA_DIR=box/work/k24 VAL_DAY=4 K_SVD=24 FT_LOGW=0.3 FT_EPOCHS=16 N_THREADS=4 SF_UHALF=$h SF_OUT=$o $env \
    $PK python -u box/box4_sphfit_x.py > box/logs/box4_sf_$a$([ $h -ge 0 ] && echo _h$h).log 2>&1; }
echo "$(date -u '+%F %T') UTC J40f stage gate start"
for spec in "ctrl SF_BU=0" "bu SF_BU=0.3" "is SF_ISCALE=30"; do set -- $spec
  for h in -1 0 1; do run $1 $h $2 & done; done; wait
for a in ctrl bu is; do echo "== $a"; grep -hE "start within|best dev|ISCALE within|BU t_u|Maximum resident" box/logs/box4_sf_$a.log; done
python box/box4_sf_cab.py box/work/k24/sphfit_c1737676800_k24_lw.npy $O ctrl bu is
echo "$(date -u '+%F %T') UTC J40f stage gate done"
