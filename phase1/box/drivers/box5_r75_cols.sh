#!/usr/bin/env bash
# R75 (coordinator 3 Nov 17:57) column blocks on box5's K24 lineage (box/work/k24, rows = box1's K24), all into box/work/box5_r75:
#   L14 b0 per-day cols (magpie mg_head.py STEP=cols, the J26 b0 config; worktree ../box5_j26) val d1-4 / final d1-7,
#   L28 expoB (mg_l28_expoB.py) val / final, J40d rare-item cols (box/box5_j40d_cols.py K=24) d1-7 + assemble,
#   R55 drift (box4's r55_drift_{val,final}.npz from box-results, K24 rows asserted later). Resumable.
#   nohup bash box/drivers/box5_r75_cols.sh > box/logs/box5_r75_cols.log 2>&1 &
set -uo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); J=$(cd $B/../box5_j26 && pwd -P); cd $B; . .venv/bin/activate
PK="python $B/box/drivers/box4_peak.py"; C=$B/box/work/k24; W=$B/box/work/box5_r75; mkdir -p $W/l14 $W/j40d $W/dl
L14="MG_ADAPTERS=mg_l9_adapters K=24 SPH=8 SPH_MODE=end W0=0 ANC=0.3 WSNC=0.1 INIT=svd WS=0.1 LAM=3 SW=20 A=0.3 BIAS=0 IVAR=1 SKAGG=mean"
say() { echo "$(date -u '+%F %T') UTC $*"; }
export POOL=$B/adx/pool_rg/pool_r6_rg.npz
say "R75 cols start"
(cd $W/dl && for f in r55_drift_val.npz r55_drift_final.npz; do [ -f $f ] || python $B/box/ghrel.py download box-results $f >/dev/null; done; md5sum r55_drift_*.npz)
cols() { m=$1; d=$2; p=$([ $m = val ] && echo v_ || echo final_); o=$W/l14/mg_head_l14_${m}_c$d.npz
  [ -f $o ] || (cd $J && env $L14 STEP=cols LIN=l14 HMODE=$m DAY=$d CACHE=$C PRE=$p CD=$W/l14 OMP_NUM_THREADS=4 \
     OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 $PK $B/.venv/bin/python -u mg_head.py > $B/box/logs/box5_r75_l14_${m}_d$d.log 2>&1)
  [ -f $o ] && echo "  l14 $m d$d ok" || echo "  l14 $m d$d FAILED"; }
expob() { m=$1; p=$([ $m = val ] && echo v_ || echo final_); o=$W/expoB_$m.npz
  [ -f $o ] || (cd $J && env MODE=$m CACHE=$C PRE=$p EXPO=$C/expo_$m.npz OUT=$o OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
     $PK $B/.venv/bin/python -u mg_l28_expoB.py > $B/box/logs/box5_r75_expoB_$m.log 2>&1)
  [ -f $o ] && echo "  expoB $m ok" || echo "  expoB $m FAILED"; }
j40() { d=$1; o=$W/j40d/part_c$d.npz
  [ -f $o ] || STEP=cut DAY=$d CACHE=$C K=24 W=$W/j40d OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 $PK python -u box/box5_j40d_cols.py > box/logs/box5_r75_j40d_d$d.log 2>&1
  [ -f $o ] && echo "  j40d d$d ok" || echo "  j40d d$d FAILED"; }
export -f cols expob j40; export PK C W J B L14
{ for d in 1 2 3 4; do echo "cols val $d"; done; for d in 1 2 3 4 5 6 7; do echo "cols final $d"; done
  echo "expob val"; echo "expob final"; for d in 1 2 3 4 5 6 7; do echo "j40 $d"; done; } | xargs -P 20 -L 1 bash -c '$0 "$@"'
# rerun any OpenBLAS-segfaulted J40d day once, single file at a time
for d in 1 2 3 4 5 6 7; do [ -f $W/j40d/part_c$d.npz ] || j40 $d; done
for m in val final; do [ -f $W/j40d_$m.npz ] || STEP=assemble MODE=$m CACHE=$C K=24 W=$W/j40d OUT=$W/j40d_$m.npz python box/box5_j40d_cols.py; done
ok=1; for d in 1 2 3 4; do [ -f $W/l14/mg_head_l14_val_c$d.npz ] || ok=0; done; for d in 1 2 3 4 5 6 7; do [ -f $W/l14/mg_head_l14_final_c$d.npz ] || ok=0; done
for f in expoB_val expoB_final j40d_val j40d_final; do [ -f $W/$f.npz ] || ok=0; done
[ $ok = 1 ] && say "R75 COLS_OK" || say "R75 cols INCOMPLETE"
