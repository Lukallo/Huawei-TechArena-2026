#!/bin/bash
# fable-B NP11 driver (pre-registered 13:10 UTC 4 Nov): 4 seeds x 3 legs (va -> d6 -> ev per seed, 4 streams in parallel).
# Run from the repo root on a box with data/train.npz, data/eval.npz and adx/pool_rg/pool_r6_rg.npz. ~24 threads per stream.
#   NT=24 nohup bash box/drivers/fableB_np11.sh > box/logs/fableB_np11_driver.log 2>&1 &
set -e; ROOT=$(pwd); PY=${PY:-$ROOT/.venv/bin/python}; NT=${NT:-24}; SEEDS=${SEEDS:-"0 1 2 3"}
mkdir -p box/work/vec box/work/fableB box/logs
for c in 1737417600 1737504000 1737590400 1737676800 1737763200 1737849600 1737936000; do
  [ -f box/work/vec/sphfit_c${c}_k24_r25gb1.npy ] || (cd box/work/vec && $PY $ROOT/box/ghrel.py download box-results sphfit_c${c}_k24_r25gb1.npy)
done
if [ -n "$PRETRAIN_va$PRETRAIN_d6$PRETRAIN_ev" ]; then for c in 1737676800 1737849600 1737936000; do   # R172 twin vectors (osprey 13:08: aca200de / 40ea8466 / be75fff8)
  [ -f box/work/vec/sphfit_c${c}_k24_r172.npy ] || (cd box/work/vec && $PY $ROOT/box/ghrel.py download box-results-3 sphfit_c${c}_k24_r172.npy); done; fi
for f in box5_d6_rows.npy box5_d6_y.npy; do [ -f box/work/fableB/$f ] || (cd box/work/fableB && ($PY $ROOT/box/ghrel.py download box-results-3 $f || $PY $ROOT/box/ghrel.py download box-results $f)); done   # box2 13:00: the d6 files live on box-results-3
md5sum box/work/fableB/box5_d6_rows.npy | grep -q ^dec258b6 || { echo "box5_d6_rows md5 != dec258b6"; exit 1; }
md5sum box/work/fableB/box5_d6_y.npy | grep -q ^1d9fc130 || { echo "box5_d6_y md5 != 1d9fc130"; exit 1; }
# R172 arm: PRETRAIN_va / PRETRAIN_d6 / PRETRAIN_ev = comma-separated twin dirs (twin.npz + truth.npz, generated at that leg's score cut); TAG defaults to fableB_np11pt
run() { local pt; eval pt=\$PRETRAIN_$1; MODE=$1 SEED=$2 NT=$NT VPAT='box/work/vec/sphfit_c{CUT}_k24_r25gb1.npy' OUT=box/work/fableB ROWS=$3 YROWS=$4 PRETRAIN=${pt:-} EPOCHS_PRE=${EPOCHS_PRE:-2} ${TAG:+TAG=$TAG} $PY -u box/fableB_np11.py > box/logs/${TAG:-fableB_np11$( [ "${V2:-0}" = 1 ] && echo v2 )$( [ -n "$pt" ] && echo pt )}_$1_s$2.log 2>&1
  if [ -n "$pt" ] && ! grep -q "pretrain events [1-9]" box/logs/${TAG:-fableB_np11$( [ "${V2:-0}" = 1 ] && echo v2 )pt}_$1_s$2.log; then echo "R172 GUARD: $1 s$2 ran WITHOUT pretraining (no 'pretrain events' in its log) -> outputs removed"; rm -f box/work/fableB/${TAG:-fableB_np11$( [ "${V2:-0}" = 1 ] && echo v2 )pt}_$1_s$2*.npy; return 1; fi; }   # mia 13:55
for s in $SEEDS; do
  ( run va $s adx/pool_rg/pool_r6_rg.npz "" && run d6 $s box/work/fableB/box5_d6_rows.npy box/work/fableB/box5_d6_y.npy && run ev $s "" "" ) &
done
wait; echo NP11_DONE
