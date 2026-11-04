#!/bin/bash
# box6 R172 paired control: same trainer file as the arm with PRETRAIN unset.
# usage: TRAINER=<file> TAG=<tag> SEEDS="4 5 6 7" LEGS="va d6 ev" NT=12 bash box/drivers/box6_r172_control.sh
set -e
TRAINER=${TRAINER:-box/fableB_np11_at6a9610f.py}; TAG=${TAG:-fableB_np11ctl6}; SEEDS=${SEEDS:-"4 5 6 7"}; LEGS=${LEGS:-"va d6 ev"}; NT=${NT:-12}
PY=${PY:-.venv/bin/python}; VP='box/work/vec/sphfit_c{CUT}_k24_r25gb1.npy'
for s in $SEEDS; do (
  for leg in $LEGS; do
    if [ "$leg" = va ]; then ROWS=adx/pool_rg/pool_r6_rg.npz; YROWS=; elif [ "$leg" = d6 ]; then ROWS=box/work/fableB/box5_d6_rows.npy; YROWS=box/work/fableB/box5_d6_y.npy; else ROWS=; YROWS=; fi
    MODE=$leg SEED=$s NT=$NT VPAT="$VP" OUT=box/work/fableB ROWS=$ROWS YROWS=$YROWS TAG=$TAG EPOCHS=4 EPOCHS_PRE=2 \
      $PY -u $TRAINER > box/logs/${TAG}_${leg}_s${s}.log 2>&1
  done ) & done
wait; echo R172_CONTROL_DONE
