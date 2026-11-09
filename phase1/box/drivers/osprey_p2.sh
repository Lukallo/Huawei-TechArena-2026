#!/usr/bin/env bash
# osprey (box6) pre-test 2: taste x exposure interaction block (box/osprey_inter.py) in the J26 K20 arm-a MNL net, val seed 0.
# Control = J26 K20 arm a seed 0 (0.81690, 8 ep). Arms: x = +30 interaction cols; xe = x + EMA 0.999; e6 = EMA, 6 epochs (stop at the
# p1 peak); xe6 = x + EMA, 6 epochs.
set -uo pipefail
cd "$(dirname "$0")/../.."; . .venv/bin/activate
C=box/work/k20; W=box/work/box6_j26k20; O=box/work/osprey; PK=box/drivers/box6_peak.py; L=box/logs
run() { a=$1; shift; T=osp2_$a; [ -f $C/v_${T}_va_seed0.npy ] || env "$@" LOSS=mnl SEED=0 TAG=$T DATA_DIR=$C CACHE_PRE=v_ N_THREADS=22 \
    python $PK python box/box3_mnlx.py val > $L/${T}.log 2>&1
  echo "$a [$*]: $(grep -E '^epoch' $L/${T}.log | awk '{print $NF}' | tr '\n' ' ')| $(grep -h 'SlateNet' $L/${T}.log)"; }
X="EXPO_TR=$O/mx_ax_tr.npy EXPO_VA=$O/mx_ax_va.npy"; A="EXPO_TR=$W/mx_a_tr.npy EXPO_VA=$W/mx_a_va.npy"
run x $X & run xe $X EMA=0.999 & run e6 $A EMA=0.999 EPOCHS=6 & run xe6 $X EMA=0.999 EPOCHS=6 & wait
echo "OSPREY_P2_DONE $(date -u +%T)"
