#!/usr/bin/env bash
# osprey (box6) pre-test 1: J26 all-blocks MNL net (arm a: expo + G6 + L14, K20) capacity / regularisation knobs of
# r5b_slatenet_expo.py (via box/box3_mnlx.py), val only, seed 0, vs the J26 K20 control (D 64, DROP 0.1, EMA 0, 8 epochs: 0.81690;
# seed 1 0.81689; per-epoch val peaks ~epoch 6 then flattens). One knob per arm, then gate the winner.
#   ARMS="d128 ema drop2 d128e" nohup bash box/drivers/osprey_p1.sh > box/logs/osprey_p1.out 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."; . .venv/bin/activate
C=box/work/k20; W=box/work/box6_j26k20; PK=box/drivers/box6_peak.py; L=box/logs
knob() { case $1 in d128) echo "D=128";; d96) echo "D=96";; ema) echo "EMA=0.999";; ema9995) echo "EMA=0.9995";; drop2) echo "DROP=0.2";;
         d128e) echo "D=128 EMA=0.999";; ep12e) echo "EPOCHS=12 EMA=0.999";; wd1e3) echo "WD=1e-3";; noise) echo "NOISE=0.05";; *) return 1;; esac; }
run() { a=$1; T=osp1_$a; [ -f $C/v_${T}_va_seed0.npy ] || env $(knob $a) EXPO_TR=$W/mx_a_tr.npy EXPO_VA=$W/mx_a_va.npy LOSS=mnl SEED=0 TAG=$T \
    DATA_DIR=$C CACHE_PRE=v_ N_THREADS=${NT:-22} python $PK python box/box3_mnlx.py val > $L/${T}.log 2>&1
  echo "$a [$(knob $a)]: $(grep -E '^epoch' $L/${T}.log | awk '{print $NF}' | tr '\n' ' ')| $(grep -h 'SlateNet' $L/${T}.log) $(grep -h 'peak RSS' $L/${T}.log | cut -c1-60)"; }
for a in ${ARMS:-d128 ema drop2 d128e}; do run $a & done; wait
echo "OSPREY_P1_DONE $(date -u +%T)"
