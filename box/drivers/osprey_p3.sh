#!/usr/bin/env bash
# osprey (box6) p3: decorrelation screen by objective. Same J26 K20 arm-a inputs, val; LOSS=bce (independent per-row logistic,
# no slate softmax) and LOSS=bce + JRC=1 (bce + 11-way softmax term), seeds 0/1, EMA 0.999 6 epochs (p2 recipe). Then gate the
# 2-seed rank average ADDED to the exact combo8 set (rho vs combo8 is the screen: J39 at 0.98 added 0).
set -uo pipefail
cd "$(dirname "$0")/../.."; . .venv/bin/activate
C=box/work/k20; W=box/work/box6_j26k20; PK=box/drivers/box6_peak.py; L=box/logs; K8=../box6_dl/c8/kept_combo8_local.json
run() { a=$1; s=$2; shift 2; T=osp3_$a; [ -f $C/v_${T}_va_seed$s.npy ] || env "$@" EMA=0.999 EPOCHS=6 EXPO_TR=$W/mx_a_tr.npy EXPO_VA=$W/mx_a_va.npy SEED=$s TAG=$T \
    DATA_DIR=$C CACHE_PRE=v_ N_THREADS=22 python $PK python box/box3_mnlx.py val > $L/${T}_s$s.log 2>&1
  echo "$a s$s: $(grep -E '^epoch' $L/${T}_s$s.log | awk '{print $NF}' | tr '\n' ' ')| $(grep -h 'SlateNet' $L/${T}_s$s.log)"; }
run bce 0 LOSS=bce & run bce 1 LOSS=bce & run bjrc 0 LOSS=bce JRC=1 & run bjrc 1 LOSS=bce JRC=1 & wait
for a in bce bjrc; do T=osp3_$a
  python - <<P
import numpy as np; from scipy.stats import rankdata
C="$C/"; a,b=(np.load(C+f"v_$T"+f"_va_seed{s}.npy") for s in (0,1)); np.save(C+"v_${T}_va.npy",(rankdata(a)+rankdata(b))/(2*len(a)))
print("$a seed corr", round(np.corrcoef(rankdata(a),rankdata(b))[0,1],4))
P
  bash box/drivers/box6_gate.sh $K8 gate --name ${T}_add_c8 --val $PWD/$C/v_${T}_va.npy --val-rows $PWD/$C/v_Rva.npy > $L/${T}_gate_c8.log 2>&1
  echo "$a vs combo8: $(grep -hE 'alone|house refit|^GATE' $L/${T}_gate_c8.log | tr '\n' ' ' | cut -c1-300)"
done
echo "OSPREY_P3_DONE $(date -u +%T)"
