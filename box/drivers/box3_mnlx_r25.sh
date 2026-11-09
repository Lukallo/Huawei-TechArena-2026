#!/usr/bin/env bash
# R40 (box3): R25 K24 twin of box3_mnlx_g6s01 = MNL exposure net + G6 (box/box3_mnlx.py, r5b_slatenet_expo.py unchanged),
# seeds 0,1, on the R25 K24 cache (box/work/i2c_r25gb1, built by item2cols.sh _r25gb1). Only DATA_DIR changes: the expo + G6
# exposure-branch inputs are vector-free (magpie R40), so box/work/box3/mx_g6_{tr,va,ftr,fev}.npy are reused (rows asserted).
# Val starts at once; the final starts as soon as the R25 final cache's final_Rev lands (pipeline.py final's own bag is unused).
#   nohup bash box/drivers/box3_mnlx_r25.sh > box/logs/box3_mnlx_r25.log 2>&1 &
# Out: box-results box3_mnlx_g6r25s01_{va,Rva,ev,Rev}.npy (same layout as box3_mnlx_g6s01).
set -euo pipefail; cd "$(dirname "$0")/../.."; . .venv/bin/activate
W=box/work/i2c_r25gb1; F=$W/F; M=box/work/box3; K=box/work/k24; T=box3_mnlx_g6r25; NT=${NT:-24}
say() { echo "$(date -u '+%F %T') UTC $*"; }
[ -f $W/VAL_CACHE_DONE ] && cmp -s $K/v_Rva.npy $W/v_Rva.npy && cmp -s $K/v_Rtr.npy $W/v_Rtr.npy || { echo "R25 val cache missing or rows differ"; exit 1; }
val() { [ -f $W/v_${T}_va_seed$1.npy ] || EXPO_TR=$M/mx_g6_tr.npy EXPO_VA=$M/mx_g6_va.npy LOSS=mnl SEED=$1 TAG=$T DATA_DIR=$W CACHE_PRE=v_ \
  N_THREADS=$NT python box/box3_mnlx.py val > box/logs/${T}_s$1.log 2>&1; }
fin() { [ -f $F/${T}_ev_seed$1.npy ] || EXPO_TR=$M/mx_g6_ftr.npy EXPO_EV=$M/mx_g6_fev.npy LOSS=mnl SEED=$1 TAG=$T DATA_DIR=$F FINAL_K=24 \
  N_THREADS=$NT python box/box3_mnlx.py final > box/logs/${T}_final_s$1.log 2>&1; }
say "val seeds 0,1 start"; val 0 & p0=$!; val 1 & p1=$!
until [ -f $F/final_Rev.npy ]; do sleep 30; done; sleep 20
cmp -s $K/final_Rev.npy $F/final_Rev.npy && cmp -s $K/final_Rtr.npy $F/final_Rtr.npy || { echo "R25 final rows differ from k24"; exit 1; }
[ -f $F/final_meta.txt ] || printf "K_SVD=24\nSPHFIT_TAG=_r25gb1\n" > $F/final_meta.txt
say "final cache ready (rows = k24's); finals seeds 0,1 start"; fin 0 & p2=$!; fin 1 & p3=$!
wait $p0 $p1 $p2 $p3; say "nets done"
python - <<PY
import numpy as np; from scipy.stats import rankdata
W, F, T = "$W", "$F", "$T"
a, b = np.load(f"{W}/v_{T}_va_seed0.npy"), np.load(f"{W}/v_{T}_va_seed1.npy"); e0, e1 = np.load(f"{F}/{T}_ev_seed0.npy"), np.load(f"{F}/{T}_ev_seed1.npy")
np.save(f"{W}/v_box3_mnlx_g6r25s01_va.npy", (rankdata(a) + rankdata(b)) / (2 * len(a)))
np.save(f"{F}/box3_mnlx_g6r25s01_ev.npy", (rankdata(e0) + rankdata(e1)) / (2 * len(e0)))
print("seed corr val", round(np.corrcoef(rankdata(a), rankdata(b))[0, 1], 4), "ev", round(np.corrcoef(rankdata(e0), rankdata(e1))[0, 1], 4), "| ev rows", len(e0))
PY
N=box3_mnlx_g6r25s01
python box/gate.py gate --name $N --val $W/v_${N}_va.npy --val-rows $W/v_Rva.npy > box/logs/box3_gate_$N.log 2>&1 || true
python box/pretest.py --name ${N}_c10b4 --val $W/v_${N}_va.npy --val-rows $W/v_Rva.npy --base $M/repro/c10b4/combo10bag4_va.npy > box/logs/box3_pretest_$N.log 2>&1 || true
grep -hE "^GATE|^PRETEST|alone" box/logs/box3_gate_$N.log box/logs/box3_pretest_$N.log
U=$M/upload_r25; mkdir -p $U; cp $W/v_${N}_va.npy $U/${N}_va.npy; cp $W/v_Rva.npy $U/${N}_Rva.npy; cp $F/${N}_ev.npy $U/${N}_ev.npy; cp $F/final_Rev.npy $U/${N}_Rev.npy
for f in va Rva ev Rev; do python box/ghrel.py upload box-results $U/${N}_$f.npy; done
say "$N done"
