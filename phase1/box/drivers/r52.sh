#!/usr/bin/env bash
# R52 (Marsellus): same as r25j26.sh but branch inputs = mx_a + sph_* cols of the production (_lw) and R18g caches (box/r52_extra.py).
# box1 (osprey 11:47 load-balance): R25 twin of osprey's J26-K24 arm-a net = box4_j26 recipe (expo + G6 + L14 b0 per-day cols, MNL net
# box3_mnlx.py LOSS=mnl, seeds 0-3, rank-avg) with DATA_DIR = box1's R25 K24 cache (box/work/i2c_r25gb1; rows == k24, val+final).
# Vector-free inputs reused: k24 expo_val / m15 expo_final (k24 final rows), box/work/k24/g6x_{val,final}.npz (G6=1), L14 b0 cols jobs/m22/data_l15/l14.
cd "$(dirname "$0")/../.."; . .venv/bin/activate; set -u
C=box/work/i2c_r25gb1; W=box/work/r25j26; T=box1_j26k24r25mv; L14=/home/dcvetkovic/work/nesto/jobs/m22/data_l15/l14; mkdir -p $W
say() { echo "$(date -u '+%F %T') UTC $*"; }
for m in val final; do f=$([ $m = val ] && echo $W/mx_mv_va.npy || echo $W/mx_mv_fev.npy); [ -f $f ] || MODE=$m BASE=$W/mx_a OUT=$W/mx_mv python -u box/r52_extra.py >> box/logs/r52_inputs.log 2>&1 || { say "inputs $m FAILED"; exit 1; }; done
say "inputs ok"
net() { s=$1; m=$2
  if [ $m = val ]; then [ -f $C/v_${T}_va_seed$s.npy ] || EXPO_TR=$W/mx_mv_tr.npy EXPO_VA=$W/mx_mv_va.npy LOSS=mnl SEED=$s TAG=$T \
      DATA_DIR=$C CACHE_PRE=v_ N_THREADS=8 OMP_NUM_THREADS=8 python box/box3_mnlx.py val > box/logs/${T}_s$s.log 2>&1
  else [ -f $C/${T}_ev_seed$s.npy ] || EXPO_TR=$W/mx_mv_ftr.npy EXPO_EV=$W/mx_mv_fev.npy LOSS=mnl SEED=$s TAG=$T \
      DATA_DIR=$C FINAL_K=24 N_THREADS=8 OMP_NUM_THREADS=8 python box/box3_mnlx.py final > box/logs/${T}_final_s$s.log 2>&1; fi; }
for s in 0 1 2 3; do net $s val & net $s final & done
wait; say "nets done"
for s in 0 1 2 3; do echo "  s$s: $(grep -h 'val AUC' box/logs/${T}_s$s.log | tail -1)"; done
python - <<PY
import numpy as np; from scipy.stats import rankdata
C="$C/"; T="$T"
a=[np.load(C+f"v_{T}_va_seed{s}.npy") for s in range(4)]; e=[np.load(C+f"{T}_ev_seed{s}.npy") for s in range(4)]
np.save(C+f"v_{T}_va.npy", sum(rankdata(x) for x in a)/(4*len(a[0]))); np.save(C+f"{T}_ev.npy", sum(rankdata(x) for x in e)/(4*len(e[0])))
print("seed corr val", np.round(np.corrcoef([rankdata(x) for x in a])[0,1:],4))
PY
python box/gate.py gate --name $T --val $C/v_${T}_va.npy --val-rows $C/v_Rva.npy > box/logs/${T}_gate.log 2>&1
python box/pretest.py --name ${T}_c10b4 --val $C/v_${T}_va.npy --val-rows $C/v_Rva.npy > box/logs/${T}_pretest.log 2>&1
grep -h -E '^GATE' box/logs/${T}_gate.log; grep -h -E 'alone|^PRETEST' box/logs/${T}_pretest.log
U=box/work/${T}_up; mkdir -p $U; cp $C/v_${T}_va.npy $U/${T}_va.npy; cp $C/v_Rva.npy $U/${T}_Rva.npy; cp $C/${T}_ev.npy $U/${T}_ev.npy; cp $C/final_Rev.npy $U/${T}_Rev.npy
for f in va Rva ev Rev; do python box/ghrel.py upload box-results $U/${T}_$f.npy; done
touch $W/DONE_mv; say "done"
