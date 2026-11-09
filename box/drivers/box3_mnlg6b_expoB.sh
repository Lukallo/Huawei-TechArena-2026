#!/usr/bin/env bash
# box3: MNL exposure net + G6 + L28 expoB (K24), val seeds 0,1; gate each and the 2-seed rank average.
set -e; cd "$(dirname "$0")/../.."; . .venv/bin/activate
D=box/work/k24; W=box/work/box3
val() { EXPO_TR=$W/mx_g6b_tr.npy EXPO_VA=$W/mx_g6b_va.npy LOSS=mnl SEED=$1 TAG=box3_mnlx_g6b DATA_DIR=$D CACHE_PRE=v_ N_THREADS=44 \
  /usr/bin/time -v python box/box3_mnlx.py val > box/logs/box3_mnlx_g6b_s$1.log 2>&1; }
val 0 & val 1 & wait
python - <<'PY'
import numpy as np; from scipy.stats import rankdata
D="box/work/k24/"; a=np.load(D+"v_box3_mnlx_g6b_va_seed0.npy"); b=np.load(D+"v_box3_mnlx_g6b_va_seed1.npy")
np.save(D+"v_box3_mnlx_g6bs01_va.npy",(rankdata(a)+rankdata(b))/(2*len(a)))
PY
for n in g6b_va_seed0 g6b_va_seed1 g6bs01_va; do
  python box/gate.py gate --name box3_mnlx_$n --val $D/v_box3_mnlx_$n.npy --val-rows $D/v_Rva.npy > box/logs/box3_gate_mnlx_$n.log 2>&1 || true
done
touch $W/MNLG6B_EXPOB_DONE
