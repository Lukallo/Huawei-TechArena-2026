#!/usr/bin/env bash
# box3: MNL exposure net + G6 (K24): val seed 1 (confirm) + final seeds 0,1; gate seed 1 and the 2-seed val average.
set -e; cd "$(dirname "$0")/../.."; . .venv/bin/activate
D=box/work/k24; W=box/work/box3
val() { EXPO_TR=$W/mx_g6_tr.npy EXPO_VA=$W/mx_g6_va.npy LOSS=mnl SEED=$1 TAG=box3_mnlx_g6 DATA_DIR=$D CACHE_PRE=v_ N_THREADS=30 \
  /usr/bin/time -v python box/box3_mnlx.py val > box/logs/box3_mnlx_g6_s$1.log 2>&1; }
fin() { EXPO_TR=$W/mx_g6_ftr.npy EXPO_EV=$W/mx_g6_fev.npy LOSS=mnl SEED=$1 TAG=box3_mnlx_g6 DATA_DIR=$D FINAL_K=24 N_THREADS=30 \
  /usr/bin/time -v python box/box3_mnlx.py final > box/logs/box3_mnlx_g6_final_s$1.log 2>&1; }
val 1 & fin 0 & fin 1 & wait
python box/gate.py gate --name box3_mnlx_g6_s1 --val $D/v_box3_mnlx_g6_va_seed1.npy --val-rows $D/v_Rva.npy > box/logs/box3_gate_mnlx_g6_s1.log 2>&1 || true
python - <<'PY'
import numpy as np; from scipy.stats import rankdata
D="box/work/k24/"; a=np.load(D+"v_box3_mnlx_g6_va_seed0.npy"); b=np.load(D+"v_box3_mnlx_g6_va_seed1.npy")
np.save(D+"v_box3_mnlx_g6s01_va.npy",(rankdata(a)+rankdata(b))/(2*len(a)))
e0=np.load(D+"box3_mnlx_g6_ev_seed0.npy"); e1=np.load(D+"box3_mnlx_g6_ev_seed1.npy")
np.save(D+"box3_mnlx_g6s01_ev.npy",(rankdata(e0)+rankdata(e1))/(2*len(e0)))
print("seed corr val", np.corrcoef(rankdata(a),rankdata(b))[0,1], "ev", np.corrcoef(rankdata(e0),rankdata(e1))[0,1])
PY
python box/gate.py gate --name box3_mnlx_g6s01 --val $D/v_box3_mnlx_g6s01_va.npy --val-rows $D/v_Rva.npy > box/logs/box3_gate_mnlx_g6s01.log 2>&1 || true
touch $W/MNLG6B_DONE
