#!/usr/bin/env bash
# box4 J23 K24 arm: MNL exposure net + G6 (box3_mnlg6b.sh adapted), seeds 2,3: val + final for both, 2-seed rank average,
# gate (box4 wrapper vs box4's copy of the live kept set), upload box4_mnlx_g6s23_{va,Rva,ev,Rev}.npy to box-results.
# Inputs box/work/box4/mx_g6_{tr,va,ftr,fev}.npy = hstack(K24 expo_{val,final}.npz, box4_g6x_{val,final}.npz), rows asserted.
#   nohup bash box/drivers/box4_mnlg6b.sh > box/logs/box4_mnlg6b.log 2>&1 &
set -e; cd "$(dirname "$0")/../.."; . .venv/bin/activate
D=box/work/k24; W=box/work/box4; TAG=box4_mnlx_g6; PK="python box/drivers/box4_peak.py"
echo "=== J23 box4 K24 seeds 2,3 start $(date -u '+%F %T') UTC"
val() { [ -f $D/v_${TAG}_va_seed$1.npy ] || EXPO_TR=$W/mx_g6_tr.npy EXPO_VA=$W/mx_g6_va.npy LOSS=mnl SEED=$1 TAG=$TAG DATA_DIR=$D CACHE_PRE=v_ \
  N_THREADS=22 $PK python box/box3_mnlx.py val > box/logs/${TAG}_s$1.log 2>&1; }
fin() { [ -f $D/${TAG}_ev_seed$1.npy ] || EXPO_TR=$W/mx_g6_ftr.npy EXPO_EV=$W/mx_g6_fev.npy LOSS=mnl SEED=$1 TAG=$TAG DATA_DIR=$D FINAL_K=24 \
  N_THREADS=22 $PK python box/box3_mnlx.py final > box/logs/${TAG}_final_s$1.log 2>&1; }
val 2 & v2=$!; val 3 & v3=$!; fin 2 & f2=$!; fin 3 & f3=$!
wait $v2; wait $v3; wait $f2; wait $f3
for s in 2 3; do grep -hE "AUC|Maximum resident" box/logs/${TAG}_s$s.log | tail -2; done
python - <<'PY'
import numpy as np; from scipy.stats import rankdata
D="box/work/k24/"; T="box4_mnlx_g6"
a=np.load(D+f"v_{T}_va_seed2.npy"); b=np.load(D+f"v_{T}_va_seed3.npy")
np.save(D+"v_box4_mnlx_g6s23_va.npy",(rankdata(a)+rankdata(b))/(2*len(a)))
e0=np.load(D+f"{T}_ev_seed2.npy"); e1=np.load(D+f"{T}_ev_seed3.npy")
np.save(D+"box4_mnlx_g6s23_ev.npy",(rankdata(e0)+rankdata(e1))/(2*len(e0)))
print("seed corr val", np.corrcoef(rankdata(a),rankdata(b))[0,1], "ev", np.corrcoef(rankdata(e0),rankdata(e1))[0,1])
PY
bash box/drivers/box4_gate.sh box4_kept/kept_live8.json gate --name box4_mnlx_g6s23 --val $PWD/$D/v_box4_mnlx_g6s23_va.npy \
  --val-rows $PWD/$D/v_Rva.npy > box/logs/box4_gate_mnlx_g6s23.log 2>&1 || true
grep -E "^GATE|house refit|alone" box/logs/box4_gate_mnlx_g6s23.log
U=box/work/box4_upload; mkdir -p $U
cp $D/v_box4_mnlx_g6s23_va.npy $U/box4_mnlx_g6s23_va.npy; cp $D/v_Rva.npy $U/box4_mnlx_g6s23_Rva.npy
cp $D/box4_mnlx_g6s23_ev.npy $U/box4_mnlx_g6s23_ev.npy; cp $D/final_Rev.npy $U/box4_mnlx_g6s23_Rev.npy
for f in va Rva ev Rev; do python box/ghrel.py upload box-results $U/box4_mnlx_g6s23_$f.npy; done
touch $W/MNLG6B_DONE; echo "=== J23 box4 done $(date -u '+%F %T') UTC"
