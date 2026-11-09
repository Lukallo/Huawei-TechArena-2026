#!/usr/bin/env bash
# box4 J37: 4-seed J26a K24 = J26 arm a (expo + G6 + L14 b0, inputs box/work/box4_j26/mx_a_*) seeds 2,3 val + final added to
# seeds 0,1; 4-seed rank average; gates (box4 wrapper): vs pool + live kept (head-to-head with the 2-seed +0.00026) and on top of
# kept + 2-seed box4_j26a (replacement check); upload box4_j26a4s_{va,Rva,ev,Rev}.npy.
#   nohup bash box/drivers/box4_j37.sh > box/logs/box4_j37.log 2>&1 &
set -euo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); cd $B; . .venv/bin/activate
PK="python $B/box/drivers/box4_peak.py"; C=$B/box/work/k24; W=$B/box/work/box4_j26; T=box4_j26a
say() { echo "$(date -u '+%F %T') UTC $*"; }
say "J37 start"
net() { s=$1; m=$2
  if [ $m = val ]; then [ -f $C/v_${T}_va_seed$s.npy ] || EXPO_TR=$W/mx_a_tr.npy EXPO_VA=$W/mx_a_va.npy LOSS=mnl SEED=$s TAG=$T \
      DATA_DIR=$C CACHE_PRE=v_ N_THREADS=22 $PK python box/box3_mnlx.py val > box/logs/${T}_s$s.log 2>&1
  else [ -f $C/${T}_ev_seed$s.npy ] || EXPO_TR=$W/mx_a_ftr.npy EXPO_EV=$W/mx_a_fev.npy LOSS=mnl SEED=$s TAG=$T \
      DATA_DIR=$C FINAL_K=24 N_THREADS=22 $PK python box/box3_mnlx.py final > box/logs/${T}_final_s$s.log 2>&1; fi; }
net 2 val & net 3 val & net 2 final & net 3 final & wait
for s in 2 3; do echo "  a s$s: $(grep -h 'val AUC' box/logs/${T}_s$s.log | tail -1)"; done
python - <<'PY'
import numpy as np, json; from scipy.stats import rankdata
C = "box/work/k24/"; T = "box4_j26a"
V = [rankdata(np.load(C + f"v_{T}_va_seed{s}.npy")) for s in range(4)]; E = [rankdata(np.load(C + f"{T}_ev_seed{s}.npy")) for s in range(4)]
np.save(C + "v_box4_j26a4s_va.npy", sum(V) / (4 * len(V[0]))); np.save(C + "box4_j26a4s_ev.npy", sum(E) / (4 * len(E[0])))
print("seed corr val", np.round(np.corrcoef(V), 4)[0].tolist(), "| 2s vs 4s val", round(np.corrcoef(V[0] + V[1], sum(V))[0, 1], 5),
      "ev", round(np.corrcoef(E[0] + E[1], sum(E))[0, 1], 5))
PY
for base in live8 live8_plus_j26a; do g=box/logs/box4_gate_j37_$base.log
  [ -s $g ] || bash box/drivers/box4_gate.sh box4_kept/kept_$base.json gate --name box4_j26a4s_vs_$base \
      --val $C/v_box4_j26a4s_va.npy --val-rows $C/v_Rva.npy > $g 2>&1 || true
  echo "  4s vs $base: $(grep -h -E '^GATE|alone|house refit' $g | tr '\n' ' ')"; done
U=box/work/box4_upload; N=box4_j26a4s
cp $C/v_${N}_va.npy $U/${N}_va.npy; cp $C/v_Rva.npy $U/${N}_Rva.npy; cp $C/${N}_ev.npy $U/${N}_ev.npy; cp $C/final_Rev.npy $U/${N}_Rev.npy
for f in va Rva ev Rev; do python box/ghrel.py upload box-results $U/${N}_$f.npy; done
say "J37 done"
