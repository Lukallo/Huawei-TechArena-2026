#!/usr/bin/env bash
# box5: J26 K16 arm a, two more seeds (2,3) on the SAME inputs as box5_j26k16.sh (box/work/box5_j26k16/mx_a_*), then the
# 4-seed rank average box5_j26k16a4 (seeds 0-3), gated vs pool + live kept and over + box5_mnlx_g6s01_k16, uploaded.
#   nohup bash box/drivers/box5_j26k16a_s23.sh > box/logs/box5_j26k16a_s23.log 2>&1 &
set -euo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); cd $B; . .venv/bin/activate
PK="python $B/box/drivers/box4_peak.py"; C=$B/box/work/k16; W=$B/box/work/box5_j26k16; T=box5_j26k16a
say() { echo "$(date -u '+%F %T') UTC $*"; }
net() { s=$1; m=$2
  if [ $m = val ]; then [ -f $C/v_${T}_va_seed$s.npy ] || EXPO_TR=$W/mx_a_tr.npy EXPO_VA=$W/mx_a_va.npy LOSS=mnl SEED=$s TAG=$T \
      DATA_DIR=$C CACHE_PRE=v_ N_THREADS=22 $PK python box/box3_mnlx.py val > box/logs/${T}_s$s.log 2>&1
  else [ -f $C/${T}_ev_seed$s.npy ] || EXPO_TR=$W/mx_a_ftr.npy EXPO_EV=$W/mx_a_fev.npy LOSS=mnl SEED=$s TAG=$T \
      DATA_DIR=$C FINAL_K=16 N_THREADS=22 $PK python box/box3_mnlx.py final > box/logs/${T}_final_s$s.log 2>&1; fi; }
say "J26 K16 a seeds 2,3 start"
net 2 val & net 3 val & net 2 final & net 3 final & wait
for s in 2 3; do echo "  a s$s: $(grep -h 'val AUC' box/logs/${T}_s$s.log | tail -1)"; done
python - <<'PY'
import numpy as np; from scipy.stats import rankdata
C = "box/work/k16/"; T = "box5_j26k16a"
va = [np.load(C + f"v_{T}_va_seed{s}.npy") for s in range(4)]; ev = [np.load(C + f"{T}_ev_seed{s}.npy") for s in range(4)]
np.save(C + f"v_{T}4_va.npy", sum(rankdata(x) for x in va) / (4 * len(va[0])))
np.save(C + f"{T}4_ev.npy", sum(rankdata(x) for x in ev) / (4 * len(ev[0])))
r = lambda L: np.round(np.corrcoef([rankdata(x) for x in L]), 4)
print("seed corr val\n", r(va), "\nev\n", r(ev))
PY
N=${T}4
for base in live8 live8_plus_mnlg6; do g=box/logs/box5_gate_${N}_$base.log
  [ -s $g ] || bash box/drivers/box5_gate.sh box5_kept/kept_$base.json gate --name ${N}_vs_$base \
      --val $C/v_${N}_va.npy --val-rows $C/v_Rva.npy > $g 2>&1 || true
  echo "  ${N} vs $base: $(grep -h -E '^GATE|alone|house refit' $g | tr '\n' ' ')"
done
U=box/work/box5_upload; mkdir -p $U
cp $C/v_${N}_va.npy $U/${N}_va.npy; cp $C/v_Rva.npy $U/${N}_Rva.npy; cp $C/${N}_ev.npy $U/${N}_ev.npy; cp $C/final_Rev.npy $U/${N}_Rev.npy
for f in va Rva ev Rev; do python box/ghrel.py upload box-results $U/${N}_$f.npy; done
say "J26 K16 a 4-seed done"
