#!/usr/bin/env bash
# box4 J47d: avgsals K24 cache (box/work/k24avg, J47) + J43's 163-col inputs (J26a + J40d rare-item block, box/work/box4_j40dk24/mx_d_*;
# rows identical, asserted in J47/J43), MNL nets seeds 0,1, rank avg; pretest over combo10 + box4 gates vs kept and over kept +
# box4_j40dk24 (replacement of J43's net). Waits on J47's four net OUTPUT FILES (not on process names). Upload box4_j47d_*.
#   nohup bash box/drivers/box4_j47d.sh > box/logs/box4_j47d.log 2>&1 &
set -euo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); cd $B; . .venv/bin/activate
PK="python $B/box/drivers/box4_peak.py"; A=$B/box/work/k24avg; D=$B/box/work/box4_j40dk24; K24=$B/box/work/k24; T=box4_j47d
say() { echo "$(date -u '+%F %T') UTC $*"; }
say "J47d waiting for J47's net outputs"
until [ -f $A/v_box4_j47_va_seed0.npy ] && [ -f $A/v_box4_j47_va_seed1.npy ] && [ -f $A/box4_j47_ev_seed0.npy ] && [ -f $A/box4_j47_ev_seed1.npy ]; do sleep 30; done
say "J47 nets done; J47d nets"
net() { s=$1; m=$2
  if [ $m = val ]; then [ -f $A/v_${T}_va_seed$s.npy ] || EXPO_TR=$D/mx_d_tr.npy EXPO_VA=$D/mx_d_va.npy LOSS=mnl SEED=$s TAG=$T \
      DATA_DIR=$A CACHE_PRE=v_ N_THREADS=22 $PK python box/box3_mnlx.py val > box/logs/${T}_s$s.log 2>&1
  else [ -f $A/${T}_ev_seed$s.npy ] || EXPO_TR=$D/mx_d_ftr.npy EXPO_EV=$D/mx_d_fev.npy LOSS=mnl SEED=$s TAG=$T \
      DATA_DIR=$A FINAL_K=24 N_THREADS=22 $PK python box/box3_mnlx.py final > box/logs/${T}_final_s$s.log 2>&1; fi; }
net 0 val & net 1 val & net 0 final & net 1 final & wait
for s in 0 1; do echo "  s$s: $(grep -h 'val AUC' box/logs/${T}_s$s.log | tail -1)"; done
python - <<'PY'
import numpy as np, json; from scipy.stats import rankdata
A = "box/work/k24avg/"; T = "box4_j47d"; P = "/home/dcvetkovic/work/perftest/Huawei-TechArena-2026/box/work/k24/"
a, b = (np.load(A + f"v_{T}_va_seed{s}.npy") for s in (0, 1)); e0, e1 = (np.load(A + f"{T}_ev_seed{s}.npy") for s in (0, 1))
np.save(A + f"v_{T}_va.npy", (rankdata(a) + rankdata(b)) / (2 * len(a))); np.save(A + f"{T}_ev.npy", (rankdata(e0) + rankdata(e1)) / (2 * len(e0)))
print("seed corr val", round(np.corrcoef(rankdata(a), rankdata(b))[0, 1], 4), "ev", round(np.corrcoef(rankdata(e0), rankdata(e1))[0, 1], 4))
K = json.load(open("box4_kept/kept_live8.json"))
K.append(dict(name="box4_j40dk24", w=8.0, val=P + "v_box4_j40dk24_va.npy", val_rows=P + "v_Rva.npy", ev=P + "box4_j40dk24_ev.npy", ev_rows=P + "final_Rev.npy"))
json.dump(K, open("box4_kept/kept_live8_plus_j40dk24.json", "w"), indent=1)
PY
python box/pretest.py --name ${T}_vs_combo10 --val $A/v_${T}_va.npy --val-rows $K24/v_Rva.npy --base box/work/combo10/combo10_va.npy > box/logs/box4_pretest_${T}_combo10.log 2>&1 || true
echo "  vs combo10: $(grep -hE 'alone|PRETEST' box/logs/box4_pretest_${T}_combo10.log | tr '\n' ' ')"
for base in live8 live8_plus_j40dk24; do g=box/logs/box4_gate_${T}_$base.log
  [ -s $g ] || bash box/drivers/box4_gate.sh box4_kept/kept_$base.json gate --name ${T}_vs_$base --val $A/v_${T}_va.npy --val-rows $A/v_Rva.npy > $g 2>&1 || true
  echo "  vs $base: $(grep -h -E '^GATE|alone|house refit' $g | tr '\n' ' ')"; done
U=box/work/box4_upload
cp $A/v_${T}_va.npy $U/${T}_va.npy; cp $A/v_Rva.npy $U/${T}_Rva.npy; cp $A/${T}_ev.npy $U/${T}_ev.npy; cp $A/final_Rev.npy $U/${T}_Rev.npy
for f in va Rva ev Rev; do python box/ghrel.py upload box-results $U/${T}_$f.npy; done
say "J47d done"
