#!/usr/bin/env bash
# box4 J26c (K24): J26 arm a (expo + G6 + L14 b0) + box1's 16 Russ-YANG rg columns (box1_rgcols_{val,final}_c<d>.npz, rowid-keyed,
# read without pickle), MNL net seeds 0,1 val + final, rank avg; gates vs pool + live kept and on top of kept + box4_j26a (w8).
#   nohup bash box/drivers/box4_j26c.sh > box/logs/box4_j26c.log 2>&1 &
set -euo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); cd $B; . .venv/bin/activate
PK="python $B/box/drivers/box4_peak.py"; C=$B/box/work/k24; W=$B/box/work/box4_j26; T=box4_j26c
say() { echo "$(date -u '+%F %T') UTC $*"; }
say "J26c box4 K24 start"
for m in val final; do f=$([ $m = val ] && echo $W/mx_c_va.npy || echo $W/mx_c_fev.npy); [ -f $f ] && continue
  env MODE=$m DIR=$C G6X=$B/box/work/box4_g6x_$m.npz L14=$W/l14 RG=$B/box/work/box4_rg OUT=$W/mx_c python -u box/box4_j26_inputs.py | tee -a box/logs/box4_j26c_inputs.log; done
net() { s=$1; m=$2
  if [ $m = val ]; then [ -f $C/v_${T}_va_seed$s.npy ] || EXPO_TR=$W/mx_c_tr.npy EXPO_VA=$W/mx_c_va.npy LOSS=mnl SEED=$s TAG=$T \
      DATA_DIR=$C CACHE_PRE=v_ N_THREADS=22 $PK python box/box3_mnlx.py val > box/logs/${T}_s$s.log 2>&1
  else [ -f $C/${T}_ev_seed$s.npy ] || EXPO_TR=$W/mx_c_ftr.npy EXPO_EV=$W/mx_c_fev.npy LOSS=mnl SEED=$s TAG=$T \
      DATA_DIR=$C FINAL_K=24 N_THREADS=22 $PK python box/box3_mnlx.py final > box/logs/${T}_final_s$s.log 2>&1; fi; }
say "nets"; net 0 val & net 1 val & net 0 final & net 1 final & wait
for s in 0 1; do echo "  c s$s: $(grep -h 'val AUC' box/logs/${T}_s$s.log | tail -1)"; done
python - <<'PY'
import numpy as np, json; from scipy.stats import rankdata
C = "box/work/k24/"; T = "box4_j26c"
a, b = (np.load(C + f"v_{T}_va_seed{s}.npy") for s in (0, 1)); e0, e1 = (np.load(C + f"{T}_ev_seed{s}.npy") for s in (0, 1))
np.save(C + f"v_{T}_va.npy", (rankdata(a) + rankdata(b)) / (2 * len(a))); np.save(C + f"{T}_ev.npy", (rankdata(e0) + rankdata(e1)) / (2 * len(e0)))
print("c seed corr val", round(np.corrcoef(rankdata(a), rankdata(b))[0, 1], 4), "ev", round(np.corrcoef(rankdata(e0), rankdata(e1))[0, 1], 4))
K = json.load(open("box4_kept/kept_live8.json")); P = "/home/dcvetkovic/work/perftest/Huawei-TechArena-2026/box/work/k24/"
K.append(dict(name="box4_j26a", w=8.0, val=P + "v_box4_j26a_va.npy", val_rows=P + "v_Rva.npy", ev=P + "box4_j26a_ev.npy", ev_rows=P + "final_Rev.npy"))
json.dump(K, open("box4_kept/kept_live8_plus_j26a.json", "w"), indent=1)
PY
for base in live8 live8_plus_j26a; do g=box/logs/box4_gate_j26c_$base.log
  [ -s $g ] || bash box/drivers/box4_gate.sh box4_kept/kept_$base.json gate --name box4_j26c_vs_$base \
      --val $C/v_${T}_va.npy --val-rows $C/v_Rva.npy > $g 2>&1 || true
  echo "  j26c vs $base: $(grep -h -E '^GATE|alone|house refit' $g | tr '\n' ' ')"; done
U=box/work/box4_upload; mkdir -p $U
cp $C/v_${T}_va.npy $U/${T}_va.npy; cp $C/v_Rva.npy $U/${T}_Rva.npy; cp $C/${T}_ev.npy $U/${T}_ev.npy; cp $C/final_Rev.npy $U/${T}_Rev.npy
for f in va Rva ev Rev; do python box/ghrel.py upload box-results $U/${T}_$f.npy; done
touch $W/J26C_DONE; say "J26c box4 done"
