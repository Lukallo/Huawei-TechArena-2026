#!/usr/bin/env bash
# box6 J26 (K20; from box/drivers/box4_j26.sh): all-blocks MNL net = G6 MNL exposure net + L14 b0 per-day cols (arm a) [+ L28 expoB (arm b)].
# Reuses box6's existing K20 inputs (same configs as box4/box5 build them):
#   L14 b0 cols  ../box6_jobs/j18k20/data_l15/l14 (mg_l15_driver.sh default L14CFG = b0, loop-magpie@d874297, J22a)
#   expoB        ../box6_jobs/j18k20/box/work/l15/expoB_{val,final}.npz (mg_l28_expoB.py, J22a)
#   G6 extras    box/work/box6_j23_k20/g6x_{val,final}.npz (box3_g5_extra.py G6=1, J23)
# Inputs box/box4_j26_inputs.py; nets box/box3_mnlx.py LOSS=mnl seeds 0,1 per arm, rank average; gates (box/drivers/box6_gate.sh):
#   add = vs pool + live kept (box/kept.json, 8 fam);  over = + box6_mnlx_g6k20s23 (w 8), the same-K G6 MNL net it would replace.
set -euo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); cd $B; . .venv/bin/activate
PK="python $B/box/drivers/box6_peak.py"; C=$B/box/work/k20; W=$B/box/work/box6_j26k20; mkdir -p $W box/logs box6_kept
JK=$B/../box6_jobs/j18k20; L14D=$JK/data_l15/l14; G6=$B/box/work/box6_j23_k20
say() { echo "$(date -u '+%F %T') UTC $*"; }
say "J26 box6 K20 start"
for d in 1 2 3 4; do [ -f $L14D/mg_head_l14_val_c$d.npz ] || { say "missing val L14 d$d"; exit 1; }; done
for d in 1 2 3 4 5 6 7; do [ -f $L14D/mg_head_l14_final_c$d.npz ] || { say "missing final L14 d$d"; exit 1; }; done
for m in val final; do [ -f $JK/box/work/l15/expoB_$m.npz ] && [ -f $G6/g6x_$m.npz ] || { say "missing expoB/g6x $m"; exit 1; }; done
for arm in a b; do for m in val final; do
  o=$W/mx_$arm; f=$([ $m = val ] && echo ${o}_va.npy || echo ${o}_fev.npy); [ -f $f ] && continue
  env MODE=$m DIR=$C G6X=$G6/g6x_$m.npz L14=$L14D OUT=$o $([ $arm = b ] && echo EXPOB=$JK/box/work/l15/expoB_$m.npz) \
    python -u box/box4_j26_inputs.py | tee -a box/logs/box6_j26k20_inputs.log
done; done
net() { arm=$1; s=$2; m=$3; T=box6_j26k20$arm
  if [ $m = val ]; then [ -f $C/v_${T}_va_seed$s.npy ] || EXPO_TR=$W/mx_${arm}_tr.npy EXPO_VA=$W/mx_${arm}_va.npy LOSS=mnl SEED=$s TAG=$T \
      DATA_DIR=$C CACHE_PRE=v_ N_THREADS=22 $PK python box/box3_mnlx.py val > box/logs/${T}_s$s.log 2>&1
  else [ -f $C/${T}_ev_seed$s.npy ] || EXPO_TR=$W/mx_${arm}_ftr.npy EXPO_EV=$W/mx_${arm}_fev.npy LOSS=mnl SEED=$s TAG=$T \
      DATA_DIR=$C FINAL_K=20 N_THREADS=22 $PK python box/box3_mnlx.py final > box/logs/${T}_final_s$s.log 2>&1; fi; }
say "nets val"; net a 0 val & net a 1 val & net b 0 val & net b 1 val & wait
for arm in a b; do for s in 0 1; do echo "  $arm s$s: $(grep -h -E 'SlateNet|peak RSS' box/logs/box6_j26k20${arm}_s$s.log | tr '\n' ' ')"; done; done
say "nets final"; net a 0 final & net a 1 final & net b 0 final & net b 1 final & wait
python - <<'PY'
import numpy as np; from scipy.stats import rankdata
C = "box/work/k20/"
for arm in "ab":
    T = f"box6_j26k20{arm}"; a, b = (np.load(C + f"v_{T}_va_seed{s}.npy") for s in (0, 1)); e0, e1 = (np.load(C + f"{T}_ev_seed{s}.npy") for s in (0, 1))
    np.save(C + f"v_{T}_va.npy", (rankdata(a) + rankdata(b)) / (2 * len(a))); np.save(C + f"{T}_ev.npy", (rankdata(e0) + rankdata(e1)) / (2 * len(e0)))
    print(arm, "seed corr val", round(np.corrcoef(rankdata(a), rankdata(b))[0, 1], 4), "ev", round(np.corrcoef(rankdata(e0), rankdata(e1))[0, 1], 4))
PY
python - <<PY
import json, os
B = "$B"; K = json.load(open(f"{B}/box/kept.json"))
for f in K:
    for k in ("val", "val_rows", "ev", "ev_rows"):
        f[k] = os.path.normpath(os.path.join(B, f[k])) if not os.path.isabs(f[k]) else f[k]
json.dump(K, open(f"{B}/box6_kept/kept_live8.json", "w"), indent=1)
C = f"{B}/box/work/k20/"
K.append(dict(name="box6_mnlx_g6k20s23", w=8.0, val=C + "v_box6_mnlx_g6k20s23_va.npy", val_rows=C + "v_Rva.npy", ev=C + "box6_mnlx_g6k20s23_ev.npy", ev_rows=C + "final_Rev.npy"))
json.dump(K, open(f"{B}/box6_kept/kept_live8_plus_mnlg6.json", "w"), indent=1); print("kept files:", len(K) - 1, "+ 1")
PY
for arm in a b; do for base in live8 live8_plus_mnlg6; do
  g=box/logs/box6_gate_j26k20${arm}_$base.log
  [ -s $g ] || bash box/drivers/box6_gate.sh box6_kept/kept_$base.json gate --name box6_j26k20${arm}_vs_$base \
      --val $C/v_box6_j26k20${arm}_va.npy --val-rows $C/v_Rva.npy > $g 2>&1 || true
  echo "  j26$arm vs $base: $(grep -h -E '^GATE|alone|house' $g | tr '\n' ' ')"
done; done
U=box/work/box6_upload; mkdir -p $U
for arm in a b; do N=box6_j26k20$arm
  cp $C/v_${N}_va.npy $U/${N}_va.npy; cp $C/v_Rva.npy $U/${N}_Rva.npy; cp $C/${N}_ev.npy $U/${N}_ev.npy; cp $C/final_Rev.npy $U/${N}_Rev.npy
  for f in va Rva ev Rev; do python box/ghrel.py upload box-results $U/${N}_$f.npy; done
done
touch $W/J26_DONE; say "J26 box6 K20 done"
