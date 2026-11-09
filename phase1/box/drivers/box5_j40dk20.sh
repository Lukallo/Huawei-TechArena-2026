#!/usr/bin/env bash
# J40d (box5): rare-item columns (J29 clicker centroids + full 50k EASE, box/box5_j40d_cols.py, cutoffs d1-7 already built as
# box/work/box5_j40dk20/part_c<d>.npz) appended to J26 arm a's MNL inputs on box5's K20 (box/work/box5_j26k20/mx_a_*), nets seeds 0,1,
# 2-seed rank avg box5_j40dk20, gates: (1) box/pretest.py vs combo9 val (addition over combo9); (2) vs pool + live kept;
# (3) over pool + live kept + 2-seed box5_j26k20a (= does J40d add beyond the J26a it would replace). Upload box5_j40dk20_*.
#   nohup bash box/drivers/box5_j40d.sh > box/logs/box5_j40d.log 2>&1 &
set -euo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); cd $B; . .venv/bin/activate
PK="python $B/box/drivers/box4_peak.py"; C=$B/box/work/k20; W=$B/box/work/box5_j40dk20; J=$B/box/work/box5_j26k20; T=box5_j40dk20
say() { echo "$(date -u '+%F %T') UTC $*"; }
for d in 1 2 3 4 5 6 7; do until [ -f $W/part_c$d.npz ]; do grep -q Traceback box/logs/box5_j40dk20_c$d.log 2>/dev/null && { say "day $d FAILED"; exit 1; }; sleep 20; done; done
until [ -f $J/mx_a_fev.npy ] && [ -f $J/mx_b_va.npy ]; do sleep 30; done; sleep 20; say "all cutoffs built, J26 K20 inputs present"; grep -h "box5_rss" box/logs/box5_j40dk20_c*.log | sed 's/cmd=.*//'
for m in val final; do [ -f $W/j40d_$m.npz ] || STEP=assemble MODE=$m CACHE=$C K=20 W=$W OUT=$W/j40d_$m.npz python box/box5_j40d_cols.py; done
python - <<'PY'
import numpy as np
J = "box/work/box5_j26k20/"; W = "box/work/box5_j40dk20/"; C = "box/work/k20/"
for m, pre, a, b in (("val", "v_", "tr", "va"), ("final", "final_", "ftr", "fev")):
    z = np.load(W + f"j40d_{m}.npz")
    assert np.array_equal(z["Rtr"], np.load(C + f"{pre}Rtr.npy")) and np.array_equal(z["Rte"], np.load(C + ("v_Rva.npy" if m == "val" else "final_Rev.npy")))
    for part, F in ((a, z["Ftr"]), (b, z["Ate"])):
        X = np.load(J + f"mx_a_{part}.npy", mmap_mode="r"); assert len(X) == len(F), (m, part)
        np.save(W + f"mx_d_{part}.npy", np.hstack([np.asarray(X), F]).astype(np.float32))
    print(f"J40D_INPUTS_OK {m}: J26a {X.shape[1]} + J40d {F.shape[1]} cols ({', '.join(map(str, z['names']))})", flush=True)
PY
net() { s=$1; m=$2
  if [ $m = val ]; then [ -f $C/v_${T}_va_seed$s.npy ] || EXPO_TR=$W/mx_d_tr.npy EXPO_VA=$W/mx_d_va.npy LOSS=mnl SEED=$s TAG=$T \
      DATA_DIR=$C CACHE_PRE=v_ N_THREADS=22 $PK python box/box3_mnlx.py val > box/logs/${T}_s$s.log 2>&1
  else [ -f $C/${T}_ev_seed$s.npy ] || EXPO_TR=$W/mx_d_ftr.npy EXPO_EV=$W/mx_d_fev.npy LOSS=mnl SEED=$s TAG=$T \
      DATA_DIR=$C FINAL_K=20 N_THREADS=22 $PK python box/box3_mnlx.py final > box/logs/${T}_final_s$s.log 2>&1; fi; }
say "nets"; net 0 val & net 1 val & net 0 final & net 1 final & wait
for s in 0 1; do echo "  s$s: $(grep -h 'val AUC' box/logs/${T}_s$s.log | tail -1)"; done
python - <<'PY'
import numpy as np; from scipy.stats import rankdata
C = "box/work/k20/"; T = "box5_j40dk20"
a, b = (np.load(C + f"v_{T}_va_seed{s}.npy") for s in (0, 1)); e0, e1 = (np.load(C + f"{T}_ev_seed{s}.npy") for s in (0, 1))
np.save(C + f"v_{T}_va.npy", (rankdata(a) + rankdata(b)) / (2 * len(a))); np.save(C + f"{T}_ev.npy", (rankdata(e0) + rankdata(e1)) / (2 * len(e0)))
print("seed corr val", round(np.corrcoef(rankdata(a), rankdata(b))[0, 1], 4), "ev", round(np.corrcoef(rankdata(e0), rankdata(e1))[0, 1], 4))
PY
until [ -f $C/v_box5_j26k20a_va.npy ] && [ -f $C/box5_j26k20a_ev.npy ]; do sleep 30; done   # replacement base needs the 2-seed J26a K20
python box/pretest.py --name ${T}_vs_combo9 --val $C/v_${T}_va.npy --val-rows $C/v_Rva.npy > box/logs/box5_pretest_${T}_combo9.log 2>&1 || true
echo "  vs combo9: $(grep -h -E 'alone|PRETEST' box/logs/box5_pretest_${T}_combo9.log | tr '\n' ' ')"
for base in live8 live8_plus_j26k20a2; do g=box/logs/box5_gate_${T}_$base.log
  [ -s $g ] || bash box/drivers/box5_gate.sh box5_kept/kept_$base.json gate --name ${T}_vs_$base --val $C/v_${T}_va.npy --val-rows $C/v_Rva.npy > $g 2>&1 || true
  echo "  vs $base: $(grep -h -E '^GATE|alone|house refit' $g | tr '\n' ' ')"
done
U=box/work/box5_upload; mkdir -p $U
cp $C/v_${T}_va.npy $U/${T}_va.npy; cp $C/v_Rva.npy $U/${T}_Rva.npy; cp $C/${T}_ev.npy $U/${T}_ev.npy; cp $C/final_Rev.npy $U/${T}_Rev.npy
for f in va Rva ev Rev; do python box/ghrel.py upload box-results $U/${T}_$f.npy; done
say "J40d box5 K20 done"
