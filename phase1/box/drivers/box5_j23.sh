#!/usr/bin/env bash
# J23 (box5): G6 MNL exposure nets (box/box3_mnlx.py = r5b_slatenet_expo.py unchanged, exposure branch = expo + G6 columns)
# on box5's own fam2.sh lineages, seeds 0,1: val + final per seed, 2-seed rank average, gate vs pool + kept, upload.
#   nohup bash box/drivers/box5_j23.sh "k16 k20" > box/logs/box5_j23.log 2>&1 &
# Outputs per lineage L (K = 16/20): box/work/L/v_box5_mnlx_g6_L_va_seed{0,1}.npy, box/work/L/box5_mnlx_g6_L_ev_seed{0,1}.npy,
#   2-seed averages box/work/L/v_box5_mnlx_g6s01_L_va.npy + box5_mnlx_g6s01_L_ev.npy; gate box/logs/box5_gate_mnlx_g6s01_L.log;
#   box-results box5_mnlx_g6s01_L_{va,Rva,ev,Rev}.npy. Done marker box/work/L/BOX5_J23_DONE.
set -e; cd "$(dirname "$0")/../.."; . .venv/bin/activate
LS=${1:-"k16 k20"}; NT=${NT:-12}
stack() {  # L: expo_{val,final}.npz (+) box5_g6x_{val,final}.npz -> box/work/L/box5_mx_g6_{tr,va,ftr,fev}.npy, rows asserted
  python - "$1" <<'PY'
import sys, numpy as np
L = sys.argv[1]; D = f"box/work/{L}"
for m, pre, a, b in (("val", "v_", "tr", "va"), ("final", "final_", "ftr", "fev")):
    e = np.load(f"{D}/expo_{m}.npz"); g = np.load(f"{D}/box5_g6x_{m}.npz")
    Rtr = np.load(f"{D}/{pre}Rtr.npy"); Rte = np.load(f"{D}/{pre}Rva.npy" if m == "val" else f"{D}/final_Rev.npy")
    assert str(g["mode"]) == m and np.array_equal(g["Rtr"], Rtr) and np.array_equal(g["Rte"], Rte), f"{L} {m}: g6x rows != cache rows"
    assert len(e["Ftr"]) == len(Rtr) and len(e["Ate"]) == len(Rte), f"{L} {m}: expo rows != cache rows"
    np.save(f"{D}/box5_mx_g6_{a}.npy", np.hstack([e["Ftr"], g["Ftr"]]).astype(np.float32))
    np.save(f"{D}/box5_mx_g6_{b}.npy", np.hstack([e["Ate"], g["Ate"]]).astype(np.float32))
    print(f"{L} {m}: expo {e['Ftr'].shape[1]} + G6 {g['Ftr'].shape[1]} cols, train {len(Rtr):,}, test {len(Rte):,}", flush=True)
PY
}
val() { L=$1; s=$2; [ -f box/work/$L/v_box5_mnlx_g6_${L}_va_seed$s.npy ] && return
  EXPO_TR=box/work/$L/box5_mx_g6_tr.npy EXPO_VA=box/work/$L/box5_mx_g6_va.npy LOSS=mnl SEED=$s TAG=box5_mnlx_g6_$L \
    DATA_DIR=box/work/$L CACHE_PRE=v_ N_THREADS=$NT python box/drivers/box5_rss.py python box/box3_mnlx.py val \
    > box/logs/box5_mnlx_g6_${L}_s$s.log 2>&1; }
fin() { L=$1; s=$2; [ -f box/work/$L/box5_mnlx_g6_${L}_ev_seed$s.npy ] && return
  EXPO_TR=box/work/$L/box5_mx_g6_ftr.npy EXPO_EV=box/work/$L/box5_mx_g6_fev.npy LOSS=mnl SEED=$s TAG=box5_mnlx_g6_$L \
    DATA_DIR=box/work/$L FINAL_K=${L#k} N_THREADS=$NT python box/drivers/box5_rss.py python box/box3_mnlx.py final \
    > box/logs/box5_mnlx_g6_final_${L}_s$s.log 2>&1; }
finish() {  # L: 2-seed average, gate, upload
  L=$1; D=box/work/$L; N=box5_mnlx_g6s01_$L
  python - "$L" <<'PY'
import sys, numpy as np; from scipy.stats import rankdata
L = sys.argv[1]; D = f"box/work/{L}/"; T = f"box5_mnlx_g6_{L}"
a, b = np.load(D + f"v_{T}_va_seed0.npy"), np.load(D + f"v_{T}_va_seed1.npy")
e0, e1 = np.load(D + f"{T}_ev_seed0.npy"), np.load(D + f"{T}_ev_seed1.npy")
np.save(D + f"v_box5_mnlx_g6s01_{L}_va.npy", (rankdata(a) + rankdata(b)) / (2 * len(a)))
np.save(D + f"box5_mnlx_g6s01_{L}_ev.npy", (rankdata(e0) + rankdata(e1)) / (2 * len(e0)))
print(L, "seed corr val", round(np.corrcoef(rankdata(a), rankdata(b))[0, 1], 4), "ev", round(np.corrcoef(rankdata(e0), rankdata(e1))[0, 1], 4))
PY
  for s in 0 1; do python box/gate.py gate --name box5_mnlx_g6_${L}_s$s --val $D/v_box5_mnlx_g6_${L}_va_seed$s.npy --val-rows $D/v_Rva.npy \
      > box/logs/box5_gate_mnlx_g6_${L}_s$s.log 2>&1 || true; done
  python box/gate.py gate --name $N --val $D/v_${N}_va.npy --val-rows $D/v_Rva.npy > box/logs/box5_gate_$N.log 2>&1 || true
  grep -h "alone\|house\|GATE" box/logs/box5_gate_mnlx_g6_${L}_s*.log box/logs/box5_gate_$N.log
  U=box/work/box5_upload; mkdir -p $U
  cp $D/v_${N}_va.npy $U/${N}_va.npy; cp $D/v_Rva.npy $U/${N}_Rva.npy; cp $D/${N}_ev.npy $U/${N}_ev.npy; cp $D/final_Rev.npy $U/${N}_Rev.npy
  for f in va Rva ev Rev; do python box/ghrel.py upload box-results $U/${N}_$f.npy; done
  touch $D/BOX5_J23_DONE; echo "=== $N done $(date '+%F %T')"
}
echo "=== J23 box5 [$LS] start $(date '+%F %T')"
for L in $LS; do stack $L; done
pids=""; for L in $LS; do for s in 0 1; do val $L $s & pids="$pids $!"; fin $L $s & pids="$pids $!"; done; done
for p in $pids; do wait $p; done
grep -h "box5_rss\|AUC" box/logs/box5_mnlx_g6_*k1[60]*.log box/logs/box5_mnlx_g6_*k20*.log 2>/dev/null | sort -u | head -40
for L in $LS; do finish $L; done
echo "=== J23 box5 done $(date '+%F %T')"
