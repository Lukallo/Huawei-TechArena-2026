#!/usr/bin/env bash
# box6 J23: box3's MNL exposure net + G6 (box/box3_mnlx.py, as box/drivers/box3_mnlg6b.sh) on box6's K20 lineage, seeds 2,3.
#   nohup bash box/drivers/box6_j23.sh > box/logs/box6_j23.out 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."; . .venv/bin/activate
D=${D:-box/work/k20}; K=${K:-20}; S1=${S1:-2}; S2=${S2:-3}; TAG=box6_mnlx_g6k$K; W=box/work/box6_j23_k$K; L=box/logs; PK=box/drivers/box6_peak.py
mkdir -p $W; say() { echo "[$(date -u +%H:%M:%S)] $*"; }
g6() { m=$1; pre=$([ $m = val ] && echo v_ || echo final_)
  [ -f $W/g6x_$m.npz ] || python $PK env G6=1 MODE=$m CACHE=$D PRE=$pre OUT=$W/g6x_$m.npz DATA_DIR=data OMP_NUM_THREADS=24 \
      python -u box/box3_g5_extra.py > $L/${TAG}_g6_$m.log 2>&1; tail -n 1 $L/${TAG}_g6_$m.log; }
g6 val & g6 final & wait
[ -f $W/g6x_val.npz ] && [ -f $W/g6x_final.npz ] || { say "G6 FAILED"; exit 1; }
python - <<P || { say "stack FAILED"; exit 1; }
import numpy as np
D, W = "$D", "$W"
for m, pre, te, out in (("val", "v_", "v_Rva", "va"), ("final", "final_", "final_Rev", "ev")):
    x = np.load(f"{D}/expo_{m}.npz"); g = np.load(f"{W}/g6x_{m}.npz")
    rtr = np.load(f"{D}/{pre}Rtr.npy"); rte = np.load(f"{D}/{te}.npy")
    assert np.array_equal(g["Rtr"], rtr) and np.array_equal(g["Rte"], rte), f"{m}: g6x rows != cache rows"
    assert len(x["Ftr"]) == len(rtr) and len(x["Ate"]) == len(rte), f"{m}: expo rows != cache rows"
    tr = np.hstack([x["Ftr"], g["Ftr"]]).astype(np.float32); t2 = np.hstack([x["Ate"], g["Ate"]]).astype(np.float32)
    assert np.isfinite(tr).all() and np.isfinite(t2).all()
    np.save(f"{W}/mx_g6_{'tr' if m == 'val' else 'ftr'}.npy", tr); np.save(f"{W}/mx_g6_{out if m == 'val' else 'fev'}.npy", t2)
    print(m, "expo", x["Ftr"].shape[1], "+ g6", g["Ftr"].shape[1], "->", tr.shape, t2.shape)
P
say "inputs stacked"
val() { [ -f $D/v_${TAG}_va_seed$1.npy ] || EXPO_TR=$W/mx_g6_tr.npy EXPO_VA=$W/mx_g6_va.npy LOSS=mnl SEED=$1 TAG=$TAG DATA_DIR=$D CACHE_PRE=v_ \
  N_THREADS=24 OMP_NUM_THREADS=24 python $PK python box/box3_mnlx.py val > $L/${TAG}_s$1.log 2>&1; }
fin() { [ -f $D/${TAG}_ev_seed$1.npy ] || EXPO_TR=$W/mx_g6_ftr.npy EXPO_EV=$W/mx_g6_fev.npy LOSS=mnl SEED=$1 TAG=$TAG DATA_DIR=$D FINAL_K=$K \
  N_THREADS=24 OMP_NUM_THREADS=24 python $PK python box/box3_mnlx.py final > $L/${TAG}_final_s$1.log 2>&1; }
val $S1 & val $S2 & fin $S1 & fin $S2 & wait
for s in $S1 $S2; do grep -hE "SlateNet|peak RSS" $L/${TAG}_s$s.log | tail -2; grep -h "peak RSS" $L/${TAG}_final_s$s.log; done
for f in v_${TAG}_va_seed$S1 v_${TAG}_va_seed$S2 ${TAG}_ev_seed$S1 ${TAG}_ev_seed$S2; do [ -f $D/$f.npy ] || { say "missing $f"; exit 1; }; done
python - <<P
import numpy as np; from scipy.stats import rankdata
D, T = "$D/", "$TAG"
a, b = np.load(D + f"v_{T}_va_seed$S1.npy"), np.load(D + f"v_{T}_va_seed$S2.npy")
np.save(D + f"v_{T}s${S1}${S2}_va.npy", (rankdata(a) + rankdata(b)) / (2 * len(a)))
e0, e1 = np.load(D + f"{T}_ev_seed$S1.npy"), np.load(D + f"{T}_ev_seed$S2.npy")
np.save(D + f"{T}s${S1}${S2}_ev.npy", (rankdata(e0) + rankdata(e1)) / (2 * len(e0)))
print("seed corr val", np.corrcoef(rankdata(a), rankdata(b))[0, 1], "ev", np.corrcoef(rankdata(e0), rankdata(e1))[0, 1])
P
for s in $S1 $S2; do python box/gate.py gate --name ${TAG}_s$s --val $D/v_${TAG}_va_seed$s.npy --val-rows $D/v_Rva.npy > $L/${TAG}_gate_s$s.log 2>&1; grep -E "alone|^GATE" $L/${TAG}_gate_s$s.log; done
python box/gate.py gate --name ${TAG}s${S1}${S2} --val $D/v_${TAG}s${S1}${S2}_va.npy --val-rows $D/v_Rva.npy > $L/${TAG}_gate_s${S1}${S2}.log 2>&1; cat $L/${TAG}_gate_s${S1}${S2}.log
say "J23 $TAG done"; touch $W/J23_DONE
