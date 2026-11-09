#!/usr/bin/env bash
# R60 (robustness, coordinator 3 Nov 13:43): add seeds to box5's combo13 members, same recipe + same cache, then 4-seed rank averages.
#   box5_r18j40dk16 (J40d-K16 net on the R18 K16 cache, 2 seeds, combo13 weight 13/48): seeds 2,3 val + final on the SAME inputs
#   (box/work/box5_j40d/mx_d_*) and cache (box/work/i2c_r18_k16) -> box5_r18j40dk16_4s_{va,Rva,ev,Rev}.
#   nohup bash box/drivers/box5_r60.sh > box/logs/box5_r60.log 2>&1 &
set -uo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); cd $B; . .venv/bin/activate
C=$B/box/work/i2c_r18_k16; J=$B/box/work/box5_j40d; T=box5_r18j40dk16; PK="python $B/box/drivers/box4_peak.py"
say() { echo "$(date -u '+%F %T') UTC $*"; }
for f in $C/v_${T}_va_seed0.npy $C/v_${T}_va_seed1.npy $C/${T}_ev_seed0.npy $C/${T}_ev_seed1.npy $C/final_Rev.npy $C/final_meta.txt; do [ -f $f ] || { say "missing $f"; exit 1; }; done
net() { [ -f $5 ] || env $1 LOSS=mnl SEED=$2 TAG=$T DATA_DIR=$C $3 N_THREADS=20 $PK python box/box3_mnlx.py $4 > box/logs/${T}_${4}_s$2.log 2>&1; }
say "R60 $T seeds 2,3 start"
for s in 2 3; do
  net "EXPO_TR=$J/mx_d_tr.npy EXPO_VA=$J/mx_d_va.npy" $s CACHE_PRE=v_ val $C/v_${T}_va_seed$s.npy &
  net "EXPO_TR=$J/mx_d_ftr.npy EXPO_EV=$J/mx_d_fev.npy" $s FINAL_K=16 final $C/${T}_ev_seed$s.npy &
done; wait
for s in 2 3; do echo "  s$s: $(grep -h 'val AUC' box/logs/${T}_val_s$s.log | tail -1 | grep -oE 'val AUC [0-9.]+')"; done
python - <<'PY'
import numpy as np; from scipy.stats import rankdata
C = "box/work/i2c_r18_k16/"; T = "box5_r18j40dk16"
for kind, pat in (("va", "v_{T}_va_seed{s}.npy"), ("ev", "{T}_ev_seed{s}.npy")):
    xs = [rankdata(np.load(C + pat.format(T=T, s=s))) for s in range(4)]
    out = C + (f"v_{T}_4s_va.npy" if kind == "va" else f"{T}_4s_ev.npy"); np.save(out, sum(xs) / (4 * len(xs[0])))
    c = np.corrcoef(xs); print(f"  {kind}: 4-seed avg -> {out}; seed corr min {min(c[i, j] for i in range(4) for j in range(i)):.4f}", flush=True)
PY
python box/pretest.py --name ${T}_4s_c13 --val $C/v_${T}_4s_va.npy --val-rows $C/v_Rva.npy --base box/work/combo13/combo13_va.npy 2>&1 | grep -E 'alone|PRETEST'
python -c "
import numpy as np; v=np.load('$C/${T}_4s_ev.npy'); R=np.load('$C/final_Rev.npy'); n=len(np.load('data/eval.npz')['r_rowid'])
assert len(v)==len(R)==n and len(np.unique(R))==n and np.isfinite(v).all(); print('  ev check OK')" || exit 1
U=box/work/box5_upload; N=${T}_4s
cp $C/v_${N}_va.npy $U/${N}_va.npy; cp $C/v_Rva.npy $U/${N}_Rva.npy; cp $C/${N}_ev.npy $U/${N}_ev.npy; cp $C/final_Rev.npy $U/${N}_Rev.npy
for f in va Rva ev Rev; do python box/ghrel.py upload box-results $U/${N}_$f.npy >/dev/null; done
say "R60 uploaded ${N}_{va,Rva,ev,Rev}"
