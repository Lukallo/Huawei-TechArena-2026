#!/usr/bin/env bash
# F2 NO-LAG rebuild of P5's largest member box5_r18j40dk16s4 (26.2 % of P5 Caruana weight): the R60 recipe exactly (same expo inputs
# box/work/box5_j40d/mx_d_*, cache box/work/i2c_r18_k16, mnl, seeds 0-3, FINAL_K 16) with the Zed 19:14 full lag set (6 cols) dropped
# from the base X (box/box5_mnlx_nolag.py). Outputs TAG box5_r18j40dk16nl: v_*_va_seed{s} (C4 val) and *_ev_seed{s} (final), 4-seed rank avg.
set -uo pipefail; B=$(cd "$(dirname "$0")/../.." && pwd -P); cd $B; . .venv/bin/activate
C=$B/box/work/i2c_r18_k16; J=$B/box/work/box5_j40d; T=box5_r18j40dk16nl; L=box/logs/f2; mkdir -p $L; PK="python $B/box/drivers/box4_peak.py"
net() { [ -f $5 ] || env $1 LOSS=mnl SEED=$2 TAG=$T DATA_DIR=$C $3 N_THREADS=12 $PK python -u box/box5_mnlx_nolag.py $4 > $L/${T}_${4}_s$2.log 2>&1; }
for s in 0 1 2 3; do
  net "EXPO_TR=$J/mx_d_tr.npy EXPO_VA=$J/mx_d_va.npy" $s CACHE_PRE=v_ val $C/v_${T}_va_seed$s.npy &
  net "EXPO_TR=$J/mx_d_ftr.npy EXPO_EV=$J/mx_d_fev.npy" $s FINAL_K=16 final $C/${T}_ev_seed$s.npy &
done; wait
python - <<'PY'
import numpy as np; from scipy.stats import rankdata
C = "box/work/i2c_r18_k16/"; T = "box5_r18j40dk16nl"
for kind, pat in (("va", "v_{T}_va_seed{s}.npy"), ("ev", "{T}_ev_seed{s}.npy")):
    xs = [rankdata(np.load(C + pat.format(T=T, s=s))) for s in range(4)]
    out = C + (f"v_{T}_4s_va.npy" if kind == "va" else f"{T}_4s_ev.npy"); np.save(out, sum(xs) / (4 * len(xs[0])))
    print(f"  {kind}: 4-seed avg -> {out}", flush=True)
PY
echo "F2 J40d NOLAG done $(date -u +%T)"
