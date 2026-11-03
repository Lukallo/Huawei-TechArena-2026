#!/usr/bin/env bash
# box5: R10 vectors INSIDE the J40d K16 MNL net (the J47 route, on combo10bag4's largest member): same exposure-branch inputs
# (box/work/box5_j40d/mx_d_*, 163 cols, rows = k16's) but the cache = the R10 w1.5 K16 lineage (box/work/i2c_r10w1.5_k16, rows
# asserted identical), seeds 0,1, val only. 2-seed rank avg box5_r10j40dk16 vs the production box5_j40dk16 (same seeds 0,1):
# standalone, pretest over combo10bag4 (addition), gate over pool + kept + box5_j40dk16 (replacement).
#   nohup bash box/drivers/box5_r10j40d.sh > box/logs/box5_r10j40d.log 2>&1 &
set -uo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); cd $B; . .venv/bin/activate
C=$B/box/work/i2c_r10w1.5_k16; W=$B/box/work/box5_j40d; T=box5_r10j40dk16; PK="python $B/box/drivers/box4_peak.py"
say() { echo "$(date -u '+%F %T') UTC $*"; }
cmp -s $B/box/work/k16/v_Rtr.npy $C/v_Rtr.npy && cmp -s $B/box/work/k16/v_Rva.npy $C/v_Rva.npy || { say "rows differ"; exit 1; }
net() { [ -f $C/v_${T}_va_seed$1.npy ] || EXPO_TR=$W/mx_d_tr.npy EXPO_VA=$W/mx_d_va.npy LOSS=mnl SEED=$1 TAG=$T DATA_DIR=$C CACHE_PRE=v_ \
    N_THREADS=22 $PK python box/box3_mnlx.py val > box/logs/${T}_s$1.log 2>&1; }
say "start"; net 0 & net 1 & wait
for s in 0 1; do echo "  s$s: $(grep -h 'val AUC' box/logs/${T}_s$s.log | tail -1)   (prod j40dk16 s$s: $(grep -h 'val AUC' box/logs/box5_j40dk16_s$s.log | tail -1 | grep -oE 'val AUC [0-9.]+'))"; done
python - <<'PY'
import numpy as np; from scipy.stats import rankdata
C = "box/work/i2c_r10w1.5_k16/"; T = "box5_r10j40dk16"
a, b = (np.load(C + f"v_{T}_va_seed{s}.npy") for s in (0, 1)); np.save(C + f"v_{T}_va.npy", (rankdata(a) + rankdata(b)) / (2 * len(a)))
p = np.load("box/work/k16/v_box5_j40dk16_va.npy"); q = np.load(C + f"v_{T}_va.npy")
print("seed corr", round(np.corrcoef(rankdata(a), rankdata(b))[0, 1], 4), "| rank corr vs prod j40dk16", round(np.corrcoef(rankdata(p), rankdata(q))[0, 1], 4))
PY
python box/pretest.py --name ${T}_c10b4 --val $C/v_${T}_va.npy --val-rows $C/v_Rva.npy --base box/work/combo10/combo10bag4_va.npy > box/logs/box5_pretest_$T.log 2>&1 || true
echo "  over combo10bag4: $(grep -h -E 'alone|^PRETEST' box/logs/box5_pretest_$T.log | tr '\n' ' ')"
g=box/logs/box5_gate_${T}_live8_plus_j40dk16.log
bash box/drivers/box5_gate.sh box5_kept/kept_live8_plus_j40dk16.json gate --name ${T}_vs_live8_plus_j40dk16 --val $C/v_${T}_va.npy --val-rows $C/v_Rva.npy > $g 2>&1 || true
echo "  replacement over kept + box5_j40dk16: $(grep -h -E 'alone|^GATE|house refit' $g | tr '\n' ' ')"
say "done"
