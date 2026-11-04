#!/usr/bin/env bash
# R157 d6 CONTROL (pre-declared box5 05:20, before it runs): the OLD member arm (J40d-K16 net, mx_d inputs WITHOUT the 2 new cols), trained
# exactly like the R157 d6 forward read (same filtered frames < C6, same val-shaped cache, same 4 seeds), so new - old on day 6 is the
# day-6 analogue of the val swap. Then box/box5_r157_d6swap.py: d6-P7 base (5-family + P7 components refit per half) + g·z(pr(new) - pr(old)),
# g on [0, 0.3] step 0.01 per train half (vincent's swap-proxy form), select {0,1} / confirm {2,3}, confirm-stitched bootstrap.
set -uo pipefail; B=$(cd "$(dirname "$0")/../.." && pwd -P); cd $B; . .venv/bin/activate; O=$B/box/work/box5_r157_d6
python - <<'PY'
import numpy as np
O = "box/work/box5_r157_d6/"; a = np.load(O + "mx_e_tr.npy", mmap_mode="r"); b = np.load(O + "mx_e_va.npy")
np.save(O + "mx_d6old_tr.npy", np.asarray(a[:, :-2])); np.save(O + "mx_d6old_va.npy", b[:, :-2]); print("old-arm inputs", a.shape[1] - 2, "cols")
PY
T=box5_r157d6old
for s in 0 1 2 3; do EXPO_TR=$O/mx_d6old_tr.npy EXPO_VA=$O/mx_d6old_va.npy LOSS=mnl SEED=$s TAG=$T DATA_DIR=$O/c CACHE_PRE=v_ N_THREADS=20 \
  python box/box3_mnlx.py val > box/logs/${T}_s$s.log 2>&1 & done; wait
for s in 0 1 2 3; do echo "  s$s: $(grep -h 'SlateNet' box/logs/${T}_s$s.log | tail -1)"; done
python -c "
import numpy as np; from scipy.stats import rankdata
c='$O/c/'; xs=[rankdata(np.load(c+f'v_${T}_va_seed{s}.npy')) for s in range(4)]; v=sum(xs)/(4*len(xs[0])); np.save('$O/box5_r157_d6old_pred.npy', v)
from sklearn.metrics import roc_auc_score as A; y=np.load(c+'v_yva.npy'); print('  OLD arm d6 4-seed AUC', round(A(y,v),5))"
python -u box/box5_r157_d6swap.py $O/box5_r157_d6_pred.npy $O/box5_r157_d6old_pred.npy
echo "R157 d6 control done $(date -u +%T)"
