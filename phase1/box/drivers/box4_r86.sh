#!/usr/bin/env bash
# box4 R86 val: wait for the r84v_ frames download, fetch combo13s's val side, 2 seeds in parallel, 2-seed rank average,
# Spearman vs combo13s, pretest over combo13s.   nohup bash box/drivers/box4_r86.sh > box/logs/box4_r86.log 2>&1 &
set -e; cd "$(dirname "$0")/../.."; . .venv/bin/activate
F=box/work/r84v; O=box/work/box4_r86; mkdir -p $O
until grep -q "r84v_score_1737676800_val_0.parquet" box/logs/box4_r86_dl.log 2>/dev/null; do sleep 15; done
ls $F | wc -l
[ -f box/work/combo13s/combo13s_va.npy ] || { mkdir -p box/work/combo13s; (cd box/work/combo13s && python ../../ghrel.py download box-results box2_combo13s_va.npy >/dev/null && mv box2_combo13s_va.npy combo13s_va.npy); }
md5sum box/work/combo13s/combo13s_va.npy | cut -c1-8
echo "=== R86 start $(date -u '+%F %T') UTC"
for s in 1 2; do MODE=val FRAMES=$F PFX=r84v_ SEED=$s NT=44 OUT=$O python box/drivers/box4_peak.py python -u box/box4_r86_dcn.py > box/logs/box4_r86_s$s.log 2>&1 & done; wait
for s in 1 2; do grep -E "epoch|best|pool-order|Maximum" box/logs/box4_r86_s$s.log | cut -c1-160; done
python - <<'PY'
import numpy as np; from scipy.stats import rankdata, spearmanr; from sklearn.metrics import roc_auc_score
O = 'box/work/box4_r86/'; P = np.load('adx/pool_rg/pool_r6_rg.npz'); y = P['y_va']
a, b = np.load(O + 'r86_val_seed1.npy'), np.load(O + 'r86_val_seed2.npy'); r = (rankdata(a) + rankdata(b)) / (2 * len(a))
np.save(O + 'box4_r86_va.npy', r.astype(np.float32)); np.save(O + 'box4_r86_Rva.npy', P['va_rowidx'])
base = np.load('box/work/combo13s/combo13s_va.npy')
print('2-seed AUC', round(roc_auc_score(y, r), 5), '| seed corr', round(spearmanr(a, b)[0], 4), '| Spearman vs combo13s', round(spearmanr(r, base)[0], 4))
PY
python box/pretest.py --name box4_r86 --val $PWD/box/work/box4_r86/box4_r86_va.npy --base $PWD/box/work/combo13s/combo13s_va.npy 2>&1 | tail -n 6
echo "=== R86 done $(date -u '+%F %T') UTC"
