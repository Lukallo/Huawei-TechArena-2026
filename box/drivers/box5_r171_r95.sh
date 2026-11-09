#!/usr/bin/env bash
# R171: P5 r95 term at origin C6 (box1 r84v C6 frames, 3 cuts C3-C5), seeds 0,1, rounds fixed = C4 n* 250, box5_d6_rows order.
# then the 2-seed rank average in box5_d6_rows order. FR=<dir with train_{C3,C4,C5}_{day,first}_1737849600 + score_1737849600_val_0>
set -uo pipefail; cd "$(dirname "$0")/../.."; . .venv/bin/activate; O=box/work/box5_r170; FR=${FR:?r84v C6 frames dir}
for s in 0 1; do MODE=c6 ROWS=box/work/box5_r152/box5_d6_rows.npy YF=box/work/box5_r152/box5_d6_y.npy SEED=$s FR=$FR OUT=$O NT=32 python -u box/box5_r95_clogit.py > box/logs/r171/r95_c6_s$s.log 2>&1 & done; wait
python -c "
import numpy as np, hashlib; from scipy.stats import rankdata; from sklearn.metrics import roc_auc_score as A
O='$O/'; a,b=(np.load(O+f'box5_r95clogit_s{s}_c6_va.npy') for s in (0,1)); v=(rankdata(a)+rankdata(b))/(2*len(a)); f=O+'box5_r95clogit_c6_va.npy'; np.save(f,v)
y=np.load('box/work/box5_r152/box5_d6_y.npy'); print('box5_r95clogit_c6_va.npy rows', len(v), 'C6 AUC', round(A(y,v),5), 'md5', hashlib.md5(open(f,'rb').read()).hexdigest())"
echo "R171 r95 c6 done $(date -u +%T)"
