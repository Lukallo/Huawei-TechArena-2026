#!/usr/bin/env bash
# R170: P5's r95 term at origin C3 = box5_r95_clogit MODE=c3 on box1's r84v C3 frames (FR), seeds 0,1 (as shipped), rounds fixed = C4 n* (250),
# then the 2-seed rank average in box3_c3_rows order. FR=<dir with train_{C1,C2}_{day,first}_1737590400 + score_1737590400_val_0>
set -uo pipefail; cd "$(dirname "$0")/../.."; . .venv/bin/activate; O=box/work/box5_r170; FR=${FR:?r84v C3 frames dir}
for s in 0 1; do MODE=c3 SEED=$s FR=$FR OUT=$O NT=32 python -u box/box5_r95_clogit.py > box/logs/r170/r95_c3_s$s.log 2>&1 & done; wait
python -c "
import numpy as np, hashlib; from scipy.stats import rankdata; from sklearn.metrics import roc_auc_score as A
O='$O/'; a,b=(np.load(O+f'box5_r95clogit_s{s}_c3_va.npy') for s in (0,1)); v=(rankdata(a)+rankdata(b))/(2*len(a)); f=O+'box5_r95clogit_c3_va.npy'; np.save(f,v)
y=np.load('../box5_dl/r170/box3_c3_y.npy'); print('box5_r95clogit_c3_va.npy rows', len(v), 'C3 AUC', round(A(y,v),5), 'md5', hashlib.md5(open(f,'rb').read()).hexdigest())"
echo "R170 r95 c3 done $(date -u +%T)"
