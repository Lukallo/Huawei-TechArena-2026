#!/usr/bin/env bash
# R95 (box5): conditional-logit LightGBM on the rg val frames, seeds 0 and 1 in parallel (box/box5_r95_clogit.py, Marsellus 21:31 settings),
# then 2-seed rank avg, gates: alone, within-event Spearman vs combo13s, pretest ADD over combo13s.
#   nohup bash box/drivers/box5_r95.sh > box/logs/box5_r95.log 2>&1 &
set -uo pipefail; cd "$(dirname "$0")/../.."; . .venv/bin/activate; O=box/work/box5_r95; B13S=../box5_dl/c13s/box2_combo13s_va.npy
say() { echo "$(date -u '+%F %T') UTC $*"; }
for s in 0 1; do MODE=val SEED=$s FR=../box5_dl/r84r/x OUT=$O NT=44 NMAX=3000 python box/drivers/box5_rss.py python -u box/box5_r95_clogit.py > box/logs/box5_r95_val_s$s.log 2>&1 & done; wait
for s in 0 1; do grep -hE 'params|val curve|VAL|Traceback|Error|rc=' box/logs/box5_r95_val_s$s.log | cut -c1-700; [ -f $O/box5_r95clogit_s${s}_va.npy ] || { say "seed $s FAILED"; exit 1; }; done
python -c "
import numpy as np; from scipy.stats import rankdata
O='$O/'; a,b=(np.load(O+f'box5_r95clogit_s{s}_va.npy') for s in (0,1)); np.save(O+'box5_r95clogit_va.npy',(rankdata(a)+rankdata(b))/(2*len(a)))
np.save(O+'box5_r95clogit_Rva.npy',np.load(O+'box5_r95clogit_s0_Rva.npy')); print('  seed corr',round(np.corrcoef(rankdata(a),rankdata(b))[0,1],4))"
python box/pretest.py --name box5_r95clogit_c13s --val $O/box5_r95clogit_va.npy --val-rows $O/box5_r95clogit_Rva.npy --base $B13S 2>&1 | grep -E 'alone|PRETEST'
U=box/work/box5_upload; for f in va Rva; do cp $O/box5_r95clogit_$f.npy $U/; python box/ghrel.py upload box-results $U/box5_r95clogit_$f.npy >/dev/null; done
say "R95 val done (uploaded box5_r95clogit_{va,Rva})"
