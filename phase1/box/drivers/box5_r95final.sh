#!/usr/bin/env bash
# R95 eval side (box2 22:51, for P4): 2 seeds on the r84s_ final rg frames at n* 250 x 1.42, rank avg in eval.npz row order, checks, upload.
set -uo pipefail; cd "$(dirname "$0")/../.."; . .venv/bin/activate; O=box/work/box5_r95; say() { echo "$(date -u '+%F %T') UTC $*"; }
for s in 0 1; do MODE=final SEED=$s FR=../box5_dl/r84s OUT=$O NT=44 python box/drivers/box5_rss.py python -u box/box5_r95_clogit.py > box/logs/box5_r95_final_s$s.log 2>&1 & done; wait
for s in 0 1; do grep -hE 'FINAL|Traceback|Error|rc=' box/logs/box5_r95_final_s$s.log | cut -c1-300; [ -f $O/box5_r95clogit_s${s}_ev.npy ] || { say "seed $s FAILED"; exit 1; }; done
python -c "
import numpy as np; from scipy.stats import rankdata
O='$O/'; a,b=(np.load(O+f'box5_r95clogit_s{s}_ev.npy') for s in (0,1)); n=len(np.load('data/eval.npz')['r_rowid'])
assert len(a)==len(b)==n and np.isfinite(a).all() and np.isfinite(b).all()
np.save(O+'box5_r95clogit_ev.npy',(rankdata(a)+rankdata(b))/(2*n)); np.save(O+'box5_r95clogit_Rev.npy',np.arange(n))
print('  ev seed corr',round(np.corrcoef(rankdata(a),rankdata(b))[0,1],4),'rows',n,'(eval.npz r_rowid order; Rev = arange)')"
U=box/work/box5_upload; for f in ev Rev; do cp $O/box5_r95clogit_$f.npy $U/; python box/ghrel.py upload box-results $U/box5_r95clogit_$f.npy >/dev/null || { say "upload $f FAILED"; exit 1; }; done
(cd $U && md5sum box5_r95clogit_ev.npy box5_r95clogit_Rev.npy)
say "R95 ev done (uploaded box5_r95clogit_{ev,Rev})"
