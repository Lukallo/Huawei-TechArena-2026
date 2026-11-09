#!/usr/bin/env bash
# R84 GBDT side (box5): wait for box1's r84_ready_val.tar, extract to ../box5_dl/r84r/x, CatBoost seed 0 (then 1) on all cores,
# 2-seed rank avg, pretest over combo13 and as a swap for rgxg6 (box1_rgxg6_va), upload val sides.
set -uo pipefail; B=$(cd "$(dirname "$0")/../.." && pwd -P); cd $B; . .venv/bin/activate
DL=$B/../box5_dl/r84r; O=box/work/box5_r84; mkdir -p $DL/x $O; say() { echo "$(date -u '+%F %T') UTC $*"; }
for c in 1737417600 1737504000 1737590400; do for t in day first; do echo train_${c}_${t}_1737676800; done; done > $DL/want.txt; echo score_1737676800_val_0 >> $DL/want.txt
for f in $(cat $DL/want.txt); do [ -s $DL/x/$f.parquet ] || (cd $DL/x && python $B/box/ghrel.py download box-results r84v_$f.parquet >/dev/null && mv r84v_$f.parquet $f.parquet) & done; wait
for f in $(cat $DL/want.txt); do [ -s $DL/x/$f.parquet ] || { say "missing $f"; exit 1; }; done; (cd $DL/x && md5sum *.parquet | cut -c1-8 | tr '\n' ' '; echo)
say "frames ready"
for s in 0 1; do D=$DL/x SEED=$s OUT=$O NT=88 \
  python box/drivers/box5_rss.py python -u box/box5_r84_cat.py > box/logs/box5_r84cat_s$s.log 2>&1; grep -hE 'VAL|top:|Traceback|Error|rc=' box/logs/box5_r84cat_s$s.log | cut -c1-400
  [ -f $O/box5_r84cat_s${s}_va.npy ] || { say "seed $s FAILED"; exit 1; }
  if [ $s = 0 ]; then python box/pretest.py --name box5_r84cat_s0_c13 --val $O/box5_r84cat_s0_va.npy --val-rows $O/box5_r84cat_s0_Rva.npy --base box/work/combo13/combo13_va.npy 2>&1 | grep -E 'alone|PRETEST'; fi
done
python -c "
import numpy as np; from scipy.stats import rankdata
O='$O/'; a,b=(np.load(O+f'box5_r84cat_s{s}_va.npy') for s in (0,1)); np.save(O+'box5_r84cat_va.npy',(rankdata(a)+rankdata(b))/(2*len(a)))
np.save(O+'box5_r84cat_Rva.npy',np.load(O+'box5_r84cat_s0_Rva.npy')); print('seed corr',round(np.corrcoef(rankdata(a),rankdata(b))[0,1],4))"
python box/pretest.py --name box5_r84cat_c13 --val $O/box5_r84cat_va.npy --val-rows $O/box5_r84cat_Rva.npy --base box/work/combo13/combo13_va.npy 2>&1 | grep -E 'alone|PRETEST'
U=box/work/box5_upload; for f in va Rva; do cp $O/box5_r84cat_$f.npy $U/; python box/ghrel.py upload box-results $U/box5_r84cat_$f.npy >/dev/null; done
say "R84cat val done (uploaded box5_r84cat_{va,Rva})"
