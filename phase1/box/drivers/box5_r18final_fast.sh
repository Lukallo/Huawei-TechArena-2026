#!/usr/bin/env bash
# box5 R18 finals FAST PATH (next to box5_r18final.sh): pipeline.py final writes final_Xtr/ytr/Rtr/cols early and final_Xev +
# final_Rev right after the eval build, ~35 min before it finishes its own (unused) LightGBM bag. As soon as both eval files exist and
# have stopped growing, link the cache into the lineage dir (rows asserted = the source lineage's), run the family final and (K16)
# the J40d final nets, and upload. box5_r18final.sh later finds fam_*_FINAL_DONE / *_ev_seed*.npy and skips those steps.
#   nohup bash box/drivers/box5_r18final_fast.sh "k16 k20" > box/logs/box5_r18final_fast.log 2>&1 &
set -uo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); cd $B; . .venv/bin/activate
LS=${1:-"k16 k20"}; TAG=_lw_r18
say() { echo "$(date -u '+%F %T') UTC $*"; }
stable() { a=$(stat -c %s $1 2>/dev/null || echo 0); sleep 30; b=$(stat -c %s $1 2>/dev/null || echo 0); [ "$a" = "$b" ] && [ "$b" -gt 0 ]; }
upev() { python -c "
import numpy as np; v=np.load('$2'); R=np.load('$3'); n=len(np.load('data/eval.npz')['r_rowid'])
assert len(v)==len(R)==n and len(np.unique(R))==n and np.isfinite(v).all(), (len(v), len(R), n)" || { say "$1 ev CHECK FAILED"; return 1; }
  U=box/work/box5_upload; cp $2 $U/$1_ev.npy; cp $3 $U/$1_Rev.npy; for f in ev Rev; do python box/ghrel.py upload box-results $U/$1_$f.npy >/dev/null; done
  say "uploaded $1_{ev,Rev}"; }
fast() { L=$1; K=${L#k}; S=$B/box/work/$L; W=$B/box/work/i2c_r18_$L; N=box5_r18_${L}g6
  until [ -f $W/F/final_Rev.npy ] && stable $W/F/final_Xev.npy && stable $W/F/final_Rev.npy; do sleep 30; done
  for f in final_Xtr.npy final_ytr.npy final_Rtr.npy final_cols.txt final_Xev.npy final_Rev.npy; do [ -f $W/F/$f ] || { say "$L missing F/$f"; return 1; }; ln -sf F/$f $W/$f; done
  printf "K_SVD=%s\nSPHFIT_TAG=%s\n" $K $TAG > $W/final_meta.txt
  cmp -s $S/final_Rtr.npy $W/final_Rtr.npy && cmp -s $S/final_Rev.npy $W/final_Rev.npy || { say "$L final rows differ from $S"; return 1; }
  say "$L final cache files ready (fast path), rows = $L's"
  [ -f $W/fam_${N}_FINAL_DONE ] || FEXTRA=$S/box5_g6x_final.npz MODE=final DIR=$W NAME=$N SEEDS=1,2 N_THREADS=24 OMP_NUM_THREADS=24 \
      python box/drivers/box5_rss.py python box/box3_famx.py > box/logs/box5_famfinal_$N.log 2>&1 &
  fp=$!
  if [ $L = k16 ]; then C=$W; T=box5_r18j40dk16; J=$B/box/work/box5_j40d
    for s in 0 1; do [ -f $C/${T}_ev_seed$s.npy ] || EXPO_TR=$J/mx_d_ftr.npy EXPO_EV=$J/mx_d_fev.npy LOSS=mnl SEED=$s TAG=$T DATA_DIR=$C FINAL_K=16 \
        N_THREADS=16 python box/drivers/box4_peak.py python box/box3_mnlx.py final > box/logs/${T}_final_s$s.log 2>&1 & done
  fi
  wait $fp; tail -n 2 box/logs/box5_famfinal_$N.log | sed 's/cmd=.*//'
  [ -f $W/l1/fam_${N}_ev.npy ] && upev $N $W/l1/fam_${N}_ev.npy $W/final_Rev.npy
  if [ $L = k16 ]; then wait
    python -c "
import numpy as np; from scipy.stats import rankdata
C='$W/'; T='box5_r18j40dk16'; e0,e1=(np.load(C+f'{T}_ev_seed{s}.npy') for s in (0,1)); np.save(C+f'{T}_ev.npy',(rankdata(e0)+rankdata(e1))/(2*len(e0)))
print('  box5_r18j40dk16 final seed corr', round(np.corrcoef(rankdata(e0),rankdata(e1))[0,1],4))" && upev box5_r18j40dk16 $W/box5_r18j40dk16_ev.npy $W/final_Rev.npy
  fi
}
say "R18 finals FAST PATH [$LS] start"
for L in $LS; do fast $L & done; wait
say "R18 finals FAST PATH done"
