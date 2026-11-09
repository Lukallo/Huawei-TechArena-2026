#!/usr/bin/env bash
# box5 (coordinator 3 Nov 12:34 + box3 12:36): the R25 MNL members that can still count as ADDITIONS to combo13.
#   (1) box5_r25j26k16a: J26 K16 arm-a net (box/work/box5_j26k16/mx_a_*: expo + G6 + L14 b0, vector-free) on the K16 R25 cache
#       (box/work/i2c_r25_k16, rows = k16's), 8 seeds (0-7), rank average. combo13 has no K16 J26 member, so it is a new addition.
#   (2) box5_r25mnlx_g6_k20: box5's K20 G6 MNL inputs (box/work/k20/box5_mx_g6_*, vector-free) on the K20 R25 cache, seeds 0,1:
#       an R25 twin candidate for osprey's box6_mnlx_g6k20s23 (box3: not covered elsewhere).
#   Gates: box/pretest.py over combo10bag4 (combo13's val side is not on box-results), (1) also vs pool + live kept. Val sides
#   uploaded; finals on the R25 final caches (ready), ev uploaded.
#   nohup bash box/drivers/box5_r25j26.sh > box/logs/box5_r25j26.log 2>&1 &
set -uo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); cd $B; . .venv/bin/activate
BASEC=box/work/combo10/combo10bag4_va.npy; PK="python $B/box/drivers/box4_peak.py"
C16=$B/box/work/i2c_r25_k16; C20=$B/box/work/i2c_r25_k20; J=$B/box/work/box5_j26k16; G20=$B/box/work/k20
TA=box5_r25j26k16a; TM=box5_r25mnlx_g6_k20; SEEDS="0 1 2 3 4 5 6 7"
say() { echo "$(date -u '+%F %T') UTC $*"; }
pre() { python box/pretest.py --name $1_c10b4 --val $2 --val-rows $3 --base $BASEC > box/logs/box5_pretest_$1.log 2>&1 || true
  echo "  $1 over combo10bag4: $(grep -h -E 'alone|^PRETEST' box/logs/box5_pretest_$1.log | tr '\n' ' ')"; }
upva() { U=box/work/box5_upload; cp $2 $U/$1_va.npy; cp $3 $U/$1_Rva.npy; for f in va Rva; do python box/ghrel.py upload box-results $U/$1_$f.npy >/dev/null; done; say "uploaded $1_{va,Rva}"; }
upev() { python -c "
import numpy as np; v=np.load('$2'); R=np.load('$3'); n=len(np.load('data/eval.npz')['r_rowid'])
assert len(v)==len(R)==n and len(np.unique(R))==n and np.isfinite(v).all(), (len(v), len(R), n)" || { say "$1 ev CHECK FAILED"; return 1; }
  U=box/work/box5_upload; cp $2 $U/$1_ev.npy; cp $3 $U/$1_Rev.npy; for f in ev Rev; do python box/ghrel.py upload box-results $U/$1_$f.npy >/dev/null; done; say "uploaded $1_{ev,Rev}"; }
net() { [ -f $6 ] || env $1 LOSS=mnl SEED=$2 TAG=$3 DATA_DIR=$4 $5 N_THREADS=${NT:-8} $PK python box/box3_mnlx.py $7 > box/logs/$3_${7}_s$2.log 2>&1; }
avgn() { python -c "
import numpy as np, sys; from scipy.stats import rankdata
fs=sys.argv[2:]; xs=[rankdata(np.load(f)) for f in fs]; np.save(sys.argv[1], sum(xs)/(len(xs)*len(xs[0])))
c=np.corrcoef(xs); print('  seed corr min', round(min(c[i,j] for i in range(len(xs)) for j in range(i)),4), 'n', len(xs))" "$@"; }

say "R25 J26-K16 (8 seeds) + G6 MNL K20 start"
for C in $C16 $C20; do L=$([ $C = $C16 ] && echo k16 || echo k20)
  cmp -s box/work/$L/v_Rtr.npy $C/v_Rtr.npy && cmp -s box/work/$L/v_Rva.npy $C/v_Rva.npy && [ -f $C/R25_FINAL_CACHE_READY ] || { say "$L R25 cache not ready/rows differ"; exit 1; }; done
for s in $SEEDS; do net "EXPO_TR=$J/mx_a_tr.npy EXPO_VA=$J/mx_a_va.npy" $s $TA $C16 CACHE_PRE=v_ $C16/v_${TA}_va_seed$s.npy val & done
for s in 0 1; do net "EXPO_TR=$G20/box5_mx_g6_tr.npy EXPO_VA=$G20/box5_mx_g6_va.npy" $s $TM $C20 CACHE_PRE=v_ $C20/v_${TM}_va_seed$s.npy val & done
wait
for s in $SEEDS; do echo "  $TA s$s: $(grep -h 'val AUC' box/logs/${TA}_val_s$s.log | tail -1 | grep -oE 'val AUC [0-9.]+')"; done
for s in 0 1; do echo "  $TM s$s: $(grep -h 'val AUC' box/logs/${TM}_val_s$s.log | tail -1 | grep -oE 'val AUC [0-9.]+')"; done
avgn $C16/v_${TA}_va.npy $(for s in $SEEDS; do echo $C16/v_${TA}_va_seed$s.npy; done)
avgn $C20/v_${TM}_va.npy $C20/v_${TM}_va_seed0.npy $C20/v_${TM}_va_seed1.npy
pre $TA $C16/v_${TA}_va.npy $C16/v_Rva.npy; pre $TM $C20/v_${TM}_va.npy $C20/v_Rva.npy
upva $TA $C16/v_${TA}_va.npy $C16/v_Rva.npy; upva $TM $C20/v_${TM}_va.npy $C20/v_Rva.npy
g=box/logs/box5_gate_${TA}_live8.log; bash box/drivers/box5_gate.sh box5_kept/kept_live8.json gate --name ${TA}_vs_live8 --val $C16/v_${TA}_va.npy --val-rows $C16/v_Rva.npy > $g 2>&1 || true
echo "  $TA vs pool + kept: $(grep -h -E '^GATE' $g) | $(grep -h 'house refit' $g | grep -oE 'weight [0-9.]+/48')"
say "val done; finals"
NT=10
for s in $SEEDS; do net "EXPO_TR=$J/mx_a_ftr.npy EXPO_EV=$J/mx_a_fev.npy" $s $TA $C16 FINAL_K=16 $C16/${TA}_ev_seed$s.npy final & done
for s in 0 1; do net "EXPO_TR=$G20/box5_mx_g6_ftr.npy EXPO_EV=$G20/box5_mx_g6_fev.npy" $s $TM $C20 FINAL_K=20 $C20/${TM}_ev_seed$s.npy final & done
wait
avgn $C16/${TA}_ev.npy $(for s in $SEEDS; do echo $C16/${TA}_ev_seed$s.npy; done) && upev $TA $C16/${TA}_ev.npy $C16/final_Rev.npy
avgn $C20/${TM}_ev.npy $C20/${TM}_ev_seed0.npy $C20/${TM}_ev_seed1.npy && upev $TM $C20/${TM}_ev.npy $C20/final_Rev.npy
say "R25 J26-K16 + G6 MNL K20 done"
