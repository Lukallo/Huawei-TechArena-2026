#!/usr/bin/env bash
# R40 (laptop 3 Nov 10:57) box5 assignments for combo14 = R25 twins on K16 (+ K20 family finals):
#   (1) box5_mnlx_g6s01_k16 on the K16 R25 cache: same vector-free exposure + G6 inputs (box/work/k16/box5_mx_g6_*), DATA_DIR =
#       box/work/i2c_r25_k16 (rows asserted = k16's), seeds 0,1 -> box5_r25mnlx_g6_k16;
#   (2) the R25 J40d net: J40d cols rebuilt with SPHFIT_TAG=_lw_r25 (the cc cols read the sphere vectors; EASE does not), appended to
#       J26a K16's mx_a inputs -> mx_d_r25, net on the K16 R25 cache, seeds 0,1 -> box5_r25j40dk16b;
#   gates: box/pretest.py over combo10bag4 + replacement over pool + kept + the member it would replace (box5_r18j40dk16 /
#   box5_mnlx_g6s01_k16); val sides uploaded. FINALS: R25 final caches K16 + K20 (pipeline final SPHFIT_TAG=_lw_r25, used as soon as
#   final_Xev/Rev are written), then both nets' final + the box5_r25_k{16,20}g6 family finals (n* from box5_r25.sh's val runs); ev uploaded.
#   nohup bash box/drivers/box5_r40.sh > box/logs/box5_r40.log 2>&1 &
set -uo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd -P); cd $B; . .venv/bin/activate
TAG=_lw_r25; BASEC=box/work/combo10/combo10bag4_va.npy; PK="python $B/box/drivers/box4_peak.py"
FT="FT_LOGW=0.3 FT_EPOCHS=16"
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 $FT"
JW=$B/box/work/box5_j40d_r25; C16=$B/box/work/i2c_r25_k16; mkdir -p $JW
say() { echo "$(date -u '+%F %T') UTC $*"; }
stable() { a=$(stat -c %s $1 2>/dev/null || echo 0); sleep 30; b=$(stat -c %s $1 2>/dev/null || echo 0); [ "$a" = "$b" ] && [ "$b" -gt 0 ]; }
pre() { python box/pretest.py --name $1_c10b4 --val $2 --val-rows $3 --base $BASEC > box/logs/box5_pretest_$1.log 2>&1 || true
  echo "  $1 over combo10bag4: $(grep -h -E 'alone|^PRETEST' box/logs/box5_pretest_$1.log | tr '\n' ' ')"; }
rep() { g=box/logs/box5_gate_$1_$2.log; bash box/drivers/box5_gate.sh box5_kept/kept_$2.json gate --name $1_vs_$2 --val $3 --val-rows $4 > $g 2>&1 || true
  echo "  $1 replacement over $2: $(grep -h -E '^GATE' $g) | $(grep -h 'house refit' $g | grep -oE 'weight [0-9.]+/48')"; }
upva() { U=box/work/box5_upload; cp $2 $U/$1_va.npy; cp $3 $U/$1_Rva.npy; for f in va Rva; do python box/ghrel.py upload box-results $U/$1_$f.npy >/dev/null; done; say "uploaded $1_{va,Rva}"; }
upev() { python -c "
import numpy as np; v=np.load('$2'); R=np.load('$3'); n=len(np.load('data/eval.npz')['r_rowid'])
assert len(v)==len(R)==n and len(np.unique(R))==n and np.isfinite(v).all(), (len(v), len(R), n)" || { say "$1 ev CHECK FAILED"; return 1; }
  U=box/work/box5_upload; cp $2 $U/$1_ev.npy; cp $3 $U/$1_Rev.npy; for f in ev Rev; do python box/ghrel.py upload box-results $U/$1_$f.npy >/dev/null; done; say "uploaded $1_{ev,Rev}"; }
fcache() { L=$1; K=${L#k}; W=$B/box/work/i2c_r25_$L; mkdir -p $W/F $W/l1 $W/runF
  for f in $W/train.npz $W/eval.npz $W/meta.npz $W/ft_c*_k${K}_*.npz $W/sphfit_c*_k${K}_lw.npy $W/sphfit_c*_k${K}${TAG}.npy; do
    [ -e $W/F/$(basename $f) ] || ln -s $(readlink -f $f) $W/F/$(basename $f); done
  [ $(ls $W/F/sphfit_c*_k${K}${TAG}.npy | wc -l) = 7 ] || { say "$L R25 vectors missing for finals"; return 1; }
  [ -f $W/F/final_Rev.npy ] || (cd $W/runF && env $BASE SPHFIT_TAG=$TAG K_SVD=$K N_THREADS=16 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
      MKL_NUM_THREADS=8 DATA_DIR=$W/F PRED_OUT=$W/l1/sf_ev.npy CACHE_ONLY=1 python $B/pipeline.py final > $W/final.log 2>&1) &
  until [ -f $W/F/final_Rev.npy ] && stable $W/F/final_Xev.npy && stable $W/F/final_Rev.npy; do sleep 30; done
  for f in final_Xtr.npy final_ytr.npy final_Rtr.npy final_cols.txt final_Xev.npy final_Rev.npy; do ln -sf F/$f $W/$f; done
  printf "K_SVD=%s\nSPHFIT_TAG=%s\n" $K $TAG > $W/final_meta.txt
  cmp -s $B/box/work/$L/final_Rtr.npy $W/final_Rtr.npy && cmp -s $B/box/work/$L/final_Rev.npy $W/final_Rev.npy || { say "$L R25 final rows differ"; return 1; }
  touch $W/R25_FINAL_CACHE_READY; say "$L R25 final cache ready (rows = $L's)"; }
net() { [ -f $5 ] || env $1 LOSS=mnl SEED=$2 TAG=$3 DATA_DIR=$C16 $4 N_THREADS=22 $PK python box/box3_mnlx.py $6 > box/logs/$3_${6}_s$2.log 2>&1; }
avg() { python -c "
import numpy as np; from scipy.stats import rankdata
a,b=np.load('$2'),np.load('$3'); np.save('$1',(rankdata(a)+rankdata(b))/(2*len(a))); print('  seed corr', round(np.corrcoef(rankdata(a),rankdata(b))[0,1],4))"; }

say "R40 box5 start"
cmp -s box/work/k16/v_Rtr.npy $C16/v_Rtr.npy && cmp -s box/work/k16/v_Rva.npy $C16/v_Rva.npy || { say "K16 R25 val cache rows differ"; exit 1; }
fcache k16 & fcache k20 &
# heavy J40d R25 cols only once combo13's R18 eval sides are up (box5_r18final_fast.sh done)
until grep -q "FAST PATH done" box/logs/box5_r18final_fast.log 2>/dev/null; do sleep 30; done; say "R18 finals up; J40d R25 cols start"
for d in 1 2 3 4 5 6 7; do [ -f $JW/part_c$d.npz ] || env STEP=cut DAY=$d CACHE=box/work/k16 K=16 W=$JW SPHFIT_TAG=$TAG OMP_NUM_THREADS=10 \
    OPENBLAS_NUM_THREADS=10 MKL_NUM_THREADS=10 python box/box5_j40d_cols.py > box/logs/box5_j40dr25_c$d.log 2>&1 & done; wait_cuts() { for d in 1 2 3 4 5 6 7; do until [ -f $JW/part_c$d.npz ]; do grep -q Traceback box/logs/box5_j40dr25_c$d.log && return 1; sleep 15; done; done; }
wait_cuts || { say "J40d R25 cut FAILED"; exit 1; }
for m in val final; do [ -f $JW/j40d_$m.npz ] || STEP=assemble MODE=$m CACHE=box/work/k16 K=16 W=$JW OUT=$JW/j40d_$m.npz python box/box5_j40d_cols.py; done
python - <<'PY'
import numpy as np
J = "box/work/box5_j26k16/"; W = "box/work/box5_j40d_r25/"; C = "box/work/k16/"
for m, pre, a, b in (("val", "v_", "tr", "va"), ("final", "final_", "ftr", "fev")):
    z = np.load(W + f"j40d_{m}.npz")
    assert np.array_equal(z["Rtr"], np.load(C + f"{pre}Rtr.npy")) and np.array_equal(z["Rte"], np.load(C + ("v_Rva.npy" if m == "val" else "final_Rev.npy")))
    for part, F in ((a, z["Ftr"]), (b, z["Ate"])):
        X = np.load(J + f"mx_a_{part}.npy", mmap_mode="r"); assert len(X) == len(F)
        np.save(W + f"mx_d_{part}.npy", np.hstack([np.asarray(X), F]).astype(np.float32))
    print(f"J40D_R25_INPUTS_OK {m}: {X.shape[1]} + {F.shape[1]} cols", flush=True)
PY
TJ=box5_r25j40dk16b; TM=box5_r25mnlx_g6_k16; G=$B/box/work/k16
net "EXPO_TR=$JW/mx_d_tr.npy EXPO_VA=$JW/mx_d_va.npy" 0 $TJ CACHE_PRE=v_ $C16/v_${TJ}_va_seed0.npy val &
net "EXPO_TR=$JW/mx_d_tr.npy EXPO_VA=$JW/mx_d_va.npy" 1 $TJ CACHE_PRE=v_ $C16/v_${TJ}_va_seed1.npy val &
net "EXPO_TR=$G/box5_mx_g6_tr.npy EXPO_VA=$G/box5_mx_g6_va.npy" 0 $TM CACHE_PRE=v_ $C16/v_${TM}_va_seed0.npy val &
net "EXPO_TR=$G/box5_mx_g6_tr.npy EXPO_VA=$G/box5_mx_g6_va.npy" 1 $TM CACHE_PRE=v_ $C16/v_${TM}_va_seed1.npy val &
wait
for T in $TJ $TM; do for s in 0 1; do echo "  $T s$s: $(grep -h 'val AUC' box/logs/${T}_val_s$s.log | tail -1 | grep -oE 'val AUC [0-9.]+')"; done
  avg $C16/v_${T}_va.npy $C16/v_${T}_va_seed0.npy $C16/v_${T}_va_seed1.npy; pre $T $C16/v_${T}_va.npy $C16/v_Rva.npy; upva $T $C16/v_${T}_va.npy $C16/v_Rva.npy; done
rep $TJ live8_plus_r18j40dk16 $C16/v_${TJ}_va.npy $C16/v_Rva.npy
rep $TM live8_plus_mnlg6 $C16/v_${TM}_va.npy $C16/v_Rva.npy
say "R40 val done; finals"
until [ -f $C16/R25_FINAL_CACHE_READY ]; do sleep 30; done
net "EXPO_TR=$JW/mx_d_ftr.npy EXPO_EV=$JW/mx_d_fev.npy" 0 $TJ FINAL_K=16 $C16/${TJ}_ev_seed0.npy final &
net "EXPO_TR=$JW/mx_d_ftr.npy EXPO_EV=$JW/mx_d_fev.npy" 1 $TJ FINAL_K=16 $C16/${TJ}_ev_seed1.npy final &
net "EXPO_TR=$G/box5_mx_g6_ftr.npy EXPO_EV=$G/box5_mx_g6_fev.npy" 0 $TM FINAL_K=16 $C16/${TM}_ev_seed0.npy final &
net "EXPO_TR=$G/box5_mx_g6_ftr.npy EXPO_EV=$G/box5_mx_g6_fev.npy" 1 $TM FINAL_K=16 $C16/${TM}_ev_seed1.npy final &
famfin() { L=$1; W=$B/box/work/i2c_r25_$L; N=box5_r25_${L}g6
  until [ -f $W/fam_${N}_VAL_DONE ] && [ -f $W/R25_FINAL_CACHE_READY ]; do sleep 30; done
  [ -f $W/fam_${N}_FINAL_DONE ] || FEXTRA=$B/box/work/$L/box5_g6x_final.npz MODE=final DIR=$W NAME=$N SEEDS=1,2 N_THREADS=16 OMP_NUM_THREADS=16 \
      python box/drivers/box5_rss.py python box/box3_famx.py > box/logs/box5_famfinal_$N.log 2>&1
  upev $N $W/l1/fam_${N}_ev.npy $W/final_Rev.npy; }
famfin k16 & famfin k20 &
wait
for T in $TJ $TM; do avg $C16/${T}_ev.npy $C16/${T}_ev_seed0.npy $C16/${T}_ev_seed1.npy && upev $T $C16/${T}_ev.npy $C16/final_Rev.npy; done
say "R40 box5 done"
