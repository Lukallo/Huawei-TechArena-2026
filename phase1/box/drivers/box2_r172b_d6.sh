#!/usr/bin/env bash
# box2 R172b, arm A1 = box4_mnlx_g6s23s4, the d6 LEG (C6) end to end (marla 15:52 pre-registration, split box1 15:54 / marla 15:53):
#   real side  : box4's shipped d6 recipe verbatim (box4 15:54): G6 at C6 -> MNL inputs -> box3_mnlx.py val per seed 0-3, LOSS=mnl, N_THREADS 14
#                (the real inputs are asserted byte-equal to box4's md5s, so the control reproduces the shipped member's inputs)
#   twin side  : box1's r172b_twin_k24.sh leg 6 logic on twin r172fix_c6_s7 (621bb601): fam.sh prep + pipeline.py TRAIN_ONLY=1 VAL_DAY=6
#                CACHE_PRE=d6_, then the same G6 / expo / MNL input builders on the twin cache
#   per seed s : PRETRAIN (fableB_mnlx_pt.py pretrain, EPOCHS=2, SAVE_STATE) -> ARM fine-tune (INIT_STATE, shipped recipe) ; CONTROL = the same
#                fine-tune with INIT_STATE unset. Outputs in box/work/box2_r172b/ (box2's own dir); logs box/logs/box2_r172b_*.log
set -e; cd "$(dirname "$0")/../.."; . .venv/bin/activate; H=$(pwd)
K=24; FT="FT_LOGW=0.3 FT_EPOCHS=16"; C6=1737849600; D=box/work/k24; O=box/work/box2_r172b; L=box/logs; mkdir -p $O
BASE="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 BAG=1 MF=1 FT=1 EV=1 CACHE_X=1 TARGETS=all SPHFIT=1 PIPE_SEED=3 $FT"
say() { echo "$(date -u +%T) $*"; }
md5() { md5sum < "$1" | cut -c1-8; }

real() {   # box4's d6 inputs on box2's real K24 d6_ cache (expo_val_d6_.npz already built here for R171)
  [ -s $O/g6x_d6.npz ] || MODE=val CACHE=$D PRE=d6_ VAL_DAY=6 G6=1 OUT=$O/g6x_d6.npz python box/box3_g5_extra.py > $L/box2_r172b_real_g6.log 2>&1
  [ -s $O/mx_g6_d6_tr.npy ] || MODE=val DIR=$D PRE=d6_ EXPO_NPZ=$D/expo_val_d6_.npz G6X=$O/g6x_d6.npz OUT=$O/mx_g6_d6 python box/box4_mnlx_inputs_pre.py > $L/box2_r172b_real_mx.log 2>&1
  say "real inputs: g6x $(md5 $O/g6x_d6.npz) (box4 2999c05c), mx tr $(md5 $O/mx_g6_d6_tr.npy) (940a2d50), va $(md5 $O/mx_g6_d6_va.npy) (04921b54)"
}
twin() {   # box1's leg-6 logic, verbatim apart from paths
  echo "twin(): DISABLED (marla 16:08: a twin dir needs the fmt's DUMMY eval.npz, this links the real one); box1 builds the d6 twin cache"; exit 1
  W=$O/k24_tw6; mkdir -p $W
  ln -sfn $H/box/work/r172b/tw/r172fix_c6_s7_train.npz $W/train.npz; ln -sfn $H/data/eval.npz $W/eval.npz; ln -sfn $H/data/meta.npz $W/meta.npz
  pids=""
  for d in 1 2 3 4 5 6; do c=$((1737331200 + d * 86400))
    ( export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 DATA_DIR=$W
      ls $W/ft_c${c}_k${K}_*lw0.3.npz >/dev/null 2>&1 || env K_SVD=$K $FT N_THREADS=4 python build_ft.py $d > $W/prep_ft_d$d.log 2>&1
      [ -f $W/sphfit_c${c}_k${K}_lw.npy ] || env VAL_DAY=$d K_SVD=$K $FT N_THREADS=4 python sphfit.py > $W/prep_sph_d$d.log 2>&1 ) & pids="$pids $!"; done
  for p in $pids; do wait $p; done; say "twin prep done"
  [ -s $W/d6_Xtr.npy ] || (export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 DATA_DIR=$W
      env $BASE TRAIN_ONLY=1 K_SVD=$K VAL_DAY=6 CACHE_PRE=d6_ N_THREADS=16 python pipeline.py val > $W/twin_cache.log 2>&1 || true)
  for f in d6_Xtr.npy d6_ytr.npy d6_Rtr.npy d6_cols.txt; do [ -s $W/$f ] || { say "TWIN_CACHE_FAILED: $f missing"; exit 1; }; done
  cmp -s $W/d6_cols.txt $D/d6_cols.txt || { say "TWIN_CACHE_FAILED: twin cols != real d6 cols"; exit 1; }
  say "twin cache done: $(wc -l < $W/d6_cols.txt) cols"
}
# split per marla 15:53 / box1 15:55: box1 builds the twin cache (uploaded in chunks); twin() is kept only as a fallback, run it with STAGE=twin
case "${STAGE:-real}" in real) real ;; twin) twin ;; esac
say "R172B_D6_STAGE_${STAGE:-real}_DONE"
