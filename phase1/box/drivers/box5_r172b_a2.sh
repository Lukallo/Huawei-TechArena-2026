#!/usr/bin/env bash
# R172b A2 = box5_mnlx_g6s01_k16 (marla 15:52 prereg, Marsellus 15:50 GO, box5 owner). Shipped member: box3_mnlx.py (r5b_slatenet_expo) LOSS=mnl,
# seeds 0,1, default 8 epochs, last epoch; inputs = K16 cache + box5_mx_g6 expo (family.py exposure Ftr | box3_g5_extra G6 Ftr).
# Per leg L (twin dir, real fine-tune command):
#   va : twin box/work/r172fix/c4 (cut C4) -> real DATA_DIR=box/work/k16 CACHE_PRE=v_  EXPO box5_mx_g6_{tr,va}        (val mode)
#   d6 : twin box/work/r172fix/c6 (cut C6) -> real DATA_DIR=box/work/k16 CACHE_PRE=c6_ EXPO box5_r170/mx_g6_k16_c6_*  (val mode, R171 recipe)
#   ev : twin box/work/r172fix/c7 (cut C7) -> real DATA_DIR=box/work/k16 final, EXPO box5_mx_g6_{ftr,fev}, FINAL_K=16 (final mode)
# Steps: (1) twin EXPO_TR = hstack(expo_val_tw_.npz Ftr, tw_g6x_val.npz Ftr) [the box5_mx_g6 stack order], asserted == the real width;
# (2) PRETRAIN per seed: fableB_mnlx_pt.py pretrain, EPOCHS=2, SAVE_STATE, REAL_COLS; (3) ARM fine-tune = the shipped command with
# box/fableB_mnlx_pt.py + INIT_STATE + INIT_META, TAG=box5_mnlx_g6_k16_pt; (4) PAIRED CONTROL = the identical command, INIT_STATE unset,
# TAG=box5_mnlx_g6_k16_ctl, same box / seeds. Trainer file md5 is logged.
set -uo pipefail; cd "$(dirname "$0")/../.."; . .venv/bin/activate; NT=${NT:-12}; S=box/work/r172b; L=box/logs/r172b; mkdir -p $S $L
echo "trainer box/fableB_mnlx_pt.py md5 $(md5sum box/fableB_mnlx_pt.py | cut -c1-8); r5b_slatenet_expo.py md5 $(md5sum r5b_slatenet_expo.py | cut -c1-8)"
stack() { W=$1; REAL=$2; python - "$W" "$REAL" <<'PY'
import sys, numpy as np
W, REAL = sys.argv[1], sys.argv[2]; e = np.load(f"{W}/expo_val_tw_.npz"); g = np.load(f"{W}/tw_g6x_val.npz"); R = np.load(f"{W}/tw_Rtr.npy")
assert len(e["Ftr"]) == len(g["Ftr"]) == len(R), (len(e["Ftr"]), len(g["Ftr"]), len(R)); assert np.array_equal(g["Rtr"], R)
X = np.hstack([e["Ftr"], g["Ftr"]]).astype(np.float32); w = np.load(REAL, mmap_mode="r").shape[1]
assert X.shape[1] == w, f"twin expo width {X.shape[1]} != real {w}"; assert np.isfinite(X).all()
np.save(f"{W}/tw_mx_g6_tr.npy", X); print(f"{W}: twin EXPO_TR {X.shape} (expo {e['Ftr'].shape[1]} + G6 {g['Ftr'].shape[1]}) == real width {w}", flush=True)
PY
}
leg() { lg=$1; W=$(readlink -f $2); mode=$3; shift 3; REALX=$1; shift
  stack $W $REALX || { echo "$lg stack FAILED"; return 1; }
  for s in 0 1; do (
    ST=$S/box5_mnlx_g6s01_k16_${lg}_s$s.pt
    [ -f $ST ] || EXPO_TR=$W/tw_mx_g6_tr.npy LOSS=mnl SEED=$s TAG=box5_mnlx_g6_k16_pt DATA_DIR=$W CACHE_PRE=tw_ EPOCHS=2 SAVE_STATE=$ST \
      REAL_COLS=box/work/k16/v_cols.txt N_THREADS=$NT python -u box/fableB_mnlx_pt.py pretrain > $L/${lg}_pretrain_s$s.log 2>&1
    [ -f $ST ] || { echo "$lg s$s: no state"; exit 1; }
    env "$@" LOSS=mnl SEED=$s TAG=box5_mnlx_g6_k16_pt INIT_STATE=$ST INIT_META="$(basename $W) cut $(python -c "import json;print(json.load(open('$W/r6_twin3.json'))['cut'])") EPOCHS_PRE 2" \
      N_THREADS=$NT python -u box/fableB_mnlx_pt.py $mode > $L/${lg}_arm_s$s.log 2>&1 &
    env "$@" LOSS=mnl SEED=$s TAG=box5_mnlx_g6_k16_ctl N_THREADS=$NT python -u box/fableB_mnlx_pt.py $mode > $L/${lg}_ctl_s$s.log 2>&1 &
    wait; grep -q 'INIT_STATE loaded (strict)' $L/${lg}_arm_s$s.log && ! grep -q 'INIT_STATE loaded' $L/${lg}_ctl_s$s.log || echo "$lg s$s: INIT_STATE line check FAILED"
    echo "$lg s$s done $(date -u +%T)" ) & done; wait; }
case ${1:-all} in
  va|all) leg va box/work/r172fix/c4 val box/work/k16/box5_mx_g6_tr.npy EXPO_TR=box/work/k16/box5_mx_g6_tr.npy EXPO_VA=box/work/k16/box5_mx_g6_va.npy DATA_DIR=box/work/k16 CACHE_PRE=v_ ;;&
  d6|all) leg d6 box/work/r172fix/c6 val box/work/box5_r170/mx_g6_k16_c6_tr.npy EXPO_TR=box/work/box5_r170/mx_g6_k16_c6_tr.npy EXPO_VA=box/work/box5_r170/mx_g6_k16_c6_va.npy DATA_DIR=box/work/k16 CACHE_PRE=c6_ ;;&
  ev|all) leg ev box/work/r172fix/c7 final box/work/k16/box5_mx_g6_ftr.npy EXPO_TR=box/work/k16/box5_mx_g6_ftr.npy EXPO_EV=box/work/k16/box5_mx_g6_fev.npy DATA_DIR=box/work/k16 FINAL_K=16 ;;
esac
echo "R172b A2 ${1:-all} done $(date -u +%T)"
