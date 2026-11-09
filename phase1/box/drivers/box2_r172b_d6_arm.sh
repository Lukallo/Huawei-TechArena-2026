#!/usr/bin/env bash
# box2 R172b A1 (box4_mnlx_g6s23s4) d6 ARM (marla 15:52 pre-registration; pairs with box2_r172b_d6_ctl.sh, same box / seeds / env):
#  1) wait for box1's leg-6 dummy-eval twin cache on box-results-3 (r172b_tw6_manifest.json), reassemble Xtr, assert the manifest's
#     whole-array byte md5 + shape and the ytr / Rtr / cols md5s (box1 15:56 receiver check, mia 15:56)
#  2) twin dir = the twin's train.npz (r172fix_c6_s7 621bb601) + the fmt's DUMMY eval.npz (box6_r172_fmt.py :47-50; marla / Marsellus 16:08)
#  3) twin EXPO_TR = box/box4_twin_mxin.py (box4 16:24) on the twin cache (real names from box2's expo_val_d6_ / g6x_d6, columns only)
#  4) per seed 0-3: PRETRAIN fableB_mnlx_pt.py pretrain EPOCHS=2 (TWIN_CUT C6, REAL_COLS = real d6_cols.txt) -> SAVE_STATE
#  5) per seed 0-3: FINE-TUNE = the control's exact command + INIT_STATE / INIT_META, TAG=box4_mnlx_g6_d6_pt; then the 4-seed rank bag
set -e; cd "$(dirname "$0")/../.."; . .venv/bin/activate
O=box/work/box2_r172b; TW=$O/k24_tw6; I=$O/box4in; D=box/work/k24; L=box/logs; C6=1737849600; mkdir -p $TW
say() { echo "$(date -u +%T) $*"; }
# 1) wait for the manifest, then fetch every listed file
until [ -s $TW/r172b_tw6_manifest.json ]; do (cd $TW && python3 ../../../ghrel.py download box-results-3 r172b_tw6_manifest.json >/dev/null 2>&1) || true
  [ -s $TW/r172b_tw6_manifest.json ] || sleep 60; done
say "manifest found"
python - <<'PY'
import hashlib, json, os, subprocess, sys, numpy as np
TW = "box/work/box2_r172b/k24_tw6"; M = json.load(open(f"{TW}/r172b_tw6_manifest.json"))
assert M["prefix"] == "d6_", M["prefix"]
names = [p["file"] for p in M["parts"]] + [M[n]["file"] for n in ("d6_ytr.npy", "d6_Rtr.npy", "d6_cols.txt")]
for f in names:
    if not os.path.exists(f"{TW}/{f}"): subprocess.run([sys.executable, "../../../ghrel.py", "download", "box-results-3", f], cwd=TW, check=True)
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
for p in M["parts"]: assert md5(f"{TW}/{p['file']}") == p["md5"], f"part {p['file']} md5"
X = np.concatenate([np.load(f"{TW}/{p['file']}") for p in M["parts"]])
assert X.shape == tuple(M["shape"]) and hashlib.md5(np.ascontiguousarray(X).tobytes()).hexdigest() == M["Xtr_bytes_md5"], "reassembled Xtr != manifest"
np.save(f"{TW}/d6_Xtr.npy", X); del X
for n in ("d6_ytr.npy", "d6_Rtr.npy", "d6_cols.txt"):
    src = f"{TW}/{M[n]['file']}"; assert md5(src) == M[n]["md5"], f"{n} md5"
    if M[n]["file"] != n: os.replace(src, f"{TW}/{n}")
print("twin cache reassembled and verified:", M["shape"], "Xtr bytes md5", M["Xtr_bytes_md5"][:8], flush=True)
PY
cmp -s $TW/d6_cols.txt $D/d6_cols.txt || { say "twin d6_cols != real d6_cols"; exit 1; }
# 2) twin data files: the twin train.npz + the fmt's dummy eval.npz + meta.npz
ln -sfn $(pwd)/box/work/r172b/tw/r172fix_c6_s7_train.npz $TW/train.npz; cp -f data/meta.npz $TW/meta.npz
python - <<'PY'
import numpy as np
TW = "box/work/box2_r172b/k24_tw6"; T = np.load(f"{TW}/train.npz"); T0, DAY = 1737331200, 86400
np.savez(f"{TW}/eval.npz", r_ev=np.zeros(10, np.int32), r_user=np.zeros(10, np.int32), r_item=np.arange(10, dtype=np.int32),
         e_user=np.zeros(1, np.int32), e_ts=np.array([T0 + 8 * DAY], np.int64), e_tb=T['e_tb'][:1], e_dt=T['e_dt'][:1],
         h_off=np.zeros(2, np.int64), h_item=np.zeros(0, np.int32), h_ts=np.zeros(0, np.int64),
         r_rowid=np.array([f'dummy{k}' for k in range(10)]))
assert int(T["e_ts"].max()) < 1737849600, "twin has events >= C6"
print("dummy eval.npz written (box6_r172_fmt.py :47-50); twin e_ts.max < C6", flush=True)
PY
# 3) twin EXPO_TR
[ -s $O/tw6_mx_tr.npy ] || TWD=$TW TWC=$TW PRE=d6_ LEG=6 REAL_EXPO=$D/expo_val_d6_.npz REAL_G6=$O/g6x_d6.npz OUT=$O/tw6_mx_tr.npy \
  python box/box4_twin_mxin.py > $L/box2_r172b_d6_twmx.log 2>&1
say "twin EXPO_TR $(md5sum < $O/tw6_mx_tr.npy | cut -c1-8)"
# 4) pretrain, 4 seeds in parallel
for s in 0 1 2 3; do
  [ -s $O/box4_mnlx_g6s23s4_d6_s$s.pt ] || EXPO_TR=$O/tw6_mx_tr.npy LOSS=mnl SEED=$s TAG=box4_mnlx_g6_d6_pt DATA_DIR=$TW CACHE_PRE=d6_ EPOCHS=2 \
    SAVE_STATE=$O/box4_mnlx_g6s23s4_d6_s$s.pt REAL_COLS=$D/d6_cols.txt TWIN_CUT=$C6 NO_LGB_PRINT=1 N_THREADS=14 \
    python box/fableB_mnlx_pt.py pretrain > $L/box2_r172b_d6_pre_s$s.log 2>&1 &
done; wait
for s in 0 1 2 3; do [ -s $O/box4_mnlx_g6s23s4_d6_s$s.pt ] || { say "PRETRAIN_FAILED s$s"; exit 1; }; done; say "pretrain done"
# 5) fine-tune = the control's command + INIT_STATE
for s in 0 1 2 3; do
  EXPO_TR=$I/box4_mx_g6_d6_tr.npy EXPO_VA=$I/box4_mx_g6_d6_va.npy LOSS=mnl SEED=$s TAG=box4_mnlx_g6_d6_pt DATA_DIR=$D CACHE_PRE=d6_ N_THREADS=14 \
    INIT_STATE=$O/box4_mnlx_g6s23s4_d6_s$s.pt INIT_META="r172fix_c6_s7 cut $C6 EPOCHS_PRE 2" \
    python box/fableB_mnlx_pt.py val > $L/box2_r172b_d6_arm_s$s.log 2>&1 &
done; wait
for s in 0 1 2 3; do grep -q "INIT_STATE loaded" $L/box2_r172b_d6_arm_s$s.log || { say "ARM VOID: s$s log lacks the INIT_STATE line"; exit 1; }; done
python - <<'PY'
import hashlib, numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as A
D = "box/work/k24"; O = "box/work/box2_r172b"; y = np.load(f"{D}/d6_yva.npy").astype(int)
S = [np.load(f"{D}/d6_box4_mnlx_g6_d6_pt_va_seed{s}.npy").astype(np.float64) for s in range(4)]
bag = sum(rankdata(v) for v in S) / (4 * len(S[0])); p = f"{O}/box4_mnlx_g6s23s4_pt_d6.npy"; np.save(p, bag)
print("arm per-seed", [round(A(y, v), 5) for v in S], "bag", round(A(y, bag), 5), "md5", hashlib.md5(open(p, "rb").read()).hexdigest()[:8], flush=True)
PY
say "R172B_D6_ARM_DONE"
