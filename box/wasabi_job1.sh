#!/usr/bin/env bash
# loop-wasabi box job 1 (W5 / Q30): TARGET_END=split vs control on the tsn24 VAL_DAY=4 cache, q28 g-arm bag each.
# From data/{train,eval,meta}.npz + the r6_rg pool only. Run from anywhere; paths are repo-relative.
#   POOL=<path to pool_r6_rg.npz> nohup bash box/wasabi_job1.sh > box_out/wasabi_job1.out 2>&1 &
# Env: PY (default .venv/bin/python), NT threads per process (default 16), POOL (default data/pool/pool_r6_rg.npz).
# Steps (logs + PEAK lines in box_out/wasabi_job1/):
#   1. days 1-4, in parallel: warm fine-tune (build_ft.py) then sphere fit (sphere_fit.py --tag _prod)   [driver1]
#   2. in parallel: tsn24 VAL_DAY=4 cache, control (driver1 flags) -> data/spec/wctl24_*, and arm (+TARGET_END=split)
#      -> data/spec/wq30_24_*
#   3. q28 g-arm bag (r6_q28_family.py MODE=val ARMS=g): control first (its n* json), then the arm at fixed rounds
#      n*_ctl x (arm rows / ctl rows)^0.5 (NSTAR_FROM / NSTAR_MULT; NMAX raised to fit), REF = the control bag
#   4. va_wasabi_tsfx24g_{ctl,q30}.npy in the pool's va_rowidx order + Spearman of the control vs pool va_tsfx24g
#      (sanity >= 0.99) + arm-vs-control by delay cohort
set -u
cd "$(dirname "$0")/.." || exit 1
R="$PWD"; PY=${PY:-.venv/bin/python}; NT=${NT:-16}; export POOL=${POOL:-data/pool/pool_r6_rg.npz}
O=box_out/wasabi_job1; mkdir -p "$O" data/spec "$O/run_ctl/valpred_spec" "$O/run_q30/valpred_spec"  # pipeline saves valpred_{CACHE_PRE}*.npz in cwd
PROD="PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1 OE=1 KAPPA=1 SPH=1 MF=1 FT=1 EV=1 WARM=1 WARM_W=0.5 TARGETS=all SPHFIT=1"
say() { echo "$(date '+%F %T') $*"; }
run() {  # run LOG VAR=.. cmd..   (env + box/peak.py; PEAK line at the end of the log)
  local log=$1; shift; say "start $log"
  env "$@" > "$O/$log" 2>&1; local rc=$?
  say "end $log rc=$rc $(grep -h '^PEAK' "$O/$log" | tail -1)"; return $rc
}
day() {
  local d=$1 c=$((1737331200 + $1 * 86400))
  [ -f "data/ft_c${c}_k24_r0.4_c0.35_e8_w0.5s1t0.npz" ] || \
    run ft24_d$d.log WARM=1 WARM_W=0.5 K_SVD=24 $PY box/peak.py $PY build_ft.py $d || return 1
  [ -f "data/sphfit_c${c}_k24_prod.npy" ] || \
    run sph24_d$d.log VAL_DAY=$d K_SVD=24 N_THREADS=$NT $PY box/peak.py $PY sphere_fit.py \
      --lr 0.001 --dev random --patience 3 --epochs 40 --tag _prod || return 1
}
say "JOB1 start"
for f in data/train.npz data/eval.npz data/meta.npz "$POOL"; do [ -f "$f" ] || { say "missing $f"; exit 1; }; done

# 1. ft + sphere fits, days 1-4
pids=(); for d in 1 2 3 4; do day $d & pids+=($!); done
for p in "${pids[@]}"; do wait $p || { say "JOB1 stopped: ft/sphfit"; exit 1; }; done

# 2. the two caches (val rows are identical; only the training window differs)
[ -f data/spec/wctl24_Xva.npy ] || run val_ctl.log $PROD N_THREADS=$NT K_SVD=24 VAL_DAY=4 CACHE_X=1 \
  CACHE_PRE=spec/wctl24_ DATA_DIR="$R/data" $PY box/peak.py -C "$O/run_ctl" $PY "$R/pipeline.py" val &
p1=$!
[ -f data/spec/wq30_24_Xva.npy ] || run val_q30.log $PROD TARGET_END=split N_THREADS=$NT K_SVD=24 VAL_DAY=4 CACHE_X=1 \
  CACHE_PRE=spec/wq30_24_ DATA_DIR="$R/data" $PY box/peak.py -C "$O/run_q30" $PY "$R/pipeline.py" val &
p2=$!
wait $p1 || { say "JOB1 stopped: control cache"; exit 1; }
wait $p2 || { say "JOB1 stopped: arm cache"; exit 1; }
grep -h "train matrix\|VAL LightGBM" "$O/val_ctl.log" "$O/val_q30.log"
read -r MULT NMAX_A < <($PY -c "
import numpy as np, math
a, b = len(np.load('data/spec/wq30_24_Rtr.npy')), len(np.load('data/spec/wctl24_Rtr.npy'))
m = (a / b) ** 0.5; print(f'{m:.4f}', int(math.ceil(600 * m / 10) * 10 + 10))
assert (np.load('data/spec/wq30_24_Rva.npy') == np.load('data/spec/wctl24_Rva.npy')).all(), 'val rows differ'
")
say "train rows arm/control = $($PY -c "print(f'{$MULT**2:.3f}')"), round multiplier $MULT, arm NMAX $NMAX_A"

# 3. q28 g-arm bags: control, then the arm at n*_ctl x MULT
[ -f data/pt2wctl24g_pva_bag.npy ] || run q28g_ctl.log MODE=val ARMS=g VAL_DAY=4 VAL_DIR=data/spec VAL_PRE=wctl24_ \
  TAG=wctl24 N_THREADS=$NT $PY box/peak.py $PY r6_q28_family.py || { say "JOB1 stopped: q28 control"; exit 1; }
[ -f data/pt2wq30x24g_pva_bag.npy ] || run q28g_q30.log MODE=val ARMS=g VAL_DAY=4 VAL_DIR=data/spec VAL_PRE=wq30_24_ \
  TAG=wq30x24 NSTAR_FROM=data/r6_wctl24_nstar.json NSTAR_MULT=$MULT NMAX=$NMAX_A REF_PRE=data/pt2wctl24g \
  N_THREADS=$NT $PY box/peak.py $PY r6_q28_family.py || { say "JOB1 stopped: q28 arm"; exit 1; }
grep -h "HELD-OUT\|VAL \[g\]\|fixed rounds" "$O/q28g_ctl.log" "$O/q28g_q30.log"

# 4. pool-aligned va files + checks
$PY box/wasabi_align.py align wasabi_tsfx24g_ctl data/pt2wctl24g_pva_bag.npy data/pt2wctl24g_Rva.npy \
  data/pt2wctl24g_yva.npy "$O" > "$O/align.log" 2>&1
$PY box/wasabi_align.py align wasabi_tsfx24g_q30 data/pt2wq30x24g_pva_bag.npy data/pt2wq30x24g_Rva.npy \
  data/pt2wq30x24g_yva.npy "$O" >> "$O/align.log" 2>&1
$PY box/wasabi_align.py compare data/pt2wq30x24g_pva_bag.npy data/pt2wctl24g_pva_bag.npy data/pt2wctl24g_Rva.npy \
  data/pt2wctl24g_yva.npy 4 >> "$O/align.log" 2>&1
cat "$O/align.log"
cp data/r6_wctl24_nstar.json data/r6_wq30x24_nstar.json "$O/" 2>/dev/null
say "JOB1 done: upload $O/va_wasabi_tsfx24g_ctl.npy $O/va_wasabi_tsfx24g_q30.npy $O/wasabi_Rva.npy $O/*.log $O/*.json"
