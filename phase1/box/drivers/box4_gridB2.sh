#!/usr/bin/env bash
# box4 GRID B2: f24 posterior (magpie's mg_r101_f24pp.py) with evidence = all (shipped), BUA {0.25, 0.3} x KS (IS proposal concentration
# scale) {0.35, 0.7, 1.4} x K (IS samples) {96, 384} x SEED 0-4; per config the 5 seeds are averaged (IS noise ~±0.00001), then gated as a SWAP
# for fm_f24 on P5 (select {0,1} / confirm {2,3}).   nohup bash box/drivers/box4_gridB2.sh > box/logs/box4_gridB2.log 2>&1 &
set -e; cd "$(dirname "$0")/../.."; . .venv/bin/activate
W=box/work/gridB2; mkdir -p $W; export DATA_DIR=data POOL=$PWD/adx/pool_rg/pool_r6_rg.npz VSTART=$PWD/box/work/k24/sphfit_c1737676800_k24_lw.npy ARMS=f24 BETA=14 BUZ=all
run() { bua=$1; ks=$2; k=$3; s=$4; d=$W/b${bua}_ks${ks}_k${k}_s$s; mkdir -p $d; cp -n box/work/gridB/joint_b14.npz $d/
  OUTD=$d BUA=$bua KS=$ks K=$k SEED=$s NT=4 python -u box/work/mg_tools/mg_r101_f24pp.py > $d/log.txt 2>&1; }
echo "=== gridB2 start $(date -u '+%F %T') UTC"
n=0; for bua in 0.25 0.3; do for ks in 0.35 0.7 1.4; do for k in 96 384; do for s in 0 1 2 3 4; do
  run $bua $ks $k $s & n=$((n + 1)); [ $((n % 22)) -eq 0 ] && wait
done; done; done; done; wait
python - <<'PY'
import glob, numpy as np, os
W = 'box/work/gridB2'; cfg = {}
for f in glob.glob(f'{W}/*/r101_f24_*_va.npy'):
    c = os.path.basename(os.path.dirname(f)).rsplit('_s', 1)[0]; cfg.setdefault(c, []).append(np.load(f).astype(np.float64))
for c, L in sorted(cfg.items()):
    m = np.mean(L, 0); m = (m - m.mean()) / m.std(); np.save(f'{W}/avg_{c}_va.npy', m.astype(np.float32))
    print(c, 'seeds', len(L), 'min seed corr', round(min(np.corrcoef(a, b)[0, 1] for i, a in enumerate(L) for b in L[i + 1:]), 4))
PY
F=""; for f in $W/avg_*_va.npy; do t=$(basename $f _va.npy); F="$F,$t:$PWD/$f"; done; F=${F#,}
echo $F | tr ',' '\n' | split -l 3 - $W/chunk_; for c in $W/chunk_*; do BASE=P5 FILES=$(paste -sd, $c) python -u box/box4_r146_swap.py 2>&1 | grep SWAP & done; wait; rm -f $W/chunk_*
echo "=== gridB2 done $(date -u '+%F %T') UTC"
