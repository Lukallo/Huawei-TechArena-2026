#!/usr/bin/env bash
# box4 GRID B (Marsellus 01:47): magpie's f24 posterior (tools/loop/mg_r101_f24pp.py @ loop-magpie, copied to box/work/mg_tools) at
# BUA {0.1 .. 0.4} x evidence BUZ {ev, clk} x IS SEED {0, 1}; one run first builds the joint-MAP b14 cache, the rest copy it and run in parallel.
#   nohup bash box/drivers/box4_gridB.sh > box/logs/box4_gridB.log 2>&1 &
set -e; cd "$(dirname "$0")/../.."; . .venv/bin/activate
W=box/work/gridB; POOL=$PWD/adx/pool_rg/pool_r6_rg.npz; VS=$PWD/box/work/k24/sphfit_c1737676800_k24_lw.npy
export DATA_DIR=data POOL VSTART=$VS ARMS=f24 BETA=14
run() { bua=$1; z=$2; s=$3; d=$W/bua${bua}_${z}_s$s; mkdir -p $d; [ -f $W/joint_b14.npz ] && cp -n $W/joint_b14.npz $d/
  OUTD=$d BUA=$bua BUZ=$z SEED=$s NT=${4:-6} python -u box/work/mg_tools/mg_r101_f24pp.py > $d/log.txt 2>&1; echo "done bua $bua $z s$s $(date -u +%T)"; }
echo "=== gridB start $(date -u '+%F %T') UTC"
[ -f $W/joint_b14.npz ] || { run 0.3 ev 0 32; cp $W/bua0.3_ev_s0/joint_b14.npz $W/joint_b14.npz; }
for bua in 0.1 0.15 0.2 0.25 0.3 0.4; do for z in ev clk; do for s in 0 1; do
  [ "$bua$z$s" = "0.3ev0" ] && continue; run $bua $z $s 6 &
done; done; done; wait
ls $W/*/r101_f24_* | head -30
echo "=== gridB done $(date -u '+%F %T') UTC"
