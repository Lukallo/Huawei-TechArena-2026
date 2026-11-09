#!/usr/bin/env bash
# osprey R62: training-block recency on the K24 G6 family (box/osprey_famcold.py ROWSEL=blkw / dropold), ctl = R61b's osp_cold_ctl (same cache, seeds).
cd "$(dirname "$0")/../.."; . .venv/bin/activate; L=box/logs; G=box/work/osp_r10/g6x_val.npz; D=box/work/k24
run() { nm=$1; shift; [ -f $D/fam_${nm}_VAL_DONE ] || env "$@" FEXTRA=$G MODE=val DIR=$D NAME=$nm SEEDS=1,2 N_THREADS=24 python box/drivers/box6_peak.py python box/osprey_famcold.py > $L/$nm.log 2>&1; grep -hE "blkw:|dropold:" $L/$nm.log; tail -n 1 $L/$nm.log; }
run osp_blkw15 ROWSEL=blkw BLK_GEO=1.5 & run osp_dropold ROWSEL=dropold & wait
for a in osp_blkw15 osp_dropold; do echo "== $a vs ctl"; python box/box5_r58_eval.py $D/fam_osp_cold_ctl_pva_bag.npy $D/fam_osp_cold_ctl_Rva.npy $D/fam_${a}_pva_bag.npy $D/fam_${a}_Rva.npy ../box6_dl/box2_combo13_va.npy 2>&1 | grep -vE "h_len (0|1-4) "; done
echo R62_DONE
