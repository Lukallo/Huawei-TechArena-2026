#!/usr/bin/env bash
# osprey R61(b): cold-user upweighting in the K24 G6 GBDT family (box/osprey_famcold.py), control and arms on the same cache + seeds.
cd "$(dirname "$0")/../.."; . .venv/bin/activate; L=box/logs; G=box/work/osp_r10/g6x_val.npz; D=box/work/k24
run() { nm=$1; shift; [ -f $D/fam_${nm}_VAL_DONE ] || env "$@" FEXTRA=$G MODE=val DIR=$D NAME=$nm SEEDS=1,2 N_THREADS=20 python box/drivers/box6_peak.py python box/osprey_famcold.py > $L/$nm.log 2>&1; tail -n 1 $L/$nm.log; }
run osp_cold_ctl & run osp_coldw3 ROWSEL=coldw COLD_W=3 & run osp_coldw8 ROWSEL=coldw COLD_W=8 & wait
for a in osp_coldw3 osp_coldw8; do echo "== $a vs ctl"; python box/box5_r58_eval.py $D/fam_osp_cold_ctl_pva_bag.npy $D/fam_osp_cold_ctl_Rva.npy $D/fam_${a}_pva_bag.npy $D/fam_${a}_Rva.npy ../box6_dl/box2_combo13_va.npy 2>&1 | tail -n 12; done
echo R61B_DONE
