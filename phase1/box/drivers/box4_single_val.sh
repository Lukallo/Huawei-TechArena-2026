#!/bin/bash
# box4 SINGLE val read (spec box/single/SINGLE_SPEC.md, tyler): K24 tower (box/work/k24 v_, box4 mx_g6 expo), seed 0.
# FULL = SG TB IB OC SEGX LAGCAP=48; ablations = each term alone; CONTROL = flags off (byte-identical to the shipped seed-0 file, c2c22381).
cd /home/dcvetkovic/work/perftest/Huawei-TechArena-2026; . .venv/bin/activate
B=box/work/single/b1; W=box/work/box4
IN="SEG_TR=$B/single_v_tr_seg.npy SEG_TE=$B/single_v_va_seg.npy GRP_TR=$B/single_v_tr_grp.npy GRP_TE=$B/single_v_va_grp.npy EHC_TR=$B/single_v_tr_ehc2.npy EHC_TE=$B/single_v_va_ehc2.npy R_TR=$B/single_v_Rtr.npy R_TE=$B/single_v_Rva.npy"
BASE="LOSS=mnl SEED=0 DATA_DIR=box/work/k24 CACHE_PRE=v_ EXPO_TR=$W/mx_g6_tr.npy EXPO_VA=$W/mx_g6_va.npy $IN"
run() { tag=$1; th=$2; shift 2; env $BASE N_THREADS=$th TAG=$tag "$@" python box/single/single_net.py val > box/logs/single_v_$tag.log 2>&1 & }
run sg_full 24 SG=1 TB=1 IB=1 OC=1 SEGX=1 LAGCAP=48
run sg_SG 12 SG=1; run sg_TB 12 TB=1; run sg_IB 12 IB=1; run sg_OC 12 OC=1; run sg_SEGX 12 SEGX=1; run sg_LAG 12 LAGCAP=48
wait; echo SINGLE_VAL_DONE $(date -u +%T)
