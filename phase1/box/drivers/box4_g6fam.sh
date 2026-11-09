#!/usr/bin/env bash
# box4: G6 production family on box4's K24 caches for box2's combo (box3 17:35 UTC request; box5_g6fam.sh adapted:
# box4 gate wrapper vs box4's copy of the live kept set, box4_peak.py for RAM). SEEDS 5,6 (box3 used 1,2; box5 runs 3,4 on K24).
#   nohup bash box/drivers/box4_g6fam.sh k24 5,6 > box/logs/box4_g6fam_k24.log 2>&1 &
# Markers: box/work/L/fam_box4_<L>g6_{VAL_DONE,GATED,FINAL_DONE}, box/work/L/box4_<L>g6_UPLOADED
set -e; cd "$(dirname "$0")/../.."; . .venv/bin/activate
L=$1; SEEDS=$2; D=box/work/$L; N=box4_${L}g6; X=box/work/box4_g6x
export OMP_NUM_THREADS=24 OPENBLAS_NUM_THREADS=24 MKL_NUM_THREADS=24
echo "=== $N seeds $SEEDS start $(date '+%F %T')"
[ -f $D/fam_${N}_VAL_DONE ] || python box/drivers/box4_peak.py env FEXTRA=${X}_val.npz MODE=val DIR=$D NAME=$N SEEDS=$SEEDS \
    N_THREADS=24 python box/box3_famx.py > $D/fam_${N}_val.log 2>&1
grep -E "FEXTRA|VAL |Maximum resident" $D/fam_${N}_val.log
[ -s $D/fam_${N}_GATED ] || bash box/drivers/box4_gate.sh box4_kept/kept_live8.json gate --name $N \
    --val $PWD/$D/fam_${N}_pva_bag.npy --val-rows $PWD/$D/fam_${N}_Rva.npy > $D/fam_${N}_GATED 2>&1
grep -E "^GATE|house|standalone|Spearman" $D/fam_${N}_GATED
[ -f $D/fam_${N}_FINAL_DONE ] || python box/drivers/box4_peak.py env FEXTRA=${X}_final.npz MODE=final DIR=$D NAME=$N SEEDS=$SEEDS \
    N_THREADS=24 python box/box3_famx.py > $D/fam_${N}_final.log 2>&1
tail -n 4 $D/fam_${N}_final.log
U=box/work/box4_upload; mkdir -p $U
cp $D/fam_${N}_pva_bag.npy $U/${N}_va.npy; cp $D/fam_${N}_Rva.npy $U/${N}_Rva.npy
cp $D/l1/fam_${N}_ev.npy $U/${N}_ev.npy; cp $D/final_Rev.npy $U/${N}_Rev.npy
for f in va Rva ev Rev; do python box/ghrel.py upload box-results $U/${N}_$f.npy; done
touch $D/${N}_UPLOADED; echo "=== $N done $(date '+%F %T')"
