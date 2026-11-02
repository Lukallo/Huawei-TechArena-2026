#!/usr/bin/env bash
# box5: G6 production families for box2's combo (box3 17:35 UTC request): box3_famx.py = family.py + G6 extra columns.
#   nohup bash box/drivers/box5_g6fam.sh LINEAGE SEEDS > box/logs/box5_g6fam_LINEAGE.log 2>&1 &
#   (k24 "3,4", k16 "1,2", k20 "1,2")
# Steps: wait for G6 extras -> val -> gate (vs pool + kept) -> final -> upload box5_<L>g6_{va,Rva,ev,Rev}.npy to box-results.
# Markers: box/work/LINEAGE/fam_box5_<L>g6_{VAL_DONE,GATED,FINAL_DONE}, box/work/LINEAGE/box5_<L>g6_UPLOADED
set -e; cd "$(dirname "$0")/../.."; . .venv/bin/activate
L=$1; SEEDS=$2; D=box/work/$L; N=box5_${L}g6
if [ "$L" = k24 ]; then X=box/work/box5_g6x; else X=$D/box5_g6x; fi
export OMP_NUM_THREADS=24 OPENBLAS_NUM_THREADS=24 MKL_NUM_THREADS=24 BOX_SLOTS=6
echo "=== $N seeds $SEEDS start $(date '+%F %T')"
until [ -f ${X}_val.npz.done ]; do sleep 60; done
[ -f $D/fam_${N}_VAL_DONE ] || python box/drivers/box5_rss.py env FEXTRA=${X}_val.npz MODE=val DIR=$D NAME=$N SEEDS=$SEEDS \
    N_THREADS=24 python box/box3_famx.py > $D/fam_${N}_val.log 2>&1
grep -E "FEXTRA|VAL |box5_rss" $D/fam_${N}_val.log
[ -s $D/fam_${N}_GATED ] || python box/gate.py gate --name $N --val $D/fam_${N}_pva_bag.npy --val-rows $D/fam_${N}_Rva.npy > $D/fam_${N}_GATED 2>&1
cat $D/fam_${N}_GATED
until [ -f ${X}_final.npz.done ]; do sleep 60; done
[ -f $D/fam_${N}_FINAL_DONE ] || python box/drivers/box5_rss.py env FEXTRA=${X}_final.npz MODE=final DIR=$D NAME=$N SEEDS=$SEEDS \
    N_THREADS=24 python box/box3_famx.py > $D/fam_${N}_final.log 2>&1
tail -n 2 $D/fam_${N}_final.log
U=box/work/box5_upload; mkdir -p $U
cp $D/fam_${N}_pva_bag.npy $U/${N}_va.npy; cp $D/fam_${N}_Rva.npy $U/${N}_Rva.npy
cp $D/l1/fam_${N}_ev.npy $U/${N}_ev.npy; cp $D/final_Rev.npy $U/${N}_Rev.npy
for f in va Rva ev Rev; do python box/ghrel.py upload box-results $U/${N}_$f.npy; done
touch $D/${N}_UPLOADED; echo "=== $N done $(date '+%F %T')"
