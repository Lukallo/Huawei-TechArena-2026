#!/bin/bash
# box4 L1 fits, v2 (replaces box4_l1_fits.sh's serial chain after its bash parents were stopped at 18:1x; the 3 arm+ctl bag processes it
# started keep running and save l1_{arm,ctl}_*): L1-noU arm + ctl (DROPU=1) and the L1-D student start NOW for all legs in parallel,
# then (after every file exists) upload + re-download md5-verify + box/work/l1/L1_FILES.tsv. Same scripts and settings as registered.
cd /home/dcvetkovic/work/perftest/Huawei-TechArena-2026; . .venv/bin/activate
for L in 4 6 7; do
  DROPU=1 N_THREADS=10 LEG=$L python box/box4_l1_bag.py > box/logs/l1_bagnou$L.log 2>&1 &
  N_THREADS=8 LEG=$L python box/box4_l1d_distill.py > box/logs/l1d$L.log 2>&1 &
done; wait
tg() { [ $1 = 4 ] && echo va || ([ $1 = 6 ] && echo d6 || echo ev); }
for L in 4 6 7; do T=$(tg $L); until [ -s box/work/l1/tw$L/l1_ctl_$T.npy ]; do sleep 30; done; done
U=box/work/l1/up; mkdir -p $U; : > box/work/l1/L1_FILES.tsv
for L in 4 6 7; do T=$(tg $L); W=box/work/l1/tw$L
  for s in $W/l1_arm_$T.npy $W/l1_ctl_$T.npy $W/l1nou_arm_$T.npy $W/l1nou_ctl_$T.npy $W/l1d_$T.npy $W/l1_R$T.npy; do
    [ -s $s ] || { echo "missing $s"; continue; }; n=box4_$(basename $s); cp $s $U/$n
    python box/ghrel.py upload box-results-3 $U/$n > /dev/null && printf "%s\t%s\n" $n $(md5sum $U/$n | cut -c1-8) >> box/work/l1/L1_FILES.tsv; done; done
D=$(mktemp -d); (cd $D && for n in $(cut -f1 /home/dcvetkovic/work/perftest/Huawei-TechArena-2026/box/work/l1/L1_FILES.tsv); do
  python /home/dcvetkovic/work/perftest/Huawei-TechArena-2026/box/ghrel.py download box-results-3 $n > /dev/null; done; md5sum *.npy | cut -c1-8,34-) > box/work/l1/L1_DL.txt; rm -rf $D
echo L1_FITS_DONE $(date -u +%T)
