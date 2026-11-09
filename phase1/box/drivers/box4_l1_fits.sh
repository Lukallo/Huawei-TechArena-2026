#!/bin/bash
# box4 L1 fits, chained after box4_l1_cache.sh: per leg (4 / 6 / 7 in parallel) the L1 arm + control (box4_l1_bag.py), the L1-noU
# arm + control (DROPU=1), and the L1-D student (box4_l1d_distill.py); then upload every scored column + row file to box-results-3,
# re-download md5-verify, and write box/work/l1/L1_FILES.tsv. Unattended (lean mode).
cd /home/dcvetkovic/work/perftest/Huawei-TechArena-2026; . .venv/bin/activate
until grep -q L1_CACHES_DONE box/logs/box4_l1_cache.log; do sleep 30; done
for L in 4 6 7; do grep -qh "train matrix" box/work/l1/tw$L/cache.log || { echo "leg $L cache FAILED"; exit 1; }; done
leg() { L=$1
  N_THREADS=16 LEG=$L python box/box4_l1_bag.py > box/logs/l1_bag$L.log 2>&1 &&
  DROPU=1 N_THREADS=16 LEG=$L python box/box4_l1_bag.py > box/logs/l1_bagnou$L.log 2>&1 &&
  N_THREADS=16 LEG=$L python box/box4_l1d_distill.py > box/logs/l1d$L.log 2>&1; echo "$(date -u +%T) leg $L fits rc $?"; }
leg 4 & leg 6 & leg 7 & wait
U=box/work/l1/up; mkdir -p $U; : > box/work/l1/L1_FILES.tsv
for L in 4 6 7; do T=$([ $L = 4 ] && echo va || ([ $L = 6 ] && echo d6 || echo ev)); W=box/work/l1/tw$L
  for f in l1_arm l1_ctl l1nou_arm l1nou_ctl l1d l1_R; do s=$W/${f}_$T.npy; [ $f = l1d ] && s=$W/l1d_$T.npy; [ $f = l1_R ] && s=$W/l1_R$T.npy
    [ -s $s ] || { echo "missing $s"; continue; }; n=box4_${f}_$T.npy; [ $f = l1_R ] && n=box4_l1_R$T.npy; cp $s $U/$n
    python box/ghrel.py upload box-results-3 $U/$n > /dev/null && printf "%s\t%s\n" $n $(md5sum $U/$n | cut -c1-8) >> box/work/l1/L1_FILES.tsv; done; done
D=$(mktemp -d); (cd $D && for n in $(cut -f1 /home/dcvetkovic/work/perftest/Huawei-TechArena-2026/box/work/l1/L1_FILES.tsv); do
  python /home/dcvetkovic/work/perftest/Huawei-TechArena-2026/box/ghrel.py download box-results-3 $n > /dev/null; done; md5sum *.npy | cut -c1-8,34-) > box/work/l1/L1_DL.txt; rm -rf $D
echo L1_FITS_DONE $(date -u +%T)
