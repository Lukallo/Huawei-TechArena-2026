#!/bin/sh
V=$1
for m in va d6 ev; do for s in 0 1 2 3 4 5 6 7; do
  f=/home/user/work/jout/jclraw_b12_bua0.45$( [ $s -gt 0 ] && echo _s$s )$( [ $V != b14 ] && echo _$V )_roc_$m.npy
  [ -f $f ] || MODE=$m BETA=12 BUA=0.45 VSRC=$V CENTER=rocchio SEED=$s NT=2 python3 jules_cl.py 2>&1 | tail -1
done; done
echo ARM_DONE $V
