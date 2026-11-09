#!/usr/bin/env bash
# VAL_DAY=4 MNL net on the lw K14 validation cache (s4lw_), for the team greedy blend. Waits for the overnight chain.
while ps -ef | grep -q "[r]un_after_sf.sh"; do sleep 120; done
[ -f data/s4lw_mnllw_va_seed0.npy ] || LOSS=mnl SEED=0 TAG=mnllw CACHE_PRE=s4lw_ N_THREADS=12 python slatenet.py val 2>&1 | tail -n 2
echo MNLLW_VAL_DONE $(date +%H:%M)
