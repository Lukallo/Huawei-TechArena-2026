#!/usr/bin/env bash
# Waits for run_sf.sh to finish, then K28 (seed 3) and a second bag seed for K20/K24 (PIPE_SEED=5).
while ps -ef | grep -q "[r]un_sf.sh"; do sleep 120; done
KS=28 bash run_sf2.sh
KS="20 24" PS=5 bash run_sf2.sh
echo CHAIN_DONE $(date +%H:%M)
