#!/usr/bin/env bash
# run_arm.sh NAME: predict on r2in from stage_NAME (with passive hook copy) -> offers_NAME.csv
set -u
Q=/home/user/ta/night-mithil/phase2/loop/night-mithil/r2/q6; NAME=$1
export N_THREADS=2 OMP_NUM_THREADS=2 Q6_HOOK_OUT=$Q/build/hook_$NAME.json
ST=$Q/build/stage_$NAME
[ "${HOOK:-1}" = 1 ] && cp $Q/_test_hook.py $ST/ || rm -f $ST/_test_hook.py
python /home/user/ta/night-mithil/phase2/loop/night-mithil/r0/analyst/run_predict.py $ST /home/user/ta/data/r2in $Q/offers_$NAME.csv > $Q/build/run_$NAME.log 2>&1
rm -f $ST/_test_hook.py
grep -E "rows |done:|reoffer precompute|r3 rules|TEST HOOK|wall" $Q/build/run_$NAME.log
