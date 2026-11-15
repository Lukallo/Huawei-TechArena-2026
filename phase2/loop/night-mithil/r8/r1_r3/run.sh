#!/usr/bin/env bash
cd "$(dirname "$0")"
for c in "A 0" "B 0" "A 1" "B 1" "A 0 --control" "B 0 --control"; do
  set -- $c; o="run_$1_s$2${3:+_ctl}.out"
  python /home/user/ta/r3check/mt.py python r1.py $c > "$o" 2>&1
done
touch RUN_DONE
