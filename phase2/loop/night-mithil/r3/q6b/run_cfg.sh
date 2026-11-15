#!/usr/bin/env bash
# run_cfg.sh BUILDNAME TAG 'JSON_EXTRA': config zip, stage, predict on r2in with passive hook -> offers/TAG.csv
set -u
Q=/home/user/ta/night-mithil/phase2/loop/night-mithil/r3/q6b; B=$1; TAG=$2; CFG=$3
export N_THREADS=2 OMP_NUM_THREADS=2 Q6_HOOK_OUT=$Q/build/hook_$TAG.json
mkdir -p $Q/offers
python $Q/code/phase2/r3prep/zip_with_config.py $Q/build/$B.zip $Q/build/$TAG.zip "$CFG"
ST=$Q/build/stage_$TAG; rm -rf $ST; mkdir -p $ST; (cd $ST && unzip -q ../$TAG.zip)
cp $Q/_test_hook.py $ST/
python /home/user/ta/night-mithil/phase2/loop/night-mithil/r0/analyst/run_predict.py $ST /home/user/ta/data/r2in $Q/offers/$TAG.csv > $Q/build/run_$TAG.log 2>&1
rm -f $ST/_test_hook.py
echo "== $TAG"; grep -E "r3 rules|alt_hits|TEST HOOK|wall|Traceback|Error" $Q/build/run_$TAG.log | tail -5
