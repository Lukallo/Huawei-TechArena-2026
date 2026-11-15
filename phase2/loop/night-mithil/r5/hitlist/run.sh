#!/usr/bin/env bash
# run.sh TAG LISTJSON : C152 config with alt_hits=LIST on build/orig.zip (#152 9f94d04 build on r2in) -> offers/TAG.csv
set -u; H=/home/user/ta/night-mithil/phase2/loop/night-mithil/r5/hitlist; TAG=$1; L=$(cat $2)
export N_THREADS=2 OMP_NUM_THREADS=2
CFG="{\"reoffer_recent\": 2, \"tie_decay\": 0, \"warm_rule\": \"missdecay\", \"new_user_item\": \"prev_round\", \"warm_early_h\": 36, \"alt_hits\": $L}"
python $H/tools/zip_with_config.py $H/build/orig.zip $H/build/$TAG.zip "$CFG"
ST=$H/build/stage_$TAG; rm -rf $ST; mkdir -p $ST; (cd $ST && unzip -q ../$TAG.zip)
python $H/tools/run_predict.py $ST /home/user/ta/data/r2in $H/offers/$TAG.csv > $H/build/run_$TAG.log 2>&1
rm -rf $ST; echo "== $TAG"; grep -oE "alt_hits rows [0-9]+|wall [0-9.]+|Traceback.*" $H/build/run_$TAG.log | tr '\n' ' '; echo
