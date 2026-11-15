#!/usr/bin/env bash
# build_arm.sh NAME OBJECTIVE(binary|lambdarank): build zip from r2in with my code copy, add r3 config, unzip to stage
set -u
Q=/home/user/ta/night-mithil/phase2/loop/night-mithil/r2/q6; NAME=$1; OBJ=$2
export VENUE_WORK=$Q/vw N_THREADS=2
[ "$OBJ" != binary ] && export VENUE_GBDT_OBJECTIVE=$OBJ
mkdir -p $Q/build
T0=$(date +%s)
bash $Q/code/venue/solution/build_zip.sh /home/user/ta/data/r2in --out $Q/build/$NAME.zip > $Q/build/$NAME.build.log 2>&1 || { echo BUILD FAILED; exit 1; }
python $Q/code/phase2/r3prep/zip_with_config.py $Q/build/$NAME.zip $Q/build/${NAME}_r3cfg.zip '{"reoffer_recent": 2, "tie_decay": 0, "warm_rule": "missdecay", "new_user_item": "prev_round"}'
rm -rf $Q/build/stage_$NAME; mkdir -p $Q/build/stage_$NAME; (cd $Q/build/stage_$NAME && unzip -q ../${NAME}_r3cfg.zip)
echo "build $NAME done in $(( $(date +%s) - T0 ))s"
touch $Q/build/$NAME.BUILD_DONE
