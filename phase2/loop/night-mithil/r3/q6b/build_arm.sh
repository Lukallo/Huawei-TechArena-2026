#!/usr/bin/env bash
# build_arm.sh NAME CODEDIR OBJECTIVE(binary|lambdarank) WORKDIR: build zip from r2in, unzip model to build/zip_NAME
set -u
Q=/home/user/ta/night-mithil/phase2/loop/night-mithil/r3/q6b; NAME=$1; CODE=$2; OBJ=$3
export VENUE_WORK=$Q/$4 N_THREADS=2 OMP_NUM_THREADS=2
[ "$OBJ" != binary ] && export VENUE_GBDT_OBJECTIVE=$OBJ
mkdir -p $Q/build
T0=$(date +%s)
bash $Q/$CODE/venue/solution/build_zip.sh /home/user/ta/data/r2in --out $Q/build/$NAME.zip > $Q/build/$NAME.build.log 2>&1 || { echo BUILD FAILED $NAME; exit 1; }
echo "build $NAME done in $(( $(date +%s) - T0 ))s"
