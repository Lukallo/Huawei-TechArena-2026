#!/usr/bin/env bash
# Train + gate one family on a lineage dir, then (only if the gate passes) its final.
#   nohup bash box/drivers/run_fam.sh LINEAGE NAME "KNOB ENV" > box/logs/run_NAME.log 2>&1 &
# Waits for box/work/LINEAGE/VAL_CACHE_DONE (and FINAL_CACHE_DONE before the final).
# Done markers: box/work/LINEAGE/fam_NAME_VAL_DONE, fam_NAME_GATED (gate output), fam_NAME_FINAL_DONE.
set -e
cd "$(dirname "$0")/../.."
L=$1; NAME=$2; KNOBS=${3:-}; D=box/work/$L
. .venv/bin/activate
export OMP_NUM_THREADS=${NT:-12} OPENBLAS_NUM_THREADS=${NT:-12} MKL_NUM_THREADS=${NT:-12}
until [ -f $D/VAL_CACHE_DONE ]; do sleep 60; done
echo "=== $NAME on $L [$KNOBS] val $(date '+%F %T')"
# the shared exposure cache is built once per lineage dir and mode, under a lock
expo() { flock $D/.expo_$1.lock env MODE=$1 DIR=$D NAME=expo EXPO_ONLY=1 python box/family.py >> $D/expo_$1.log 2>&1; }
[ -f $D/fam_${NAME}_VAL_DONE ] || { expo val; /usr/bin/time -v env $KNOBS MODE=val DIR=$D NAME=$NAME N_THREADS=${NT:-12} \
    python box/family.py > $D/fam_${NAME}_val.log 2>&1; }
grep -E "VAL |Maximum resident" $D/fam_${NAME}_val.log
python box/gate.py gate --name $NAME --val $D/fam_${NAME}_pva_bag.npy --val-rows $D/fam_${NAME}_Rva.npy | tee $D/fam_${NAME}_GATED
if grep -q "PASS" $D/fam_${NAME}_GATED && [ "${NOFINAL:-0}" != 1 ]; then
  until [ -f $D/FINAL_CACHE_DONE ]; do sleep 60; done
  echo "=== $NAME final $(date '+%F %T')"
  [ -f $D/fam_${NAME}_FINAL_DONE ] || expo final
  [ -f $D/fam_${NAME}_FINAL_DONE ] || env $KNOBS MODE=final DIR=$D NAME=$NAME N_THREADS=${NT:-12} \
      python box/family.py > $D/fam_${NAME}_final.log 2>&1
  tail -1 $D/fam_${NAME}_final.log
fi
echo "=== $NAME done $(date '+%F %T')"
