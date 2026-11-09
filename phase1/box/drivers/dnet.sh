#!/usr/bin/env bash
# Idea D: neural choice model, val then gate, final only on PASS.  nohup bash box/drivers/dnet.sh TAG "KNOBS" > box/logs/dnet_TAG.log 2>&1 &
cd "$(dirname "$0")/../.."; . .venv/bin/activate; TAG=$1; KN=${2:-}; O=box/work/dnet; mkdir -p $O
export OMP_NUM_THREADS=12
[ -f $O/fam_${TAG}_VAL_DONE ] || /usr/bin/time -v env $KN MODE=val OUT=$O TAG=$TAG N_THREADS=12 python box/dnet.py > $O/${TAG}_val.log 2>&1
grep -E "epoch|VAL|Maximum resident" $O/${TAG}_val.log
python box/gate.py gate --name $TAG --val $O/fam_${TAG}_pva_bag.npy --val-rows $O/fam_${TAG}_Rva.npy | tee $O/fam_${TAG}_GATED
if grep -q PASS $O/fam_${TAG}_GATED; then
  [ -f $O/fam_${TAG}_FINAL_DONE ] || env $KN MODE=final OUT=$O TAG=$TAG N_THREADS=12 python box/dnet.py > $O/${TAG}_final.log 2>&1
  tail -n 1 $O/${TAG}_final.log
fi
echo "=== $TAG done $(date '+%F %T')"
