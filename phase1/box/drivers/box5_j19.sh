#!/usr/bin/env bash
# J19 (box5): learner swaps on the K24 exposure frame (box/box5_learner.py), val arms in parallel, then gate each.
#   nohup bash box/drivers/box5_j19.sh > box/logs/box5_j19.log 2>&1 &
# Arms: box5_k24g (LEARNER=lgb control), box5_k24lin01/1/10 (linear_tree, linear_lambda 0.1/1/10), box5_k24cat (CatBoost).
# Done markers: box/work/k24/fam_<arm>_VAL_DONE; gate output box/work/k24/fam_<arm>_GATED; box/work/k24/BOX5_J19_VAL_DONE
set -e
cd "$(dirname "$0")/../.."
D=box/work/k24; . .venv/bin/activate
until [ -f $D/VAL_CACHE_DONE ]; do sleep 60; done
echo "=== J19 val cache found $(date '+%F %T')"
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 BOX_SLOTS=6
[ -f $D/expo_val.npz ] || flock $D/.expo_val.lock env MODE=val DIR=$D NAME=expo EXPO_ONLY=1 python box/family.py >> $D/expo_val.log 2>&1
echo "=== exposure cache done $(date '+%F %T')"
arm() {  # NAME "KNOBS"
  [ -f $D/fam_$1_VAL_DONE ] || python box/drivers/box5_rss.py env $2 MODE=val DIR=$D NAME=$1 N_THREADS=16 \
      python box/box5_learner.py > $D/fam_$1_val.log 2>&1
  grep -E "VAL |box5_rss" $D/fam_$1_val.log || true
  python box/gate.py gate --name $1 --val $D/fam_$1_pva_bag.npy --val-rows $D/fam_$1_Rva.npy > $D/fam_$1_GATED 2>&1
  echo "--- $1 gated $(date +%T)"; cat $D/fam_$1_GATED
}
arm box5_k24g "LEARNER=lgb" & p1=$!
arm box5_k24lin1 "LEARNER=lin LINLAM=1" & p2=$!
arm box5_k24lin01 "LEARNER=lin LINLAM=0.1" & p3=$!
arm box5_k24lin10 "LEARNER=lin LINLAM=10" & p4=$!
arm box5_k24cat "LEARNER=cat" & p5=$!
wait $p1 $p2 $p3 $p4 $p5 || true
touch $D/BOX5_J19_VAL_DONE; echo "=== J19 val arms done $(date '+%F %T')"
