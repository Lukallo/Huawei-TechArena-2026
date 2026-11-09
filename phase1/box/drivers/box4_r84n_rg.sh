#!/usr/bin/env bash
# box4 (Marsellus 20:56): independent rg LightGBM check on the round-6 val frame variants rgxg6cv_ (329 cols) and rgxg6r9192v_
# (339 cols): box/box4_rg_lgb.py (= box3_r93_rg.py, ARM=repro: rg_params.json T.PARAMS, 1200 rounds), seeds 0-3, pool-order val,
# pretest over combo13s.   nohup bash box/drivers/box4_r84n_rg.sh > box/logs/box4_r84n_rg.log 2>&1 &
set -e; cd "$(dirname "$0")/../.."; . .venv/bin/activate
W=box/work/rg6; mkdir -p $W
NAMES="train_1737417600_day_1737676800 train_1737417600_first_1737676800 train_1737504000_day_1737676800 train_1737504000_first_1737676800 train_1737590400_day_1737676800 train_1737590400_first_1737676800 score_1737676800_val_0"
for V in rgxg6cv rgxg6r9192v; do
  for n in $NAMES; do f=${V}_$n.parquet
    until [ -s $W/$f ]; do (cd $W && python ../../ghrel.py download box-results $f >/dev/null 2>&1) || sleep 60; done
  done; echo "$V: 7 frames $(date -u +%T)"
done
run() { V=$1; ARM=repro SEEDS=0,1,2,3 PARAMS_JSON=box/rg_params.json FRAMES=$W PFX=${V}_ OUT=box/work/box4_rg TAG=${V}_ NT=45 \
  python box/drivers/box4_peak.py python -u box/box4_rg_lgb.py val > box/logs/box4_rg_$V.log 2>&1; }
run rgxg6cv & a=$!; run rgxg6r9192v & b=$!; wait $a; wait $b
for V in rgxg6cv rgxg6r9192v; do echo "== $V"; grep -E "train \(|seed .: 1200|frame val AUC|VAL r93|Maximum" box/logs/box4_rg_$V.log | cut -c1-170
  python box/pretest.py --name box4_${V}_lgb4 --val $PWD/box/work/box4_rg/${V}_r93repro_va.npy --base $PWD/box/work/combo13s/combo13s_va.npy 2>&1 | tail -n 2 | cut -c1-220; done
echo "=== done $(date -u '+%F %T') UTC"
