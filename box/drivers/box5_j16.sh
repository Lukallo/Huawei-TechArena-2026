#!/usr/bin/env bash
# J16 (box5): ShushantaTUD train_lgbm_mf_history.py @c5cc0a2 via box/box5_shush.py, their defaults, 40 threads.
#   bash box/drivers/box5_j16.sh final|val
#   -> box/work/box5_j16/box5_shush_{ev,va}.csv + box5_shush_{ev,va}_feat.npz; done marker box/work/box5_j16/.done_<mode>
set -euo pipefail; cd "$(git rev-parse --show-toplevel)"
M=$1; W=box/work/box5_j16; mkdir -p $W
if [ "$M" = final ]; then TR=train.csv; EV=evaluation.csv; S=ev; else TR=data_v4/train.csv; EV=data_v4/evaluation.csv; S=va; fi
.venv/bin/python box/drivers/box5_rss.py .venv/bin/python box/box5_shush.py --train $TR --evaluation $EV \
  --out $W/box5_shush_$S.csv --model-out $W/box5_shush_$S.model.txt --feat-out $W/box5_shush_${S}_feat.npz --num-threads 40
touch $W/.done_$M
