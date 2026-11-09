#!/usr/bin/env bash
# P11c (Marsellus 16:55, tyler 16:51 / raymond 16:54): P5 + only the P9 components with eval info, multipliers on P9's shipped g:
# L1 x{1.0,1.2} x cdm x{1.0,1.5} (+ centre L1 x1.1, cdm x1.25 for oldboy's independent rebuild), anti10 x0.8, i_limp x i_ctr x0.45,
# NO gA5, NO t_b14_max; f24 kept (NOSWAP, g_swap 0.07). Exact (unrounded) g's, built through build_ratkoV95.py.
set -e; cd "$(dirname "$0")/../.."; . .venv/bin/activate; mkdir -p box/work/autob/p11c
for arm in L10_c10:1.0:1.0 L10_c15:1.0:1.5 L12_c10:1.2:1.0 L12_c15:1.2:1.5 L11_c125:1.1:1.25; do
  IFS=: read tag fl fc <<< "$arm"
  G=$(python3 -c "import json; print(json.dumps({'swap': 0.07, 'L1': 0.4 * $fl, 'cdm': -0.0125 * $fc, 'anti10': 0.01875 * 0.8, 'gF_limpctrW': 0.01625 * 0.45}))")
  echo "$tag $G"; rm -rf box/work/autob/P11c_$tag
  VARIANT=P11c_$tag NOSWAP=1 G="$G" OUT=box/work/autob/p11c/box2_PROBE_P11c_$tag.csv python box/work/autob/build_ratkoV95.py > box/logs/p11c_$tag.log 2>&1 &
done
wait
for arm in L10_c10 L10_c15 L12_c10 L12_c15 L11_c125; do echo "P11c_$arm $(md5sum box/work/autob/p11c/box2_PROBE_P11c_$arm.csv | cut -c1-32) $(grep -o 'in-sample val AUC [0-9.]*' box/logs/p11c_$arm.log)"; done
