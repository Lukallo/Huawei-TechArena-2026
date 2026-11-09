#!/usr/bin/env bash
# box2 combo with a fixed probit offset (OFF env, Nihal's F24): L33 bag-16 + offset, CSV + repro zip + exact rebuild check.
# usage: OFF=<va>:<ev>:<g> bash box/drivers/box2_combo_off.sh <tag> <kept.json> [upload]
cd "$(git rev-parse --show-toplevel)"; TAG=$1; K=$2; UP=${3:-}; L=box/logs/box2_${TAG}_build.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OFF
CSV=box2_a2_${TAG}.csv
PICK=bag .venv/bin/python -u box/box2_combo.py --kept-combo $K --out $CSV --nb 16 --jobs 60 > $L 2>&1 || { echo "EXIT combo" > box/logs/box2_$TAG.done; exit 1; }
BAG=16 bash box/box2_repro_zip.sh $TAG $K $CSV >> $L 2>&1 || { echo "EXIT zip" > box/logs/box2_$TAG.done; exit 1; }
grep -q "max |d| 0.0e+00" ../fm2/repro_$TAG/export.log || { echo "EXIT rebuild mismatch" > box/logs/box2_$TAG.done; exit 1; }
cp ../fm2/repro_$TAG/${TAG}_va.npy ../fm2/box2_${TAG}_va.npy
if [ "$UP" = upload ]; then
  python3 box/ghrel.py upload box-candidates $CSV >> $L 2>&1
  for f in ../fm2/box2_${TAG}_repro.zip ../fm2/box2_${TAG}_va.npy; do python3 box/ghrel.py upload box-results $f >> $L 2>&1; done
fi
echo "EXIT 0 $(md5sum $CSV | cut -c1-32)" > box/logs/box2_$TAG.done
