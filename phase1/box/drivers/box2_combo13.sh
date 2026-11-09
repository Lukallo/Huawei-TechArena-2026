#!/usr/bin/env bash
# box2 combo13: waits for osprey's guarded 4-seed J26 eval, then builds + verifies + uploads (CSV to box-candidates, repro to box-results)
cd "$(git rev-parse --show-toplevel)"; C=/home/dcvetkovic/work/perftest/combo_in
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while true; do
  for f in box6_j26k24r18gs4_ev.npy box6_j26k24r18g_Rev.npy; do [ -f $C/$f ] || (cd $C && python3 ../Huawei-TechArena-2026/box/ghrel.py download box-results $f >/dev/null 2>&1); done
  [ -f $C/box6_j26k24r18gs4_ev.npy ] && [ -f $C/box6_j26k24r18g_Rev.npy ] && break; sleep 60
done
.venv/bin/python -c "
import numpy as np; e=np.load('$C/box6_j26k24r18gs4_ev.npy').ravel(); r=np.load('$C/box6_j26k24r18g_Rev.npy')
assert len(e)==len(r)==529390 and np.isfinite(e).all() and len(np.unique(r))==529390, (len(e),len(r))
print('gs4 ev OK')" > box/logs/box2_combo13_build.log 2>&1 || { echo "EXIT gs4 ev check failed" > box/logs/box2_combo13.done; exit 1; }
PICK=bag .venv/bin/python -u box/box2_combo.py --kept-combo box/work/box2_kept_combo13.json --out box2_a2_combo13.csv --nb 16 --jobs 60 >> box/logs/box2_combo13_build.log 2>&1 || { echo "EXIT combo" > box/logs/box2_combo13.done; exit 1; }
BAG=16 bash box/box2_repro_zip.sh combo13 box/work/box2_kept_combo13.json box2_a2_combo13.csv >> box/logs/box2_combo13_build.log 2>&1 || { echo "EXIT zip" > box/logs/box2_combo13.done; exit 1; }
grep -q "max |d| 0.0e+00" ../fm2/repro_combo13/export.log || { echo "EXIT rebuild mismatch" > box/logs/box2_combo13.done; exit 1; }
cp ../fm2/repro_combo13/combo13_va.npy ../fm2/box2_combo13_va.npy
python3 box/ghrel.py upload box-candidates box2_a2_combo13.csv >> box/logs/box2_combo13_build.log 2>&1
for f in ../fm2/box2_combo13_repro.zip ../fm2/box2_combo13_va.npy; do python3 box/ghrel.py upload box-results $f >> box/logs/box2_combo13_build.log 2>&1; done
echo "EXIT 0 $(md5sum box2_a2_combo13.csv | cut -c1-32)" > box/logs/box2_combo13.done
