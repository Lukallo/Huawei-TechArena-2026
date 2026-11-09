#!/usr/bin/env bash
# box2 R60 combo13s: combo13 with seed-bagged members (box5_r18j40dk16s4, box3_i2c_r18gb1_g6s4). Waits for all 8 files, builds
# kept json, honest nested + CSV (PICK=bag) + repro zip (BAG=16) + exact-rebuild check. NO upload (box2 checks the ship rule first).
cd "$(git rev-parse --show-toplevel)"; C=/home/dcvetkovic/work/perftest/combo_in
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
NEED="box4_mnlx_g6s23s4_va box4_mnlx_g6s23s4_Rva box4_mnlx_g6s23s4_ev box4_mnlx_g6s23s4_Rev box5_r18j40dk16s4_va box5_r18j40dk16s4_Rva box5_r18j40dk16s4_ev box5_r18j40dk16s4_Rev box3_i2c_r18gb1_g6s4_va box3_i2c_r18gb1_g6s4_Rva box3_i2c_r18gb1_g6s4_ev box3_i2c_r18gb1_g6s4_Rev"
while true; do
  miss=0; for f in $NEED; do [ -f $C/$f.npy ] || (cd $C && python3 ../Huawei-TechArena-2026/box/ghrel.py download box-results $f.npy >/dev/null 2>&1) ; [ -f $C/$f.npy ] || miss=1; done
  [ $miss = 0 ] && break; sleep 60
done
L=box/logs/box2_combo13s_build.log
.venv/bin/python - > $L 2>&1 <<'PY' || { echo "EXIT kept" > box/logs/box2_combo13s.done; exit 1; }
import json, numpy as np
C="/home/dcvetkovic/work/perftest/combo_in"
k=json.load(open('box/work/box2_kept_combo13.json')); sw={"box5_r18j40dk16":"box5_r18j40dk16s4","box3_i2c_r18gb1_g6":"box3_i2c_r18gb1_g6s4","box4_mnlx_g6s23":"box4_mnlx_g6s23s4"}
out=[]
for f in k:
    g=dict(f)
    if f['name'] in sw:
        n=sw[f['name']]; g.update(name=n, val=f"{C}/{n}_va.npy", val_rows=f"{C}/{n}_Rva.npy", ev=f"{C}/{n}_ev.npy", ev_rows=f"{C}/{n}_Rev.npy")
        for side, rows, L in (("val","val_rows",None),("ev","ev_rows",529390)):
            a=np.load(g[side]).ravel(); r=np.load(g[rows]); assert len(a)==len(r) and np.isfinite(a).all(), (n, side)
            if L: assert len(a)==L and len(np.unique(r))==L, (n, side, len(a))
        ro=np.load(f['val']).ravel(); rn=np.load(g['val']).ravel()
        print(f"{f['name']} -> {n}: val corr with old {np.corrcoef(ro, rn)[0,1]:.5f}")
    out.append(g)
json.dump(out, open('box/work/box2_kept_combo13s.json','w'), indent=1); print("kept OK", len(out))
PY
PICK=bag .venv/bin/python -u box/box2_combo.py --kept-combo box/work/box2_kept_combo13s.json --out box2_a2_combo13s.csv --nb 16 --jobs 60 >> $L 2>&1 || { echo "EXIT combo" > box/logs/box2_combo13s.done; exit 1; }
BAG=16 bash box/box2_repro_zip.sh combo13s box/work/box2_kept_combo13s.json box2_a2_combo13s.csv >> $L 2>&1 || { echo "EXIT zip" > box/logs/box2_combo13s.done; exit 1; }
grep -q "max |d| 0.0e+00" ../fm2/repro_combo13s/export.log || { echo "EXIT rebuild mismatch" > box/logs/box2_combo13s.done; exit 1; }
cp ../fm2/repro_combo13s/combo13s_va.npy ../fm2/box2_combo13s_va.npy
echo "EXIT 0 $(md5sum box2_a2_combo13s.csv | cut -c1-32)" > box/logs/box2_combo13s.done
