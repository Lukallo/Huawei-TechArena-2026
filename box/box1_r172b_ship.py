#!/usr/bin/env python3
"""box1 R172b: ship one twin K24 cache leg to box-results-3 in < 1.8 GB row chunks + a manifest (per-chunk md5, row ranges, full-array md5).
  LEG=4 PRE=v_ python box/box1_r172b_ship.py      (LEG 6 PRE d6_ ; LEG 7 PRE final_)
Receiver: concatenate r172b_tw{L}_{PRE}Xtr.partNN.npy in part order, check the manifest's full md5, then ytr / Rtr / cols as-is."""
import os, json, hashlib, subprocess, numpy as np
L, PRE = os.environ["LEG"], os.environ["PRE"]; D = f"box/work/r172b/k24_tw{L}"; OUT = f"box/work/r172b/ship_tw{L}"; os.makedirs(OUT, exist_ok=True)
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
X = np.load(f"{D}/{PRE}Xtr.npy", mmap_mode="r"); n, k = X.shape; per = int(1.8e9 // (k * X.dtype.itemsize)); man = {"leg": L, "prefix": PRE, "shape": [n, k], "dtype": str(X.dtype), "parts": []}
full = hashlib.md5()
for i, a in enumerate(range(0, n, per)):
    b = min(n, a + per); part = np.ascontiguousarray(X[a:b]); full.update(part.tobytes()); fn = f"r172b_tw{L}_{PRE}Xtr.part{i:02d}.npy"
    np.save(f"{OUT}/{fn}", part); man["parts"].append({"file": fn, "rows": [a, b], "md5": md5(f"{OUT}/{fn}")})
man["Xtr_bytes_md5"] = full.hexdigest()   # md5 of the concatenated raw array bytes (C order)
for nm in (f"{PRE}ytr.npy", f"{PRE}Rtr.npy", f"{PRE}cols.txt"):
    fn = f"r172b_tw{L}_{nm}"; data = open(f"{D}/{nm}", "rb").read(); open(f"{OUT}/{fn}", "wb").write(data); man[nm] = {"file": fn, "md5": md5(f"{OUT}/{fn}")}
json.dump(man, open(f"{OUT}/r172b_tw{L}_manifest.json", "w"), indent=1)
files = [p["file"] for p in man["parts"]] + [man[nm]["file"] for nm in (f"{PRE}ytr.npy", f"{PRE}Rtr.npy", f"{PRE}cols.txt")] + [f"r172b_tw{L}_manifest.json"]
dl = f"{OUT}/dl"; os.makedirs(dl, exist_ok=True); ok = True
for fn in files:
    for _ in range(3):
        if subprocess.run(["../../../../.venv/bin/python", "../../../ghrel.py", "upload", "box-results-3", fn], cwd=OUT, capture_output=True).returncode == 0: break
    subprocess.run(["../../../../../.venv/bin/python", "../../../../ghrel.py", "download", "box-results-3", fn], cwd=dl, capture_output=True)
    good = os.path.exists(f"{dl}/{fn}") and md5(f"{dl}/{fn}") == md5(f"{OUT}/{fn}"); ok &= good
    print(f"{fn} {md5(f'{OUT}/{fn}')[:8]} {'verified' if good else 'FAILED'}", flush=True)
print(f"leg {L} {PRE}: shape {n}x{k}, {len(man['parts'])} parts, Xtr bytes md5 {man['Xtr_bytes_md5'][:8]}, {'ALL VERIFIED' if ok else 'SOME FAILED'}", flush=True)
