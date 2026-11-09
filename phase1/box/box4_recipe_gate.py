#!/usr/bin/env python3
"""box4 fixed-g 2nd gate of a STAGED build recipe (recipe.json from build_ratkoV95.py), reproducing the build's component transform exactly:
swap: P5 offsets − 0.07 f24 + g_swap · swap (raw); each other component k: z = (va − mean_va) / sd_va, clipped at val 0.1 / 99.9 pct if winsor,
times g_k. Per house half h: refit 14a members + P5's offsets (box4_r98b_offsets) → P5_h; RECIPE_h = P5_h − 0.07 f24 + g_swap swap + Σ g_k z_k.
md5 of every va file is checked against the recipe. Reports select {0,1} / confirm {2,3}, stitched-confirm bootstrap, remove-one.
  RECIPE=box/work/autob/ratkoV95_staged/recipe.json VADIR=<dir with the va files by basename> python box/box4_recipe_gate.py
"""
import hashlib
import json
import multiprocessing as mp
import os
import sys

os.environ["BASE"] = "P5"; os.environ.setdefault("CAND", "box5_r95clogit")
for k, v in (("ZD", "../box4_r98/c13s"), ("M", "../box4_r98/c13/m"), ("R89", "../box4_r98/r89")):
    os.environ.setdefault(k, v)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.metrics import roc_auc_score

import box4_r98b_offsets as H

R = json.load(open(os.environ["RECIPE"])); G = R["g"]; DIRS = os.environ["VADIR"].split(":")
y, HV, F24 = H.y, H.HALVES, H.F24
def find(base):
    for d in DIRS:
        if os.path.exists(f"{d}/{base}"): return f"{d}/{base}"
    raise FileNotFoundError(base)
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
sw = find(R["swap"][0] + "_va.npy"); assert md5(sw) == R["swap"][1], (sw, md5(sw)); SW = H.load_col(sw)
COMP = {}
for k, g in G.items():
    if k == "swap": continue
    p = find(os.path.basename(R["src"][k][0])); assert md5(p) == R["src"][k][2], (k, p, md5(p), R["src"][k][2])
    va = np.load(p).astype(np.float64).ravel(); z = (va - va.mean()) / va.std()
    if str(R.get("winsor", "1")) == "1":
        lo, hi = np.percentile(z, [0.1, 99.9]); z = np.clip(z, lo, hi)
    COMP[k] = (g, z)
print(f"recipe {R['variant']}: g {G}; all {len(COMP) + 1} va md5s match the recipe; winsor {R.get('winsor')}", flush=True)


def score(B, drop=None):
    s = B + (0.07 * F24 if drop == "swap" else G["swap"] * SW)
    return s + sum(g * z for k, (g, z) in COMP.items() if k != drop)


if __name__ == "__main__":
    with mp.get_context("fork").Pool(4) as P:
        BB = [b - 0.07 * F24 for b in P.map(H.half_base, [(h, None) for h in range(4)])]
    p5 = [roc_auc_score(y[~HV[h]], (BB[h] + 0.07 * F24)[~HV[h]]) for h in range(4)]
    full = None
    for drop in [None, "swap"] + list(COMP):
        d = []; sb = np.zeros(len(y)); sc = np.zeros(len(y))
        for h in range(4):
            te = ~HV[h]; s = score(BB[h], drop); d.append(roc_auc_score(y[te], s[te]) - p5[h])
            if h >= 2: sb[te] = (BB[h] + 0.07 * F24)[te]; sc[te] = s[te]
        d = np.array(d)
        if drop is None:
            bt = H.wauc_boot(sc) - H.wauc_boot(sb); full = d.mean()
            print(f"RECIPE (fixed g) vs P5: select {np.round(d[:2] * 1e5, 1)} confirm {np.round(d[2:] * 1e5, 1)}e-5  4-half {d.mean():+.6f}  "
                  f"confirm {d[2:].mean():+.6f}  stitched-confirm P {(bt > 0).mean():.3f} p10 {np.percentile(bt, 10):+.6f}", flush=True)
        else:
            print(f"  remove {drop:12s}: 4-half {d.mean():+.6f}  (marginal {full - d.mean():+.6f})", flush=True)
