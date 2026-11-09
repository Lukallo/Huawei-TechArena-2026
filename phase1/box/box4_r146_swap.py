#!/usr/bin/env python3
"""box4 R146 gate (Marsellus 01:34): magpie's per-user-beta f24 (magpie_f24bu0{2,3}, BUA 0.2 / 0.3) as a SWAP for fm_f24 and as an ADD (BOTH),
on the P5 and P6 bases. Protocol (01:37): SELECT on house halves {0, 1}, CONFIRM on {2, 3}; a winner must be positive on both confirm halves
and the 1000-event bootstrap of the STITCHED confirm-half predictions (halves 2 and 3 partition val) must give P >= 0.85.
Per half h: B_h = per-half refit of 14a's members + 0.02 R102 + r95 split + 0.034 w6b [+ 0.024 s2pt for P6]  (NO f24 term);
  REF     B_h + 0.07 fm_f24                       (= the shipped base)
  SWAPxx  B_h + g · f24buxx, g picked on the train half from GRIDF
  BOTHxx  B_h + 0.07 fm_f24 + g · f24buxx, g picked on the train half from GRIDA
  BASE=P5|P6 python box/box4_r146_swap.py
"""
import multiprocessing as mp
import os
import sys

os.environ.setdefault("BASE", "P5"); os.environ.setdefault("CAND", "box5_r95clogit")
for k, v in (("ZD", "../box4_r98/c13s"), ("M", "../box4_r98/c13/m"), ("R89", "../box4_r98/r89")):
    os.environ.setdefault(k, v)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.metrics import roc_auc_score

import box4_r98b_offsets as H

y, HALVES, R89, BASE = H.y, H.HALVES, H.R89, os.environ["BASE"]
F24 = H.F24
if os.environ.get("FILES"):   # FILES=tag:path,tag:path (va files in pool va_rowidx order)
    NEWF = {t: H.load_col(pth) for t, pth in (x.split(":", 1) for x in os.environ["FILES"].split(","))}
else:
    NEWF = {k: H.load_col(f"../box4_r98/r146/magpie_f24bu{k}_va.npy") for k in os.environ.get("BUS", "02,03").split(",")}
GRIDF = np.r_[0.0, 0.03, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.12, 0.15]; GRIDA = np.r_[0.0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1]
print(f"{BASE}: corr(fm_f24, bu) " + ", ".join(f"{k} {np.corrcoef(F24, v)[0, 1]:.4f}" for k, v in NEWF.items()), flush=True)


def pick(base, v, tr, grid):
    return grid[int(np.argmax([roc_auc_score(y[tr], base[tr] + g * v[tr]) for g in grid]))]


if __name__ == "__main__":
    with mp.get_context("fork").Pool(4) as P:
        B = [b - 0.07 * F24 for b in P.map(H.half_base, [(h, None) for h in range(4)])]   # half_base = refit + offsets incl. 0.07 f24
    arms = {"REF": []}
    for k in NEWF:
        arms[f"SWAP{k}"] = []; arms[f"BOTH{k}"] = []
    S = {a: np.zeros(len(y)) for a in arms}; gs = {a: [] for a in arms}
    for h in range(4):
        tr, te = HALVES[h], ~HALVES[h]; ref = B[h] + 0.07 * F24
        cand = {"REF": (ref, 0.07)}
        for k, f in NEWF.items():
            g = pick(B[h], f, tr, GRIDF); cand[f"SWAP{k}"] = (B[h] + g * f, g)
            g2 = pick(ref, f, tr, GRIDA); cand[f"BOTH{k}"] = (ref + g2 * f, g2)
        for a, (s, g) in cand.items():
            arms[a].append(roc_auc_score(y[te], s[te])); gs[a].append(g)
            if h >= 2:
                S[a][te] = s[te]                                  # stitched confirm-half predictions (rep 2)
    r = np.array(arms["REF"])
    print(f"REF test-half AUC {np.round(r, 5)}")
    SB = H.wauc_boot(S["REF"])
    for a in arms:
        if a == "REF":
            continue
        d = np.array(arms[a]) - r; bt = H.wauc_boot(S[a]) - SB; Pp = (bt > 0).mean(); p10 = np.percentile(bt, 10)
        win = d[2] > 0 and d[3] > 0 and Pp >= 0.85
        print(f"  {a:7s} select {np.round(d[:2] * 1e5, 1)}e-5  confirm {np.round(d[2:] * 1e5, 1)}e-5  mean {d.mean():+.6f}  g {np.round(gs[a], 3)}  "
              f"confirm-boot P {Pp:.3f} p10 {p10:+.6f}  -> {'WINNER' if win else '-'}", flush=True)
    print("R146_DONE")
