#!/usr/bin/env python3
"""box4 R134 (Marsellus 00:39): g-sensitivity of P4's three offsets (private-score safety). P4 = 14a members (per-half Caruana refit, a2 form)
+ 0.07 fm_f24 + 0.02 R102 + (0.147 m95 + 0.059 (z95 - m95)) [the r95 split scaled as one offset]. Each offset scaled by s in
{0, 0.5, 0.8, 1.0, 1.2, 1.5} one at a time (others at 1.0); fixed g's, no refit:
  honest     mean test-half AUC over the 4 house halves (per-half refit base; the offsets have no fitted parameter here)
  full val   P4's shipped form (box2_combo14a_va raw + the scaled offsets) on all val
Deltas vs s = 1.0. 'Flat' = |delta| <= 1e-5 at 0.8x and 1.2x.
"""
import multiprocessing as mp
import os
import sys

os.environ["BASE"] = "14a"; os.environ.setdefault("CAND", "box5_r95clogit")
for k, v in (("ZD", "../box4_r98/c13s"), ("M", "../box4_r98/c13/m"), ("R89", "../box4_r98/r89")):
    os.environ.setdefault(k, v)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.metrics import roc_auc_score

import box4_r98b_offsets as H

y, HALVES, R89 = H.y, H.HALVES, H.R89
F24 = H.F24; R102 = H.load_col(f"{R89}/box3_r102_va.npy"); m95 = H.emean(H.z95); O95 = 0.147 * m95 + 0.059 * (H.z95 - m95)
OFF = {"f24": 0.07 * F24, "R102": 0.02 * R102, "r95": O95}
S = [0.0, 0.5, 0.8, 1.0, 1.2, 1.5]

if __name__ == "__main__":
    with mp.get_context("fork").Pool(4) as P:
        RAW = [b - 0.07 * F24 for b in P.map(H.half_base, [(h, None) for h in range(4)])]
    SHIPRAW = H.load_col(f"{R89}/box2_combo14a_va.npy") - 0.07 * F24
    full_p4 = SHIPRAW + sum(OFF.values()); print(f"P4 shipped-form val AUC {roc_auc_score(y, full_p4):.5f} (box2_PROBE_P4 val side 0.81932 expected)", flush=True)
    for name in OFF:
        hon, ful = [], []
        for s in S:
            tot = sum((s if k == name else 1.0) * v for k, v in OFF.items())
            hon.append(np.mean([roc_auc_score(y[~HALVES[h]], (RAW[h] + tot)[~HALVES[h]]) for h in range(4)]))
            ful.append(roc_auc_score(y, SHIPRAW + tot))
        hon, ful = np.array(hon), np.array(ful); i1 = S.index(1.0)
        print(f"{name:5s} x {S}: honest d vs 1.0x {np.round((hon - hon[i1]) * 1e5, 1)}e-5 | full-val d {np.round((ful - ful[i1]) * 1e5, 1)}e-5 | "
              f"argmax honest {S[int(np.argmax(hon))]}x", flush=True)
    print("R134_DONE")
