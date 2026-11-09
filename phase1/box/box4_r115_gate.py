#!/usr/bin/env python3
"""box4 R115 gate: a 2-column offset (event part m, within part d; pool va order) on the P4 base, staircase + split + bootstrap.
P4 base = box/box4_r98b_offsets.py BASE=P4 (per-half Caruana refit of 14a's members + 0.07 f24 + 0.02 R102 + 0.147 m95 + 0.059 d95).
Staircase: m's event mean residualised (OLS over events) on the f24 / R102 / r95 event means; d is used as is (already demeaned).
Arms: MEAN (residual m), WITHIN (d), SPLIT (both, g's picked jointly on the train half); test-half deltas; bootstrap on P4's shipped form.
  M_VA=<m.npy> D_VA=<d.npy> NAME=<tag> python box/box4_r115_gate.py
"""
import multiprocessing as mp
import os
import sys

os.environ.setdefault("BASE", "P4"); os.environ.setdefault("CAND", "box5_r95clogit")
os.environ.setdefault("ZD", "../box4_r98/c13s"); os.environ.setdefault("M", "../box4_r98/c13/m"); os.environ.setdefault("R89", "../box4_r98/r89")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.metrics import roc_auc_score

import box4_r98b_offsets as H

y, HALVES, evinv, cnt, R89 = H.y, H.HALVES, H.evinv, H.cnt, H.R89
m = np.load(os.environ["M_VA"]).astype(np.float64); d = np.load(os.environ["D_VA"]).astype(np.float64); NAME = os.environ.get("NAME", "cand")
assert len(m) == len(y) == len(d)
evm = lambda v: np.bincount(evinv, weights=v) / cnt
Xe = np.column_stack([np.ones(len(cnt)), evm(H.F24), evm(H.R102), evm(H.z95)])
me = evm(m); beta = np.linalg.lstsq(Xe, me, rcond=None)[0]; r = me - Xe @ beta; r2 = 1 - r.var() / me.var()
mr = (r / r.std())[evinv]; d = d / d.std()

if __name__ == "__main__":
    with mp.get_context("fork").Pool(4) as P:
        BASES = P.map(H.half_base, [(h, None) for h in range(4)])
    BT = [roc_auc_score(y[~HALVES[h]], BASES[h][~HALVES[h]]) for h in range(4)]
    SHIP = H.load_col(os.environ["SHIPVA"]) if os.environ.get("SHIPVA") else H.load_col(f"{R89}/box2_PROBE_P2_va.npy") + H.OFF95; SB = H.wauc_boot(SHIP)   # SHIPVA: shipped base va (e.g. P5) for the bootstrap
    print(f"{NAME}: P4 base test-half mean {np.mean(BT):.5f} (shipped-form val {roc_auc_score(y, SHIP):.5f}); event part R^2 on (f24, R102, r95) "
          f"event means {r2:.3f}, beta {np.round(beta, 3)}", flush=True)
    for arm in ("MEAN", "WITHIN", "SPLIT"):
        ds, gs = [], []
        for h in range(4):
            tr, te = HALVES[h], ~HALVES[h]; B = BASES[h]
            if arm == "SPLIT":
                g1, g2 = H.pick2(B, mr, d, tr); s = B + g1 * mr + g2 * d; gs.append((g1, g2))
            else:
                v = mr if arm == "MEAN" else d; g = H.pick1(B, v, tr); s = B + g * v; gs.append((g,))
            ds.append(roc_auc_score(y[te], s[te]) - BT[h])
        ds = np.array(ds); gb = np.mean(gs, 0)
        full = SHIP + (gb[0] * mr + gb[1] * d if arm == "SPLIT" else gb[0] * (mr if arm == "MEAN" else d))
        bt = H.wauc_boot(full) - SB; Pp = (bt > 0).mean(); p10 = np.percentile(bt, 10)
        print(f"  {arm:6s} {ds.mean():+.6f} ({int((ds > 0).sum())}/4) {np.round(ds * 1e5).astype(int)}e-5  g {np.round(gb, 3)}  P {Pp:.3f} p10 {p10:+.6f}"
              f"  {'PASS' if (Pp >= 0.85 and p10 > 0 and ds.mean() >= 1.5e-5) else '-'}", flush=True)
    print("R115_GATE_DONE")
