#!/usr/bin/env python3
"""box4 R117 gate (Marsellus 00:08): P4's r95 offset in RANK form vs RAW form, as a SWAP on the P2 base (R98b harness, house halves).
  rank: z = std probit(rank(box5_r95clogit))                       (P4's shipped form)
  raw : z = (f - mean f) / sd f on val, clipped +-5 sd, f = box5_r95raw (seed-averaged log p_i - log p_outside)
  both: m = event mean of z, d = z - m; split g's (g1, g2) refitted per train half (pick2 on P2's per-half base)
Delta raw - rank per test half; 1000-event bootstrap on P2's shipped val side + each form at its mean g's. Pass: >= +0.00001, 4/4, P >= 0.85.
"""
import multiprocessing as mp
import os
import sys

os.environ["BASE"] = "P2"; os.environ.setdefault("CAND", "box5_r95clogit")
for k, v in (("ZD", "../box4_r98/c13s"), ("M", "../box4_r98/c13/m"), ("R89", "../box4_r98/r89")):
    os.environ.setdefault(k, v)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.metrics import roc_auc_score

import box4_r98b_offsets as H

y, HALVES, R89 = H.y, H.HALVES, H.R89
zr = H.z95                                                             # rank form (as P4)
f = H.load_col(f"{R89}/box5_r95raw_va.npy", f"{R89}/box5_r95raw_Rva.npy"); zw = np.clip((f - f.mean()) / f.std(), -5, 5)
FORMS = {"rank": (H.emean(zr), zr - H.emean(zr)), "raw": (H.emean(zw), zw - H.emean(zw))}
print(f"corr(rank z, raw z) {np.corrcoef(zr, zw)[0, 1]:.4f}; raw f sd {f.std():.3f}, clipped share {(np.abs((f - f.mean()) / f.std()) > 5).mean():.5f}", flush=True)

if __name__ == "__main__":
    with mp.get_context("fork").Pool(4) as P:
        BASES = P.map(H.half_base, [(h, None) for h in range(4)])
    res = {}
    for name, (m, d) in FORMS.items():
        aucs, gs = [], []
        for h in range(4):
            tr, te = HALVES[h], ~HALVES[h]; g1, g2 = H.pick2(BASES[h], m, d, tr); gs.append((g1, g2))
            aucs.append(roc_auc_score(y[te], (BASES[h] + g1 * m + g2 * d)[te]))
        res[name] = (np.array(aucs), np.mean(gs, 0))
        print(f"  {name:4s}: test-half AUC {np.round(aucs, 5)}  g_bar {np.round(np.mean(gs, 0), 3)}  per-half g {[tuple(np.round(g, 3)) for g in gs]}", flush=True)
    dlt = res["raw"][0] - res["rank"][0]
    SHIP = H.load_col(f"{R89}/box2_PROBE_P2_va.npy")
    full = {n: SHIP + res[n][1][0] * FORMS[n][0] + res[n][1][1] * FORMS[n][1] for n in FORMS}
    bt = H.wauc_boot(full["raw"]) - H.wauc_boot(full["rank"]); Pp = (bt > 0).mean(); p10 = np.percentile(bt, 10)
    ok = dlt.mean() >= 1e-5 and (dlt > 0).sum() == 4 and Pp >= 0.85
    print(f"SWAP raw - rank: {dlt.mean():+.6f} ({int((dlt > 0).sum())}/4) {np.round(dlt * 1e5).astype(int)}e-5; bootstrap P {Pp:.3f} p10 {p10:+.6f} -> {'PASS (build P5)' if ok else 'no swap'}")
    print(f"raw g_bar {np.round(res['raw'][1], 4)} (for a P5 build); rank g_bar {np.round(res['rank'][1], 4)}")
