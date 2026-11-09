#!/usr/bin/env python3
"""box3 carry audit, part B: SE of a full-val file difference (event bootstrap, scaled to the eval size) and the posterior expected
private gain of each candidate vs a2, combining the honest nested val gain (box2_combo.py HONEST lines) with the public board
difference (SE from part A), each weighted by its inverse variance; a selection-optimism allowance is subtracted from the val side.
  python box/box3_carry_b.py DIR
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

D = sys.argv[1]
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"].astype(np.int8); n = len(y); ne = n // 10
F = {k: np.load(f"{D}/{k}_va.npy").astype(np.float64) for k in ("a2", "combo3", "combo4", "combo6")}
E = n // 10; ev = np.repeat(np.arange(E), 10)


def auc_w(s, w):
    o = np.argsort(s, kind="mergesort"); ws = w[o]; ys = y[o]
    cn = np.cumsum(ws * (1 - ys)); tp = (ws * ys).sum(); tn = (ws * (1 - ys)).sum()
    return float((ws * ys * cn).sum() / (tp * tn))


def one(seed):
    rng = np.random.default_rng(seed); we = rng.poisson(1.0, E).astype(float); w = we[ev]
    return {k: auc_w(v, w) for k, v in F.items()}


if __name__ == "__main__":
    with ProcessPoolExecutor(80) as ex:
        R = list(ex.map(one, range(400), chunksize=4))
    scale = np.sqrt(n / 529390)                                        # val SE -> eval-size SE
    se_val = {k: np.std([r[k] - r["a2"] for r in R]) * scale for k in F if k != "a2"}
    print("event-bootstrap SE of val delta vs a2 (eval scale):", {k: round(v, 5) for k, v in se_val.items()})
    # honest nested (box2_combo.py, house halves, refit inside), public board diffs vs a2 (laptop 3 Nov 00:20), SE public (part A)
    H = {"combo2b": 0.00020, "combo3": 0.00024, "combo4": 0.00024, "combo6": 0.00026}
    P = {"combo2b": 0.000078, "combo6": 0.000181}
    SEP = {"combo2b": 0.00008, "combo3": 0.00008, "combo4": 0.00009, "combo6": 0.00010}
    SEH = dict(se_val); SEH["combo2b"] = se_val["combo3"]
    for opt in (0.0, 0.00003, 0.00006):
        print(f"\nselection-optimism allowance {opt:.5f}:")
        for k in ("combo2b", "combo3", "combo4", "combo6"):
            h = H[k] - opt; sh = SEH[k]
            if k in P:
                wv, wp = 1 / sh ** 2, 1 / SEP[k] ** 2; m = (h * wv + P[k] * wp) / (wv + wp); s = (wv + wp) ** -0.5
            else:
                m, s = h, sh
            print(f"  {k:8s} honest {H[k]:+.5f} public {P.get(k, float('nan')):+.6f} -> E[private gain vs a2] {m:+.5f} (posterior SD {s:.5f})")
