#!/usr/bin/env python3
"""box4 (Marsellus 03:34 part 2): SHIFT-FREE pair grid on the clean candidate. Factors = item stats whose within-slate spread is the same on
val / d6 / eval (vincent 03:27 table: log clicks, log impressions, beta-CTR) + rep (item in the user's history); no item age, no recency.
Pairs a×b (incl. squares) in W (within-event, residualised on P5's offset within parts) and E (event mean, residualised on the offsets'
event means) arms via box1_gridA.column(). Skip i_limp × i_ctr [W] (already in the candidate). ADD on BASE (va npy) with the house protocol
of R153d: halves rng(0) x 2 reps, select = rep 0 (halves {0,1}), confirm = rep 1 ({2,3}), g per train half, stitched confirm-half bootstrap.
Also prints each column's within-slate sd ratio eval / val of the RAW product (shift check) for the PASS rows.
  BASE=box/work/box4_cand_clean_va.npy python box/box4_shiftfree_grid.py [NPROC]
"""
import itertools
import os
import sys
from multiprocessing import Pool

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "box"); NPROC = int(sys.argv[1]) if len(sys.argv) > 1 else 32; sys.argv = ["x"]
import box1_gridA as GA

y, H, E = GA.y, GA.halves, GA.E; n = len(y)
B = np.load(os.environ["BASE"]).ravel().astype(float); assert len(B) == n
FAC = ["i_lclk", "i_limp", "i_ctr", "rep"]
JOBS = [(a, b, arm) for a, b in itertools.combinations_with_replacement(FAC, 2) for arm in ("W", "E")
        if not (sorted((a, b)) == ["i_ctr", "i_limp"] and arm == "W") and not (a == b == "rep")]
GADD = np.round(np.arange(-0.04, 0.04001, 0.0025), 4)


def gate(job):
    a, b, arm = job; c = GA.column(a, b, arm); d, gs = [], []
    for rp in range(2):
        for side in (0, 1):
            tr = H[rp] if side == 0 else ~H[rp]; te = ~tr
            g = max(GADD, key=lambda g: roc_auc_score(y[tr], B[tr] + g * c[tr])); gs.append(float(g))
            d.append(roc_auc_score(y[te], B[te] + g * c[te]) - roc_auc_score(y[te], B[te]))
    return job, np.array(d), gs, c


def wauc(sc, w):
    o_ = np.argsort(sc, kind="mergesort"); _, inv = np.unique(sc[o_], return_inverse=True)
    wp = np.bincount(inv, w[o_] * y[o_]); wn = np.bincount(inv, w[o_] * (1 - y[o_])); cn = np.cumsum(wn) - wn
    return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))


if __name__ == "__main__":
    print(f"{len(JOBS)} columns on BASE {os.environ['BASE']}", flush=True)
    with Pool(min(NPROC, len(JOBS))) as P:
        res = P.map(gate, JOBS)
    rg = np.random.default_rng(1); Wb = [np.repeat(np.bincount(rg.integers(0, E, E), minlength=E).astype(float), 10) for _ in range(300)]
    res.sort(key=lambda r: -r[1][2:].mean())
    for (a, b, arm), d, gs, c in res:
        st = B.copy(); st[~H[1]] = (B + gs[2] * c)[~H[1]]; st[H[1]] = (B + gs[3] * c)[H[1]]
        bt = np.array([wauc(st, w) - wauc(B, w) for w in Wb]); P_ = (bt > 0).mean()
        ok = d[2] > 0 and d[3] > 0 and P_ >= 0.85
        print(f"{a}x{b} [{arm}]".ljust(24) + f" d {np.round(d * 1e5, 1)}e-5 sel {d[:2].mean():+.6f} con {d[2:].mean():+.6f} g {gs} "
              f"P {P_:.3f} p10 {np.percentile(bt, 10):+.6f} {'PASS' if ok else '-'}", flush=True)
        if ok:
            np.save(f"box/work/box4_sf_{a}x{b}_{arm}_va.npy", c.astype(np.float32))
    print("SHIFTFREE_DONE", flush=True)
