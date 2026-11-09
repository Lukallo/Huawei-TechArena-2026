#!/usr/bin/env python3
"""box3 carry audit, part A: how noisy is a PUBLIC-board difference between two near-identical files?

Inputs: box2's val sides of the a2-form files (box2_a2_combos_va.zip on box-results: a2/combo3/combo4/combo6, pool va_rowidx
order; IN-SAMPLE weights, which shifts the mean delta but not its sampling noise). B paired row masks rng.random(n) < 0.3
(the board split is by row). For each file pair: delta on the 30 % subset (public) and on its 70 % complement (private).
SEs scaled to the eval board as magpie's L19 (mg_l19_pick.py): SE_x = SD_x / sqrt(1 - f) * sqrt(n_x / N_x), with
N_public = 158,817 and N_private = 370,573 rows. Also SD(public - private) on the board scale, the quantity that decides
whether a public result can contradict an honest val estimate.
  python box/box3_carry.py DIR [B]        (DIR holds a2_va.npy, combo*_va.npy, va_rowidx.npy)
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

D = sys.argv[1]; B = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"].astype(np.int8)
assert np.array_equal(np.load(f"{D}/va_rowidx.npy"), Z["va_rowidx"]), "row order"
F = {n: np.load(f"{D}/{n}_va.npy").astype(np.float64) for n in ("a2", "combo3", "combo4", "combo6")}
for n in list(F):
    if os.path.exists(f"{D}/{n}2b_va.npy"):
        pass
if os.path.exists(f"{D}/combo2b_va.npy"):
    F["combo2b"] = np.load(f"{D}/combo2b_va.npy").astype(np.float64)
NPUB, NPRIV = 158817, 370573
n = len(y)
# ranks once (AUC via rank-sum on a subset needs ranks within the subset; do it per mask, vectorised by argsort per file)


def auc_sub(s, m):
    ss, yy = s[m], y[m]; o = np.argsort(ss, kind="mergesort"); r = np.empty(len(ss)); r[o] = np.arange(1, len(ss) + 1)
    # ties: scores are continuous blends; tie mass negligible (checked below)
    npos = yy.sum(); nneg = len(yy) - npos
    return (r[yy == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def one(seed):
    rng = np.random.default_rng(seed); m = rng.random(n) < 0.3
    return {k: (auc_sub(v, m), auc_sub(v, ~m)) for k, v in F.items()}


if __name__ == "__main__":
    full = {k: auc_sub(v, np.ones(n, bool)) for k, v in F.items()}
    ties = {k: 1 - len(np.unique(v)) / n for k, v in F.items()}
    print("full val AUC (in-sample weights):", {k: round(v, 5) for k, v in full.items()}, " tie share", {k: round(v, 4) for k, v in ties.items()})
    with ProcessPoolExecutor(int(os.environ.get("NJ", 64))) as ex:
        R = list(ex.map(one, range(B), chunksize=8))
    f30 = 0.3; n30 = n * 0.3; n70 = n * 0.7
    k30 = 1 / np.sqrt(1 - f30) * np.sqrt(n30 / NPUB); k70 = 1 / np.sqrt(1 - 0.7) * np.sqrt(n70 / NPRIV)
    print(f"B {B}; scale public x{k30:.3f}, private x{k70:.3f}")
    for c in [k for k in F if k != "a2"] + (["combo6|combo3"] if True else []):
        a, b = (c.split("|") + ["a2"])[:2]
        dp = np.array([r[a][0] - r[b][0] for r in R]); dq = np.array([r[a][1] - r[b][1] for r in R])
        sp, sq = dp.std() * k30, dq.std() * k70
        # public - private on the board: independent row sets, so the SDs add in quadrature on the board scale
        spq = np.sqrt(sp ** 2 + sq ** 2)
        print(f"{a} - {b}: full val {full[a] - full[b]:+.5f} | SE public {sp:.5f}  SE private {sq:.5f}  SE(public - private) {spq:.5f}"
              f" | val-subset corr(pub, priv) {np.corrcoef(dp, dq)[0, 1]:+.3f}")
    rc = {k: np.corrcoef(np.argsort(np.argsort(F[k])), np.argsort(np.argsort(F["a2"])))[0, 1] for k in F if k != "a2"}
    print("rank corr vs a2 (val):", {k: round(v, 5) for k, v in rc.items()})
