#!/usr/bin/env python3
"""box1: within / between pair decomposition of a pooled-AUC change (for offsets and candidates).

Pooled AUC over all (pos, neg) pairs = w_in * AUC_within + w_bt * AUC_between, where the within pairs are (pos, neg) pairs from the
SAME event (sum over events of pos_e * neg_e) and the between pairs are all the rest; w = pair shares. AUC_within is computed exactly
from per-event Mann-Whitney counts (ties = 1/2), AUC_between follows from the pooled AUC. For a change B -> A:
  d_global = w_in * d_within + w_bt * d_between,   r = w_in * d_within / d_global  (share of the gain that comes from within-event pairs)
Inputs: val score files in pool va_rowidx order (as box2_combo*_va.npy), or with --rows / --base-rows (row indices into train rows,
e.g. a member's Rva) to align. Labels / events come from adx/pool_rg/pool_r6_rg.npz + data/train.npz.
  python box/pairsplit.py A_va.npy B_va.npy [--rows A_Rva.npy] [--base-rows B_Rva.npy]
  python box/pairsplit.py B_va.npy B_va.npy --offset F_va.npy:0.07     (A = B + 0.07 * probit-rank(F), the offset form)
"""
import argparse

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("a"); ap.add_argument("b")
ap.add_argument("--rows"); ap.add_argument("--base-rows"); ap.add_argument("--offset", default="")
a = ap.parse_args()
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"].astype(int); vri = Z["va_rowidx"]
ev = np.load("data/train.npz")["r_ev"][vri]; n = len(y)


def load(path, rows):
    v = np.load(path).ravel()
    if rows is None:
        assert len(v) == n, f"{path}: {len(v)} rows, pool has {n}; pass --rows"
        return v.astype(float)
    r = np.load(rows); assert len(r) == len(v)
    pos = pd.Series(np.arange(len(r)), index=r).reindex(vri).values
    miss = np.isnan(pos); out = np.full(n, np.nan); out[~miss] = v[pos[~miss].astype(int)]
    return np.where(np.isnan(out), np.nanmedian(out), out)


def probit_rank(v):
    return ndtri(rankdata(v) / (len(v) + 1))


A = load(a.a, a.rows); B = load(a.b, a.base_rows)
if a.offset:
    f, g = a.offset.rsplit(":", 1); F = load(f, None)
    A = probit_rank(A) + float(g) * probit_rank(F)
_, e = np.unique(ev, return_inverse=True)
npos = np.bincount(e, weights=y); nneg = np.bincount(e, weights=1 - y)
W = float((npos * nneg).sum()); PN = float(y.sum() * (n - y.sum()))


def within_auc(s):
    """Exact pooled within-event AUC: sum over events of the event's Mann-Whitney U / sum of pos_e * neg_e."""
    d = pd.DataFrame({"e": e, "s": s, "y": y})
    d["r"] = d.groupby("e")["s"].rank(method="average")          # within-event ranks (ties averaged)
    sp = d[d.y == 1].groupby("e")["r"].sum()                       # rank sum of positives per event
    k = npos[sp.index.values]
    u = sp.values - k * (k + 1) / 2                                # U = #(pos > neg) + 1/2 ties, per event
    return float(u.sum() / W)


res = {}
for nm, s in (("A", A), ("B", B)):
    g = roc_auc_score(y, s); w = within_auc(s); bt = (g * PN - w * W) / (PN - W)
    res[nm] = (g, w, bt)
win, wbt = W / PN, 1 - W / PN
dg = res["A"][0] - res["B"][0]; dw = res["A"][1] - res["B"][1]; db = res["A"][2] - res["B"][2]
print(f"pairs: within {W:,.0f} ({win:.6%} of {PN:,.0f}), between {PN - W:,.0f}")
for nm in ("A", "B"):
    print(f"  {nm}: global {res[nm][0]:.5f}  within {res[nm][1]:.5f}  between {res[nm][2]:.5f}")
print(f"d_global {dg:+.6f} = w_in*d_within ({win * dw:+.6f}; d_within {dw:+.5f}) + w_bt*d_between ({wbt * db:+.6f}; d_between {db:+.6f})")
print(f"r (share of the gain from within-event pairs) = {win * dw / dg:+.3f}" if dg != 0 else "r undefined (d_global = 0)")
