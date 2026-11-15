#!/usr/bin/env python3
"""Quick paired comparison on round 3 (#69): lane A (saved base.npz scores) vs degree-normalised SVD-12 taste
(component 0 dropped / kept) vs item CTR vs lane A + taste blend. Same day-2 clicked 3-item slates as eval_lanea.py.

  python svd_vs_lanea.py DATA_DIR BASE_NPZ
"""
import glob
import hashlib
import sys

import numpy as np
import polars as pl
import scipy.sparse as sp
from scipy.sparse.linalg import svds

T0 = 1736121600
CUT = T0 + 2 * 86400
d, base_npz = sys.argv[1:3]
fb = pl.concat([pl.read_parquet(f) for f in sorted(glob.glob(f"{d}/feedback_long.part*of4.parquet"))])
items = fb["itemID"].unique().sort(); users = fb["user_id"].unique().sort()
fb = fb.join(pl.DataFrame({"itemID": items, "item_id": np.arange(len(items))}), on="itemID") \
       .join(pl.DataFrame({"user_id": users, "uid": np.arange(len(users))}), on="user_id")
NI, NU = len(items), len(users)
fit = fb.filter(pl.col("timestamp") < CUT)

# test slates exactly as eval_lanea.py
te = fb.filter(pl.col("timestamp") >= CUT)
g = te.group_by("event_id").agg(pl.col("uid").first(), pl.col("item_id").sort(), pl.col("clicked").sum().alias("nc"),
                                pl.len().alias("k"))
g = g.filter((pl.col("nc") == 1) & (pl.col("k") == 3)).sort("event_id")
g = g.join(te.filter(pl.col("clicked") == 1).select("event_id", pl.col("item_id").alias("won")), on="event_id")
C = np.array(g["item_id"].to_list(), np.int64); U = g["uid"].to_numpy(); pos = (C == g["won"].to_numpy()[:, None]).argmax(1)
B = np.load(base_npz)
assert np.array_equal(B["U"], U), "slates differ from eval_lanea.py"
LA = B["L"]                                                   # lane A logits (seed bag 0,1)

# item CTR (k 20) and degree-normalised SVD on fit-window clicks
it, ck, ui = fit["item_id"].to_numpy(), fit["clicked"].to_numpy().astype(float), fit["uid"].to_numpy()
imp = np.bincount(it, minlength=NI); cl = np.bincount(it, weights=ck, minlength=NI)
ctr = (cl + 20 * cl.sum() / imp.sum()) / (imp + 20)
m = ck > 0
X = sp.csr_matrix((np.ones(m.sum()), (ui[m], it[m])), shape=(NU, NI)); X.data[:] = 1.0
du = np.asarray(X.sum(1)).ravel(); di = np.asarray(X.sum(0)).ravel()
Xn = sp.diags(1 / np.sqrt(np.maximum(du, 1))) @ X @ sp.diags(1 / np.sqrt(np.maximum(di, 1)))
u_, s_, vt_ = svds(Xn, k=13, random_state=0)
o = np.argsort(-s_); u_, s_, vt_ = u_[:, o], s_[o], vt_[o]
Xc = X.tocsr()
cnt = np.maximum(np.asarray(Xc.sum(1)).ravel(), 1)[:, None]
def taste(drop0, scale, k=12):
    """user taste = mean of the user's clicked item vectors (Adarsh's note); scale: item vec = V * s**scale"""
    sl = slice(1, k + 1) if drop0 else slice(0, k)
    Iv = vt_[sl].T * (s_[sl] ** scale)
    Uv = np.asarray(Xc @ Iv) / cnt
    return np.einsum("nd,nkd->nk", Uv[U], Iv[C])
S = {"CTR": np.log(ctr[C] / (1 - ctr[C])), "laneA": LA}
for sc_ in (0.0, 0.5, 1.0):
    S[f"SVD12_drop0_s{sc_}"] = taste(True, sc_); S[f"SVD12_keep0_s{sc_}"] = taste(False, sc_)
for k_, v_ in list(S.items()):
    if k_.startswith("SVD"):
        print(f"  reproduction check {k_}: acc {((v_ + np.random.default_rng(0).random(v_.shape) * 1e-9).argmax(1) == pos).mean():.4f} (Adarsh: drop0 0.422, keep0 0.436)")

# blends: lane A + beta * standardised taste, beta fitted on one user half (grid), scored on the other
half = np.array([int(hashlib.md5(x.encode()).hexdigest(), 16) % 2 for x in users.to_list()])[U]
def acc_of(sc):
    return ((sc + np.random.default_rng(0).random(sc.shape) * 1e-9).argmax(1) == pos).astype(float)
def ll_of(sc, ps=None):
    ps = pos if ps is None else ps
    z = sc - sc.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
    return -np.log(p[np.arange(len(sc)), ps])
for name in [k for k in S if k.startswith("SVD")]:
    t = S[name] / S[name].std()
    blend = np.zeros_like(LA)
    for h in (0, 1):
        tr, tsel = half != h, half == h
        betas = np.linspace(0, 3, 31)
        best = min(betas, key=lambda b: ll_of(LA[tr] + b * t[tr], pos[tr]).mean())
        blend[tsel] = LA[tsel] + best * t[tsel]
        print(f"  blend laneA+{name}: beta fitted on half {1 - h} = {best:.1f}")
    S[f"laneA+{name}"] = blend

uu, inv = np.unique(U, return_inverse=True)
Wb = np.random.default_rng(0).multinomial(len(uu), np.ones(len(uu)) / len(uu), size=1000)
def paired(a, b, f, mask):
    dd = f(S[a]) - f(S[b])
    x = np.bincount(inv[mask], weights=dd[mask], minlength=len(uu)); n = np.bincount(inv[mask], minlength=len(uu))
    bt = (Wb @ x) / np.maximum(Wb @ n, 1)
    return dd[mask].mean(), bt.std()
print(f"\n{len(C):,} day-2 clicked 3-item slates, {len(uu):,} users")
print(f"{'scorer':<24}{'accuracy':>10}{'log-loss':>10}")
for k in S:
    print(f"{k:<24}{acc_of(S[k]).mean():>10.4f}{ll_of(S[k]).mean():>10.4f}")
print("\npaired vs lane A (accuracy in points; log-loss: negative = better):")
for k in S:
    if k == "laneA":
        continue
    row = []
    for s, mk in (("all", np.ones(len(U), bool)), ("half0", half == 0), ("half1", half == 1)):
        ea, sa = paired(k, "laneA", acc_of, mk); el, sl_ = paired(k, "laneA", ll_of, mk)
        row.append(f"{s} acc {ea * 100:+.2f}±{sa * 100:.2f} ll {el:+.4f}±{sl_:.4f}")
    print(f"  {k:<22} " + " | ".join(row))
