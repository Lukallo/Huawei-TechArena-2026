#!/usr/bin/env python3
"""Do heavy users have more than one taste direction? (issue #23 pt2, Stage 4 gate, no training)

Day-4 warm sphere vectors. For users with >= MINC clicks before the cutoff, compare on their first validation event
(clicked events, within-event AUC):
  mean     : candidate . mean of clicked vectors (the production taste term, no skips)
  km2      : max over 2 spherical k-means centroids of the user's clicks (weighted by cluster share)
  rand2    : same with a random 2-way split of the clicks (null: no structure, same estimator noise)
  knn      : mean of the top-3 cosines between the candidate and the user's clicked items
If km2 beats rand2 and mean for heavy users only, there is multi-taste structure that pays with history depth.

  python multitaste_heavy.py
"""
import numpy as np

import pipeline as P

c = P.T0 + 4 * P.DAY
V = np.load(f"{P.DATA}/ft_c{c}_k14_r0.4_c0.35_e8_w0.5s1t0.npz")["V"]
Vc = V - V.mean(0); V = Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:8].T
V /= np.linalg.norm(V, axis=1, keepdims=True)
pre = P.L_ts < c
lu, li = P.L_u[pre], P.L_i[pre]
o = np.argsort(lu, kind="stable"); lu, li = lu[o], li[o]
starts = np.searchsorted(lu, np.arange(P.NU)); ends = np.searchsorted(lu, np.arange(P.NU), side="right")
evs = P.first_events(c, P.T0 + 7 * P.DAY)
oo = np.argsort(P.T["r_ev"], kind="stable")
cand = P.T["r_item"][oo].reshape(-1, 10)[evs]; y = P.T["r_click"][oo].reshape(-1, 10)[evs]
users = P.T["e_user"][evs]; ok = y.sum(1) == 1
cand, y, users = cand[ok], y[ok], users[ok]
rng = np.random.default_rng(0)


def km2(X, iters=20):
    c0 = X[rng.choice(len(X), 2, replace=False)]
    for _ in range(iters):
        lab = (X @ c0.T).argmax(1)
        c0 = np.stack([X[lab == k].sum(0) if (lab == k).any() else c0[k] for k in range(2)])
        c0 /= np.linalg.norm(c0, axis=1, keepdims=True) + 1e-9
    return c0, np.bincount(lab, minlength=2) / len(X)


def rank_auc(s, yy):
    sc = s[yy == 1]
    return ((s < sc).sum() + 0.5 * ((s == sc).sum() - 1)) / 9


for MINC in (5, 15, 30, 50):
    res = {k: [] for k in ("mean", "km2", "rand2", "knn")}
    for e in range(len(users)):
        u = users[e]; X = V[li[starts[u]:ends[u]]]
        if len(X) < MINC:
            continue
        Cv = V[cand[e]]; yy = y[e]
        res["mean"].append(rank_auc(Cv @ X.mean(0), yy))
        cen, w = km2(X)
        res["km2"].append(rank_auc(np.max((Cv @ cen.T) + 0.5 * np.log(w + 1e-9), 1), yy))
        h = rng.random(len(X)) < 0.5
        if h.all() or (~h).all():
            h[0] = ~h[0]
        cr = np.stack([X[h].mean(0), X[~h].mean(0)])
        res["rand2"].append(rank_auc(np.max(Cv @ cr.T, 1), yy))
        sims = Cv @ X.T
        res["knn"].append(rank_auc(np.sort(sims, 1)[:, -3:].mean(1), yy))
    n = len(res["mean"]); m = {k: np.mean(v) for k, v in res.items()}
    d = np.array(res["km2"]) - np.array(res["mean"]); dr = np.array(res["km2"]) - np.array(res["rand2"])
    se = lambda x: x.std() / np.sqrt(len(x))
    print(f">= {MINC:>2} clicks: users {n:>6,}  mean {m['mean']:.4f}  km2 {m['km2']:.4f}  rand2 {m['rand2']:.4f}  "
          f"knn3 {m['knn']:.4f} | km2-mean {d.mean():+.4f} (se {se(d):.4f})  km2-rand2 {dr.mean():+.4f} (se {se(dr):.4f})")
