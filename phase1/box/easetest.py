#!/usr/bin/env python3
"""Pre-test for non-SVD item-item lineages (literature baselines that rival deep recommenders, Dacrema et al. 2019;
Steck 2019): EASE (closed-form full-rank item-item ridge) and RP3beta (2-step random walk, popularity-penalised).
Built from pre-cutoff clicks (train clicked rows + history clicks before day 4), scored on the r6_rg pool's
VAL_DAY=4 rows as sum over the event's history items of B[h, candidate].

Reports, per variant: global AUC, mean within-event AUC (clicked events), within-event Spearman vs the pool blend.
A lineage candidate needs strong within-event ranking at low Spearman (the rglgb bomb: 0.906).
  python box/easetest.py [N_ITEMS=15000] [LAMBDAS=200,1000,5000]      (laptop: N 15000 ~3 GB; box: N 50000)
Result (2 Nov, laptop, top 12k items = 45% of val candidates): DEAD. EASE lam 300/2000 within 0.542/0.545, RP3beta
0.548 (pool 0.805), rho ~0.03. Too few co-clicks per item (~5) for item-item models; matches Engr-Riaz (EASE failed).
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

t0 = time.time(); say = lambda *x: print(f"[{time.time() - t0:5.0f}s]", *x, flush=True)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 15000
LAMS = [float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "200,1000,5000").split(",")]
DAY, T0 = 86400, 1737331200; c = T0 + 4 * DAY; NU, NI = 54456, 50000
T = dict(np.load("data/train.npz")); nE = len(T["e_ts"]); r_ts = T["e_ts"][T["r_ev"]]
P = "adx/pool_rg"; Z = np.load(f"{P}/pool_r6_rg.npz"); W = json.load(open(f"{P}/pool_r6_rg.json"))["weights"]
y = Z["y_va"].astype(int); vri = Z["va_rowidx"]
nrm = lambda a: rankdata(a) / len(a)
base = sum(w * nrm(Z[f"va_{k}"]) for k, w in W.items())
vev = T["r_ev"][vri]; vit = T["r_item"][vri]

# user x item click matrix before c (binary), and skip matrix for the signed variant
ck = (r_ts < c) & (T["r_click"] == 1); sk = (r_ts < c) & (T["r_click"] == 0)
ev_of_h = np.repeat(np.arange(nE), np.diff(T["h_off"])); hm = T["h_ts"] < c
su = np.r_[T["r_user"][ck], T["e_user"][ev_of_h[hm]]]; si = np.r_[T["r_item"][ck], T["h_item"][hm]]
X = sp.csr_matrix((np.ones(len(su), np.float32), (su, si)), (NU, NI)); X.data[:] = 1; X.sum_duplicates(); X.data[:] = 1
pop = np.asarray(X.sum(0)).ravel()
top = np.argsort(-pop)[:N]; idx = -np.ones(NI, int); idx[top] = np.arange(N)
say(f"clicks before day 4: {X.nnz:,} user-item pairs; top {N} items cover {pop[top].sum() / pop.sum():.1%} of clicks, "
    f"{(idx[vit] >= 0).mean():.1%} of val candidates")
Xn = X[:, top].tocsc().astype(np.float64)

# history of each val event (its own <=20 clicks, given with the event)
hs, he = T["h_off"][vev], T["h_off"][vev + 1]
ue, first = np.unique(vev, return_index=True)
Hrows, Hcols = [], []
for k, e in enumerate(ue):
    h = T["h_item"][T["h_off"][e]:T["h_off"][e + 1]]; h = idx[h]; h = h[h >= 0]
    Hrows.append(np.full(len(h), k)); Hcols.append(h)
H = sp.csr_matrix((np.ones(sum(map(len, Hcols))), (np.concatenate(Hrows), np.concatenate(Hcols))), (len(ue), N))
row_ev = np.searchsorted(ue, vev); cand = idx[vit]


def score(B):
    S = np.zeros(len(vri)); ok = cand >= 0
    HB = (H @ B) if not sp.issparse(B) else (H @ B).toarray()      # events x N
    S[ok] = HB[row_ev[ok], cand[ok]]; S[~ok] = np.nan
    return S


def report(nm, s):
    s = np.where(np.isnan(s), np.nanmin(s) - 1, s)
    df = pd.DataFrame({"e": vev, "s": s, "b": base, "y": y}); g = df.groupby("e")
    wins = []
    for e, d in g:
        if d.y.sum() == 1:
            wins.append(roc_auc_score(d.y, d.s))
    ra, rb = g["s"].rank(), g["b"].rank()
    ra, rb = ra - ra.groupby(df.e).transform("mean"), rb - rb.groupby(df.e).transform("mean")
    rho = ((ra * rb).groupby(df.e).sum() / np.sqrt((ra**2).groupby(df.e).sum() * (rb**2).groupby(df.e).sum()).replace(0, np.nan)).mean()
    say(f"{nm:18s} global {roc_auc_score(y, s):.4f}  within {np.mean(wins):.4f}  rho_within vs pool {rho:.3f}")


report("pool blend", base)
G = (Xn.T @ Xn).toarray()
for lam in LAMS:
    Pm = np.linalg.inv(G + lam * np.eye(N)); B = -Pm / np.diag(Pm); np.fill_diagonal(B, 0)
    report(f"EASE lam {lam:g}", score(B)); del Pm, B
del G
Pui = sp.diags(1 / np.maximum(np.asarray(Xn.sum(1)).ravel(), 1)) @ Xn
Piu = sp.diags(1 / np.maximum(np.asarray(Xn.sum(0)).ravel(), 1)) @ Xn.T
for beta in (0.0, 0.3, 0.6):
    Wm = (Piu @ Pui).toarray() / np.maximum(pop[top], 1)[None, :] ** beta; np.fill_diagonal(Wm, 0)
    report(f"RP3beta b {beta:g}", score(Wm)); del Wm
