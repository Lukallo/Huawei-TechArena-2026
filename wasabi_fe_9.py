"""Fresh-eyes diag 9 (Fable): does the best factor rank K grow with the amount of labelled data? Production tunes K_SVD
at VAL_DAY=4 (4 days of labels) and ships at 7 days. Proxy: truncated SVD of the binary user x item click matrix
before C (train clicks + history clicks with ts < C), item factors V_K = Vt[:K].T * s[:K]**p, row-normalised;
user = normalised sum of clicked items' factors (leave nothing out: targets are after C). Within-event AUC (mean
normalised rank of the clicked row) on each user's first event in [C, C + 1 day), for C = day 2, 4, 6.
"""
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

t0 = time.time()
T0, DAY = 1737331200, 86400
T = dict(np.load("data/train.npz"))
NI = 50000; NU = int(np.load("data/meta.npz")["n_users"])
r_ev, r_item, r_click = T["r_ev"], T["r_item"], T["r_click"]
e_user, e_ts, h_off, h_item, h_ts = T["e_user"], T["e_ts"], T["h_off"], T["h_item"], T["h_ts"]
rs = np.r_[0, np.flatnonzero(np.diff(r_ev) != 0) + 1]
start = np.empty(len(e_ts), np.int64); start[r_ev[rs]] = rs
hu = np.repeat(e_user, np.diff(h_off))
Ks = (8, 12, 16, 20, 24, 32, 40, 56)
for d in (2, 4, 6):
    C = T0 + d * DAY
    m = (r_click == 1) & (e_ts[r_ev] < C); hm = h_ts < C
    u_ = np.r_[e_user[r_ev[m]], hu[hm]].astype(np.int64); i_ = np.r_[r_item[m], h_item[hm]].astype(np.int64)
    X = sp.csr_matrix((np.ones(len(u_)), (u_, i_)), shape=(NU, NI)); X.data[:] = 1.0
    # mild idf-style column scaling
    U_, s_, Vt = svds(X.astype(np.float64), k=max(Ks))
    o = np.argsort(-s_); s_, Vt = s_[o], Vt[o]
    w = np.flatnonzero((e_ts >= C) & (e_ts < C + DAY))
    oo = np.lexsort((e_ts[w], e_user[w])); w = w[oo]; w = w[np.r_[True, e_user[w][1:] != e_user[w][:-1]]]
    rows = (start[w][:, None] + np.arange(10)).ravel()
    cand = r_item[rows].reshape(-1, 10); yy = r_click[rows].reshape(-1, 10)
    hc = yy.sum(1) == 1
    uu = e_user[w]
    out = []
    for p in (0.5,):
        for K in Ks:
            V = (Vt[:K].T * s_[:K] ** p)
            V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
            Q = np.asarray(X @ V)
            Q /= np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-9)
            sc = np.einsum("ed,ekd->ek", Q[uu], V[cand])
            rk = sc.argsort(1).argsort(1) / 9.0
            out.append((K, rk[yy == 1][...].mean() if False else rk[hc][yy[hc] == 1].mean()))
    best = max(out, key=lambda t: t[1])
    print(f"day {d}: clicks {X.nnz:,}, events {len(w):,}; within by K: " + "  ".join(f"{K}:{a:.4f}" for K, a in out)
          + f"  -> best K {best[0]}  [{time.time()-t0:.0f}s]", flush=True)
