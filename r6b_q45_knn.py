#!/usr/bin/env python3
"""Q45 step 0, lineage 2: kNN / co-occurrence lineage (no SVD, no ft/sph vectors, no GBDT cache columns).

Representation: raw sparse neighbourhood scores, as of a cutoff c (rows before c only, plus the target's own history):
  X = user x item clicks (labelled clicks before c + history clicks of events before c), M = user x item impressions.
  kc_*  item-item co-click cosine between the candidate and the event's own <= 20 history clicks (sum, max, mean)
  ue_*  user-kNN in exposure space: sum_u' sim_M(u, u') M[u', i]  and  sum_u' sim_M(u, u') X[u', i]
  ux    user-kNN in click space:     sum_u' sim_X(u, u') X[u', i]   (u's own row removed)
  plus raw counts (item CTR, user click rate, repeat counts, gaps). Slate-relative copies (minus slate max).
Learner: LightGBM binary on those columns.
Train: cutoffs T0 + 1, 2, 3 d, targets every event in [c, c + 1 d) before the VAL cutoff; val as of the VAL cutoff
(row order = data/pt2tsx24e_Rva.npy).  python r6b_q45_knn.py  -> data/q45knn_pva_bag.npy (+ data/q45knn_Rva.npy)
"""
import os
import time

import lightgbm as lgb
import numpy as np
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score

T0, DAY, NU, NI = 1737331200, 86400, 54456, 50000
CUT = T0 + int(os.environ.get("VAL_DAY", 4)) * DAY
F32 = np.float32
T = np.load("data/train.npz")
r_ev, r_user, r_item, r_click = T["r_ev"], T["r_user"], T["r_item"], T["r_click"]
e_ts, e_user, e_tb, h_off, h_item, h_ts = (T[k] for k in ("e_ts", "e_user", "e_tb", "h_off", "h_item", "h_ts"))
r_ts = e_ts[r_ev]
ro = np.argsort(r_ev, kind="stable").reshape(-1, 10)
Rva = np.load("data/pt2tsx24e_Rva.npy"); yva = r_click[Rva]
hl = np.diff(h_off)


def unit_rows(A):
    n = np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel()); return sp.diags(1 / np.maximum(n, 1e-9)) @ A


def mats(c):
    m = r_ts < c
    M = sp.csr_matrix((np.ones(m.sum(), F32), (r_user[m], r_item[m])), shape=(NU, NI)); M.data[:] = 1
    em = np.where(e_ts < c)[0]
    hu = np.repeat(e_user[em], hl[em])
    # history clicks of events before c (vectorised CSR gather)
    starts, lens = h_off[em], hl[em]
    pos = np.repeat(starts - np.r_[0, np.cumsum(lens)[:-1]], lens) + np.arange(lens.sum())
    hi = h_item[pos]
    mc = m & (r_click == 1)
    X = sp.csr_matrix((np.ones(len(hu) + mc.sum(), F32), (np.r_[hu, r_user[mc]], np.r_[hi, r_item[mc]])), shape=(NU, NI))
    X.data[:] = 1
    ni_imp = np.asarray(M.sum(0)).ravel(); ni_clk = np.bincount(r_item[mc], minlength=NI)
    nu_ev = np.bincount(r_user[m], minlength=NU) / 10; nu_clk = np.bincount(r_user[mc], minlength=NU)
    last = np.full(NU, -1, np.int64); np.maximum.at(last, r_user[m], r_ts[m])
    return M, X, ni_imp, ni_clk, nu_ev, nu_clk, last


def feats(c, evs):
    t0 = time.time()
    M, X, ni_imp, ni_clk, nu_ev, nu_clk, last = mats(c)
    XT = X.T.tocsr(); MT = M.T.tocsr()
    icx = np.asarray(X.sum(0)).ravel()
    Xi = unit_rows(XT)                               # items x users, unit rows: item-item cosine = Xi Xi^T
    Mu = unit_rows(M); Xu = unit_rows(X)             # user rows, unit: user-user cosine
    rows = ro[evs]; cand = r_item[rows]; u = e_user[evs]; n = len(evs)
    out = {k: np.zeros((n, 10), F32) for k in ("kc_sum", "kc_max", "kc_mean", "ue_m", "ue_x", "ux", "rep_h", "rep_m", "rep_x")}
    for s0 in range(0, n, 400):
        e = slice(s0, min(s0 + 400, n)); ev = evs[e]; m_ = len(ev)
        lens = hl[ev]; starts = h_off[ev]
        pos = np.repeat(starts - np.r_[0, np.cumsum(lens)[:-1]], lens) + np.arange(lens.sum())
        H = sp.csr_matrix((np.ones(len(pos), F32), (np.repeat(np.arange(m_), lens), h_item[pos])), shape=(m_, NI))
        H.data[:] = 1
        cf = cand[e].ravel(); rep = np.repeat(np.arange(m_), 10)
        # item-item co-click: per (event, history item, candidate) cosine
        Hc = H @ Xi                                   # m x users: sum of history-item user vectors
        out["kc_sum"][e] = np.asarray(Hc[rep].multiply(Xi[cf]).sum(1)).reshape(m_, 10)
        hcount = np.maximum(lens, 1)[:, None]; out["kc_mean"][e] = out["kc_sum"][e] / hcount
        # max over history items (loop over the <= 20 positions)
        mx = np.zeros((m_, 10), F32)
        for j in range(20):
            has = lens > j
            if not has.any():
                break
            hj = h_item[starts[has] + lens[has] - 1 - j]
            sim = np.asarray(Xi[np.repeat(hj, 10)].multiply(Xi[cand[e][has].ravel()]).sum(1)).reshape(-1, 10)
            mx[has] = np.maximum(mx[has], sim)
        out["kc_max"][e] = mx
        # user-kNN in exposure space and in click space (own row removed from the neighbour sums)
        uu = u[e]
        Sm = Mu[uu] @ Mu.T                            # m x users
        Sm = Sm - sp.csr_matrix((np.asarray(Sm[np.arange(m_), uu]).ravel(), (np.arange(m_), uu)), shape=Sm.shape)
        out["ue_m"][e] = np.asarray(Sm[rep].multiply(MT[cf]).sum(1)).reshape(m_, 10)
        out["ue_x"][e] = np.asarray(Sm[rep].multiply(XT[cf]).sum(1)).reshape(m_, 10)
        Sx = Xu[uu] @ Xu.T
        Sx = Sx - sp.csr_matrix((np.asarray(Sx[np.arange(m_), uu]).ravel(), (np.arange(m_), uu)), shape=Sx.shape)
        out["ux"][e] = np.asarray(Sx[rep].multiply(XT[cf]).sum(1)).reshape(m_, 10)
        out["rep_h"][e] = np.asarray(H[rep, cf]).reshape(m_, 10)
        out["rep_m"][e] = np.asarray(M[u[e][rep], cf]).reshape(m_, 10)
        out["rep_x"][e] = np.asarray(X[u[e][rep], cf]).reshape(m_, 10)
        if s0 % 20000 == 0:
            print(f"  cut {(c - T0) / DAY:.0f}d: {s0:,}/{n:,} events ({time.time() - t0:.0f}s)", flush=True)
    F = {k: v.ravel() for k, v in out.items()}
    for k in ("kc_sum", "kc_max", "ue_m", "ue_x", "ux"):
        v = out[k]; F[k + "_dmax"] = (v - v.max(1, keepdims=True)).ravel()
        F[k + "_rk"] = v.argsort(1).argsort(1).ravel().astype(F32)
    ci = cand.ravel()
    F["i_ctr"] = ((ni_clk[ci] + 0.06 * 50) / (ni_imp[ci] + 50)).astype(F32)
    F["i_imp"] = np.log1p(ni_imp[ci]).astype(F32); F["i_xc"] = np.log1p(icx[ci]).astype(F32)
    ur = lambda a: np.repeat(a, 10).astype(F32)
    F["u_ev"] = ur(np.log1p(nu_ev[u])); F["u_rate"] = ur((nu_clk[u] + 0.63 * 3) / (nu_ev[u] + 3))
    F["u_hl"] = ur(hl[evs]); F["u_xn"] = ur(np.log1p(np.asarray(X[u].sum(1)).ravel()))
    hts_last = np.where(hl[evs] > 0, h_ts[np.maximum(h_off[evs + 1] - 1, 0)], e_ts[evs] - 500 * 3600)
    hts_first = np.where(hl[evs] > 0, h_ts[np.minimum(h_off[evs], len(h_ts) - 1)], e_ts[evs] - 500 * 3600)
    F["u_gap_clk"] = ur(np.log1p((e_ts[evs] - hts_last) / 3600)); F["u_span"] = ur(np.log1p((e_ts[evs] - hts_first) / 3600))
    F["u_gap_imp"] = ur(np.log1p(np.where(last[u] > 0, (e_ts[evs] - last[u]) / 3600, 500)))
    F["tb"] = ur(e_tb[evs])
    F["i_ctr_dmax"] = (F["i_ctr"].reshape(-1, 10) - F["i_ctr"].reshape(-1, 10).max(1, keepdims=True)).ravel()
    cols = sorted(F); Xf = np.column_stack([F[k] for k in cols]).astype(F32)
    print(f"cut {(c - T0) / DAY:.0f}d: {n:,} events, {Xf.shape[1]} cols in {time.time() - t0:.0f}s", flush=True)
    return Xf, r_click[rows.ravel()], cols


Xs, ys = [], []
for d in (1, 2, 3):
    c = T0 + d * DAY
    evs = np.where((e_ts >= c) & (e_ts < min(c + DAY, CUT)))[0]
    X_, y_, cols = feats(c, evs); Xs.append(X_); ys.append(y_)
Xtr = np.concatenate(Xs); ytr = np.concatenate(ys); del Xs
va_ev = r_ev[Rva].reshape(-1, 10)[:, 0]
Xva, _, _ = feats(CUT, va_ev)
# feats() orders each event's rows as ro[e]; map to the Rva order
pos = {r: k for k, r in enumerate(ro[va_ev].ravel().tolist())}; perm = np.array([pos[r] for r in Rva.tolist()])
Xva = Xva[perm]
np.save("data/q45knn_Xva.npy", Xva); np.save("data/q45knn_Xtr.npy", Xtr); np.save("data/q45knn_ytr.npy", ytr)
open("data/q45knn_cols.txt", "w").write("\n".join(cols))
P = []
for s in range(int(os.environ.get("BAGS", 2))):
    prm = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, seed=s, verbose=-1, num_threads=int(os.environ.get("N_THREADS", 6)))
    b = lgb.train(prm, lgb.Dataset(Xtr, ytr), int(os.environ.get("ROUNDS", 600)))
    P.append(b.predict(Xva)); print(f"bag {s}: val AUC {roc_auc_score(yva, P[-1]):.5f}", flush=True)
p = np.mean(P, 0); print(f"q45knn val AUC {roc_auc_score(yva, p):.5f}")
imp = sorted(zip(b.feature_importance("gain"), cols), reverse=True)[:12]; print("top gain:", [c_ for _, c_ in imp])
np.save("data/q45knn_pva_bag.npy", p.astype(F32)); np.save("data/q45knn_Rva.npy", Rva)
print("saved data/q45knn_pva_bag.npy", flush=True)
