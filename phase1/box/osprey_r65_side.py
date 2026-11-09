#!/usr/bin/env python3
"""osprey R65: simulator side-channel hunt (real data, C4). Does any structure OUTSIDE the clicks predict a taste vector?
Truth-proxies: items with >= 40 deduped clicks < C4 (R25 vectors at C4); users with >= 30 clicks (unit centroid of their clicked R25 items).
Statistic per grouping (Rayleigh-type): S = sum_b |sum_{i in b} v_i|^2 / N; null = 200 random permutations of the group labels
(same group sizes); z = (S - mean_null) / sd_null. Groupings (all from data < C4):
  item first-seen time   (first impression or first history click), 20 / 100 quantile bins
  item exposure group    k-means K = 20 / 80 on the item exposure-SVD factors (r5b_expo-style, impressions < C4, popularity factor dropped)
  user first-seen time   (first event or first history click), 20 / 100 bins
  user exposure group    k-means K = 20 on the user exposure profile (mean exposure factor of the user's impressions < C4)
Plus neighbour tests: cos of items adjacent in first-seen order, and of a user's consecutive NEW items in history order, vs shuffled.
The competition says the ids are opaque identifiers not to be interpreted, so no id-structure groupings are used.
"""
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
C, NU, NI = 1737676800, 54456, 50000
T = np.load("data/train.npz"); E = np.load("data/eval.npz")
r_ev, r_user, r_item, r_click = T["r_ev"], T["r_user"].astype(np.int64), T["r_item"].astype(np.int64), T["r_click"]
e_ts = T["e_ts"]; pre = e_ts[r_ev] < C
hu = np.r_[np.repeat(T["e_user"], np.diff(T["h_off"])), np.repeat(E["e_user"], np.diff(E["h_off"]))].astype(np.int64)
hi = np.r_[T["h_item"], E["h_item"]].astype(np.int64); ht = np.r_[T["h_ts"], E["h_ts"]]; hk = ht < C
ck = pre & (r_click == 1)
cu = np.r_[hu[hk], r_user[ck]]; ci = np.r_[hi[hk], r_item[ck]]; ct = np.r_[ht[hk], e_ts[r_ev[ck]]]
o = np.lexsort((ct, cu)); cu, ci, ct = cu[o], ci[o], ct[o]
first = np.r_[True, (cu[1:] != cu[:-1]) | (ci[1:] != ci[:-1])]
# dedupe keeping the FIRST time each (user, item) was clicked (sorted by user, then time; need per (u,i) first)
key = cu * NI + ci; _, fidx = np.unique(key, return_index=True)
du, di, dt = cu[fidx], ci[fidx], ct[fidx]
V = np.load(f"box/work/k24/sphfit_c{C}_k24_r25g.npy").astype(np.float64); V /= np.linalg.norm(V, axis=1, keepdims=True)
nci = np.bincount(di, minlength=NI); ncu = np.bincount(du, minlength=NU)
UI = np.flatnonzero(nci >= 40); UU = np.flatnonzero(ncu >= 30)
Uc = np.zeros((NU, 8)); np.add.at(Uc, du, V[di]); Uc /= np.linalg.norm(Uc, axis=1, keepdims=True) + 1e-12
say(f"truth-proxies: {len(UI):,} items >= 40 clicks, {len(UU):,} users >= 30 clicks")
rng = np.random.default_rng(65)


def ztest(X, g, B=200):
    g = np.unique(g, return_inverse=True)[1]; K = g.max() + 1

    def S(lab):
        M = np.zeros((K, X.shape[1])); np.add.at(M, lab, X); return (M ** 2).sum() / len(X)
    s0 = S(g); null = np.array([S(rng.permutation(g)) for _ in range(B)])
    return s0, (s0 - null.mean()) / null.std()


def qbins(x, k):
    return np.minimum((np.argsort(np.argsort(x, kind="stable")) * k) // len(x), k - 1)


# first-seen times
imp_first_i = np.full(NI, np.iinfo(np.int64).max); np.minimum.at(imp_first_i, r_item[pre], e_ts[r_ev[pre]])
clk_first_i = np.full(NI, np.iinfo(np.int64).max); np.minimum.at(clk_first_i, di, dt)
fs_i = np.minimum(imp_first_i, clk_first_i)
ev_first_u = np.full(NU, np.iinfo(np.int64).max); m_ = e_ts < C; np.minimum.at(ev_first_u, T["e_user"][m_].astype(np.int64), e_ts[m_])
clk_first_u = np.full(NU, np.iinfo(np.int64).max); np.minimum.at(clk_first_u, du, dt)
fs_u = np.minimum(ev_first_u, clk_first_u)
# exposure SVD (impressions < C4, deduped user-item, row/col ^0.5 as r5b_expo)
k_ = np.unique(r_user[pre] * NI + r_item[pre]); Lu, Li = k_ // NI, k_ % NI
M = sp.csr_matrix((np.ones(len(Lu), np.float32), (Lu, Li)), shape=(NU, NI))
rr = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
Mn = sp.diags(1 / np.maximum(rr, 1) ** 0.5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** 0.5)
Uf, s, Vt = svds(Mn.astype(np.float64), k=24, random_state=0); od = np.argsort(-s)
Fi = (Vt[od].T * np.sqrt(s[od]))[:, 1:]; Fu = (Uf[:, od] * np.sqrt(s[od]))[:, 1:]          # drop the popularity factor
Fi /= np.linalg.norm(Fi, axis=1, keepdims=True) + 1e-12; Fu /= np.linalg.norm(Fu, axis=1, keepdims=True) + 1e-12
say("exposure SVD done")


def kmeans(X, K, it=20):
    Cn = X[rng.choice(len(X), K, replace=False)].copy()
    for _ in range(it):
        a = np.argmax(X @ Cn.T, 1)
        for k in range(K):
            if (a == k).any():
                c = X[a == k].sum(0); Cn[k] = c / (np.linalg.norm(c) + 1e-12)
    return np.argmax(X @ Cn.T, 1)


rows = []
Xi, Xu = V[UI], Uc[UU]
for k in (20, 100):
    rows.append((f"item first-seen time, {k} bins", *ztest(Xi, qbins(fs_i[UI], k))))
for k in (20, 80):
    rows.append((f"item exposure group, k-means {k}", *ztest(Xi, kmeans(Fi[UI], k))))
for k in (20, 100):
    rows.append((f"user first-seen time, {k} bins", *ztest(Xu, qbins(fs_u[UU], k))))
rows.append(("user exposure group, k-means 20", *ztest(Xu, kmeans(Fu[UU], 20))))
# control: a real taste grouping (k-means on the vectors themselves) shows what a strong z looks like
rows.append(("CONTROL item taste k-means 20 (must be huge)", *ztest(Xi, kmeans(Xi, 20))))
print("\n  grouping                                         S        z")
for nm, s0, z in rows:
    print(f"  {nm:46s} {s0:7.4f}  {z:+7.1f}")
# neighbour tests
o = np.argsort(fs_i[UI], kind="stable"); A = Xi[o]; adj = (A[1:] * A[:-1]).sum(1).mean()
sh = np.array([(A[p][1:] * A[p][:-1]).sum(1).mean() for p in (rng.permutation(len(A)) for _ in range(200))])
print(f"\n  items adjacent in first-seen order: mean cos {adj:+.4f} vs shuffled {sh.mean():+.4f} (sd {sh.std():.4f}) z {(adj - sh.mean()) / sh.std():+.1f}")
sel = np.isin(du, UU); su, si, st = du[sel], di[sel], dt[sel]; oo = np.lexsort((st, su)); su, si = su[oo], si[oo]
same = su[1:] == su[:-1]; c_adj = (V[si[1:]] * V[si[:-1]]).sum(1)[same].mean()
nul = []
for _ in range(50):
    p = np.arange(len(su)); bnd = np.flatnonzero(np.r_[True, su[1:] != su[:-1], True])
    for a_, b_ in zip(bnd[:-1], bnd[1:]):
        p[a_:b_] = a_ + rng.permutation(b_ - a_)
    s2 = si[p]; nul.append((V[s2[1:]] * V[s2[:-1]]).sum(1)[same].mean())
nul = np.array(nul)
print(f"  a user's consecutive NEW items (history order): mean cos {c_adj:+.4f} vs within-user shuffled {nul.mean():+.4f} (sd {nul.std():.4f}) z {(c_adj - nul.mean()) / nul.std():+.1f}")
print("R65_DONE")
