#!/usr/bin/env python3
"""osprey R64 step 0: are users MULTI-INTEREST? Direct structural diagnostic on real val (C4) before the R6 NLL harness.
If a user has one taste vector u and clicks follow exp(b u.v) (vMF-like), the centroid of their clicked items is (near) sufficient,
and no score built from the individual history items beats cos(centroid, v) within the slate beyond noise. If users have several
interests, a mixture score does. Scores per candidate v (item vectors = R25 at C4, clicks < C4 deduped (user, item)):
  cen        cos(unit mean of the clicked items, v)
  ker(b)     log mean_h exp(b cos(v_h, v))   (kernel / mixture over single history items, b = 2, 5, 10)
  kmK        max_k cos(c_k, v), per-user spherical k-means, K = 2 (users >= 6 clicks) / 3 (>= 9), else = cen
  kmK_w      log sum_k (n_k / n) exp(5 cos(c_k, v))  (size-weighted interests)
Metric: within-slate AUC (pos-anchored, clicked events of the pool val rows), on all candidates and on NON-repeat candidates (the
candidate not among the user's clicks < C4, so the trivial cos(v_h, v) = 1 match is excluded), by the user's click count bin.
Repeat at C3 (CUT=1737590400, val rows of day 3 events) with CUT=C3.
"""
import os
import time

import numpy as np
import pandas as pd

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
C = int(os.environ.get("CUT", 1737676800)); NU, NI = 54456, 50000
VF = os.environ.get("VFILE", f"box/work/k24/sphfit_c{C}_k24_r25g.npy")
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
r_ev, r_user, r_item, r_click = T["r_ev"], T["r_user"].astype(np.int64), T["r_item"].astype(np.int64), T["r_click"]
e_ts = T["e_ts"]
if C == 1737676800:
    vri = Z["va_rowidx"]; y = Z["y_va"].astype(int)
else:                                                                     # day-3 frame: first events of each user in [C3, C4)
    m = (e_ts >= C) & (e_ts < C + 86400); evs = np.flatnonzero(m)
    fu = pd.Series(evs).groupby(T["e_user"][evs]).first().values
    vri = np.flatnonzero(np.isin(r_ev, fu)); y = r_click[vri].astype(int)
assert e_ts[r_ev[vri]].min() >= C
hu = np.r_[np.repeat(T["e_user"], np.diff(T["h_off"])), np.repeat(E["e_user"], np.diff(E["h_off"]))].astype(np.int64)
hi = np.r_[T["h_item"], E["h_item"]].astype(np.int64); ht = np.r_[T["h_ts"], E["h_ts"]]
ck = (r_click == 1) & (e_ts[r_ev] < C)
cu = np.r_[hu[ht < C], r_user[ck]]; ci = np.r_[hi[ht < C], r_item[ck]]
key = np.unique(cu * NI + ci); cu, ci = key // NI, key % NI                 # deduped (user, item), sorted by user
assert ht[ht < C].max() < C
V = np.load(VF).astype(np.float64); V /= np.linalg.norm(V, axis=1, keepdims=True)
nck = np.bincount(cu, minlength=NU); off = np.r_[0, np.cumsum(nck)]
say(f"cut {C}: {len(cu):,} deduped clicks, val rows {len(vri):,}; V {VF}")
U = np.zeros((NU, 8)); np.add.at(U, cu, V[ci]); Ucen = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-12)

vu, vi = r_user[vri], r_item[vri]; n = len(vri)
S = {"cen": np.einsum("ij,ij->i", Ucen[vu], V[vi])}
# kernel scores: expand each val row over its user's clicks
cnt = nck[vu]; rep = np.repeat(np.arange(n), cnt)
hidx = np.concatenate([np.arange(off[u], off[u + 1]) for u in vu]) if n else np.array([], int)
cosh = np.einsum("ij,ij->i", V[ci[hidx]], V[vi[rep]])
isrep = np.zeros(n, bool); np.logical_or.at(isrep, rep, ci[hidx] == vi[rep])
for b in (2, 5, 10):
    acc = np.zeros(n); np.add.at(acc, rep, np.exp(b * (cosh - 1)))
    S[f"ker{b}"] = np.where(cnt > 0, np.log(np.maximum(acc, 1e-300) / np.maximum(cnt, 1)) + b, 0.0)
say("kernel scores done")


def skm(X, K, it=15, seed=0):
    r = np.random.default_rng(seed); Cn = X[r.choice(len(X), K, replace=False)]
    for _ in range(it):
        a = np.argmax(X @ Cn.T, 1)
        for k in range(K):
            if (a == k).any():
                c = X[a == k].sum(0); Cn[k] = c / (np.linalg.norm(c) + 1e-12)
    a = np.argmax(X @ Cn.T, 1); return Cn, np.bincount(a, minlength=K)


users = np.unique(vu); CK = {}
for u in users:
    X = V[ci[off[u]:off[u + 1]]]
    if len(X) >= 9:
        CK[u] = skm(X, 3)
    elif len(X) >= 6:
        CK[u] = skm(X, 2)
say(f"k-means for {len(CK):,} of {len(users):,} val users")
km = S["cen"].copy(); kmw = 5 * S["cen"].copy()
for j in range(n):
    u = vu[j]
    if u in CK:
        Cn, nk = CK[u]; c = Cn @ V[vi[j]]; km[j] = c.max(); kmw[j] = np.log((nk / nk.sum() * np.exp(5 * c)).sum())
S["km"] = km; S["km_w"] = kmw
say("k-means scores done")

Y = y.reshape(-1, 10); clicked = Y.sum(1) == 1; un = nck[vu.reshape(-1, 10)[:, 0]]; R_ = isrep.reshape(-1, 10)


def wauc(s, keep=None):
    S_ = s.reshape(-1, 10).astype(float); h = clicked.copy()
    if keep is not None:
        h &= keep
    S_, Yv = S_[h], Y[h]; ps = (S_ * Yv).sum(1, keepdims=True)
    msk = np.ones_like(S_, bool) if keep is None else ~R_[h] | (Yv == 1)
    neg = msk & (Yv == 0); nn = neg.sum(1)
    w = ((S_ < ps) & neg).sum(1) + 0.5 * ((S_ == ps) & neg).sum(1)
    ok = nn > 0; return float((w[ok] / nn[ok]).mean()), int(ok.sum())


nonrep = ~(R_ & (Y == 1)).any(1)                                          # events whose clicked item is NOT a repeat
bins = [(1, 6), (6, 9), (9, 21), (21, 51), (51, 10 ** 6)]
print(f"\nwithin-slate AUC, clicked events, non-repeat clicked item, repeat negatives masked (cut {C})")
hdr = "score    " + "".join(f"  n{lo}-{hi if hi < 10**6 else 'inf':>4}" for lo, hi in bins) + "     all"
print(hdr)
base = {}
for k, s in S.items():
    row = []
    for lo, hi in bins:
        a, m_ = wauc(s, nonrep & (un >= lo) & (un < hi)); row.append((a, m_))
    a, m_ = wauc(s, nonrep & (un >= 1)); row.append((a, m_))
    if k == "cen":
        base = row
    print(f"{k:8s} " + "".join(f"  {a:.4f}{'' if k == 'cen' else f'({a - b[0]:+.4f})'}" for (a, _), b in zip(row, base)))
print("events per bin: " + " ".join(str(m_) for _, m_ in base))
print("R64_STEP0_DONE")
