#!/usr/bin/env python3
"""Audience-view gate (idea from ATU's public log; our own code): item i is represented by the profiles of the users
who clicked it, C_i = A_i - 0.5 B_i (A = mean unit profile over pre-cutoff clicks of i, B = over pre-cutoff skips of
i); feature = cos(profile of the scored event, C_i). Profiles = mean of SVD item vectors over the event's history.
Residual gate over our VAL_DAY=4 production blend: logistic on probit(rank(base)) with vs without the new columns,
Result (1 Nov): DEAD. Base (sf_k24 bag + mnlsf_k20, 0.81333) -> 0.81330, -0.00003 [-0.00006, -0.00000]; alone AUC
aud 0.560, aud_dmax 0.576, audA_dmax 0.587. Our taste features already carry it.
2 folds by user, paired event bootstrap.   python audience_exp.py
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

DAY, T0 = 86400, 1737331200; c = T0 + 4 * DAY; K = 32; NU, NI = 54456, 50000
T = dict(np.load("data/train.npz"))
r_ts = T["e_ts"][T["r_ev"]]; nE = len(T["e_ts"])
Rva = np.load("data/s4_Rva.npy"); y = np.load("data/s4_yva.npy").astype(int)
base = rankdata(np.load("data/s4sf_k24_pva_bag.npy")) + rankdata(np.load("data/s4sf_k20_mnlsf_va_seed0.npy"))
assert np.array_equal(np.load("data/s4sf_k24_Rva.npy"), Rva)


def unit(A):
    return A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)


# item vectors: SVD of the (user x item) click matrix from pre-cutoff clicks and pre-cutoff history clicks
pre = r_ts < c; ck = pre & (T["r_click"] == 1)
ev_of_h = np.repeat(np.arange(nE), np.diff(T["h_off"]))
hm = T["h_ts"] < c
su = np.r_[T["r_user"][ck], T["e_user"][ev_of_h[hm]]]; si = np.r_[T["r_item"][ck], T["h_item"][hm]]
key = np.unique(su.astype(np.int64) * NI + si); M = sp.csr_matrix((np.ones(len(key), np.float32), (key // NI, key % NI)), (NU, NI))
r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
Mn = sp.diags(1 / np.maximum(r, 1) ** .5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** .5)
_, s, Vt = svds(Mn.astype(np.float64), k=K, random_state=0)
V = unit(Vt.T * np.sqrt(s)).astype(np.float32)

# event profiles: mean item vector over the event's own history (given with the event)
H = sp.csr_matrix((np.ones(len(ev_of_h), np.float32), (ev_of_h, T["h_item"])), (nE, NI))
P = unit(H @ V)

# audience vectors from pre-cutoff impressions (the scored val events are after c, so excluded)
ev = T["r_ev"][pre]; it = T["r_item"][pre]; cl = T["r_click"][pre] == 1
def mean_prof(m):
    S = sp.csr_matrix((np.ones(m.sum(), np.float32), (it[m], ev[m])), (NI, nE)) @ P
    return S / np.maximum(np.bincount(it[m], minlength=NI), 1)[:, None], np.bincount(it[m], minlength=NI)
A, nA = mean_prof(cl); B, nB = mean_prof(~cl)

vev = T["r_ev"][Rva]; vit = T["r_item"][Rva]; pv = P[vev]
F = {}
for nm, C in (("aud", A - 0.5 * B), ("audA", A), ("item", V)):
    f = (unit(C[vit]) * pv).sum(1); ff = f.reshape(-1, 10)
    F[nm] = f; F[nm + "_dmax"] = (ff - ff.max(1, keepdims=True)).ravel()
F["log_nA"] = np.log1p(nA[vit]).astype(np.float32)
for nm in F:
    print(f"  {nm:10s} alone AUC {roc_auc_score(y, F[nm]):.4f}")

z = norm.ppf((rankdata(base) - .5) / len(base))
users = T["r_user"][Rva]; fold = (users.astype(np.int64) * np.int64(2654435761) % 2**32) % 2 == 0
def oof(X):
    p = np.zeros(len(y))
    for f in (fold, ~fold):
        m = LogisticRegression(C=1.0, max_iter=500).fit(X[~f], y[~f]); p[f] = m.decision_function(X[f])
    return p
cols = ["aud", "aud_dmax", "audA", "audA_dmax", "log_nA"]
X0 = z[:, None]; X1 = np.column_stack([z] + [F[k] for k in cols])
p0, p1 = oof(X0), oof(X1)
print(f"base {roc_auc_score(y, p0):.5f}  +audience {roc_auc_score(y, p1):.5f}")
nEv = len(y) // 10; rng = np.random.default_rng(0)
d = []
for _ in range(200):
    rr = (rng.integers(0, nEv, nEv)[:, None] * 10 + np.arange(10)).ravel()
    d.append(roc_auc_score(y[rr], p1[rr]) - roc_auc_score(y[rr], p0[rr]))
print(f"delta {np.mean(d):+.5f} [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]")
