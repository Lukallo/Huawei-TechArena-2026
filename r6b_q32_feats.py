#!/usr/bin/env python3
"""Q32 + Q33 columns for the VAL_DAY=4 rows of pt2tsf20_Rva, all in the production Q11 basis at c4
(r5l_q23_common.expo_state; e_u asserted equal to Q11 ex_cos). Output data/r6b_q32_va.npz.

Q32 (click-reactive exposure profile), per recency half-life h in {3, 10, 30} slates:
  e^(h) = (sum_k w_k * sum f(slate k) + sum f(own slate)) / (10 sum_k w_k + 10),  w_k = exp(-k/h), k = recency rank of
  the user's pre-c4 slates (0 = newest); columns q32_h{h}_cos (as ex_cos), _dcos (minus ex_cos), _b1 (dot dims 1-8),
  _b9 (dims 9-23), each dot with _dmax. Click-boosted e^c = e_u + lam * mean f(last 5 pre-c4 clicks), lam 0.1 / 0.3:
  q32_c{lam}_cos/_dcos/_cos_dmax. Recent group share q32_grp5 = log share of the candidate's group in the last 5 slates
  minus log share over all pre-c4 slates (Q23 k-means groups, K=20).
Q33 (choice side of the click reaction): q33_n5 (last-5 clicks in the candidate's group), q33_last (last click same
  group), q33_dec (group count decayed exp(-k/5) over click recency rank k), q33_fcos (max cos in the impression basis
  to the last 5 clicked items), q33_fcos1 (last click), each with _dmax.
Leak: pre-c4 slates (train rows with event time < c4, labels never read), the scored slate, pre-c4 clicks
(history entries with h_ts < c4; deduplicated (user, item, ts)). No later slate of any user.
"""
import time

import numpy as np
from sklearn.cluster import KMeans

from r5b_expo import exposure_feats, first_event_mask  # noqa: F401  (definition reference)
from r5l_q23_common import DAY, F32, NI, NU, T0, expo_state, unit

t0 = time.time(); say = lambda *x: print(f"[{time.time() - t0:5.0f}s]", *x, flush=True)
KG = 20; C4 = T0 + 4 * DAY
T = np.load("data/train.npz")
r_ev = T["r_ev"]; e_ts = T["e_ts"]; r_ts = e_ts[r_ev]
R = np.load("data/pt2tsf20_Rva.npy"); u = T["r_user"][R].astype(np.int64); it = T["r_item"][R].astype(np.int64)
assert (r_ts[R] >= C4).all()
S = expo_state(T, r_ts, C4, u, it)
Fi, eu = S["Fi"], S["eu"]
Q11 = dict(np.load("data/r5l_q23_q11_va.npz"))
e1n = np.linalg.norm(eu[:, 1:], axis=1) + 1e-9
excos = (eu[:, 1:] * Fi[it, 1:]).sum(1) / e1n
assert np.abs(excos - Q11["ex_cos"]).max() < 1e-4
say("basis matches Q11 ex_cos")
F = {}
dmax = lambda v: (v.reshape(-1, 10) - v.reshape(-1, 10).max(1, keepdims=True)).ravel().astype(F32)
fi = Fi[it]


def add_profile(tag, e):
    en = np.linalg.norm(e[:, 1:], axis=1) + 1e-9
    c = (e[:, 1:] * fi[:, 1:]).sum(1) / en
    F[f"{tag}_cos"] = c.astype(F32); F[f"{tag}_cos_dmax"] = dmax(c); F[f"{tag}_dcos"] = (c - excos).astype(F32)
    for nm, a, b in (("b1", 1, 9), ("b9", 9, 24)):
        v = (e[:, a:b] * fi[:, a:b]).sum(1); F[f"{tag}_{nm}"] = v.astype(F32); F[f"{tag}_{nm}_dmax"] = dmax(v)


# ---- pre-c4 slates: per-event sum of f, recency rank per user
pre_rows = np.flatnonzero(r_ts < C4)
ev_pre = np.unique(r_ev[pre_rows])
evsum = np.zeros((len(e_ts), Fi.shape[1]), F32)
np.add.at(evsum, r_ev[pre_rows], Fi[T["r_item"][pre_rows]])
eu_pre = T["e_user"][ev_pre].astype(np.int64); ts_pre = e_ts[ev_pre]
o = np.lexsort((-ts_pre, eu_pre)); ev_pre, eu_pre, ts_pre = ev_pre[o], eu_pre[o], ts_pre[o]
st = np.r_[0, np.flatnonzero(eu_pre[1:] != eu_pre[:-1]) + 1]
rk = np.arange(len(ev_pre)) - np.repeat(st, np.diff(np.r_[st, len(ev_pre)]))
own = fi.reshape(-1, 10, Fi.shape[1]).sum(1); own = np.repeat(own, 10, 0)
for h in (3.0, 10.0, 30.0):
    w = np.exp(-rk / h).astype(F32)
    M = np.zeros((NU, Fi.shape[1]), F32); np.add.at(M, eu_pre, w[:, None] * evsum[ev_pre])
    ws = np.bincount(eu_pre, weights=w, minlength=NU).astype(F32)
    add_profile(f"q32_h{h:g}", (M[u] + own) / (10 * ws[u] + 10)[:, None])
say("recency profiles")

# ---- pre-c4 clicks, newest first per user
hev = np.repeat(np.arange(len(e_ts)), np.diff(T["h_off"])); hts = T["h_ts"]; mh = hts < C4
K3 = np.unique(np.stack([T["e_user"][hev[mh]].astype(np.int64), T["h_item"][mh].astype(np.int64), hts[mh]], 1), axis=0)
del hev
o = np.lexsort((-K3[:, 2], K3[:, 0])); cu, ci = K3[o, 0], K3[o, 1]
cst = np.r_[0, np.flatnonzero(cu[1:] != cu[:-1]) + 1]
crk = np.arange(len(cu)) - np.repeat(cst, np.diff(np.r_[cst, len(cu)]))
say(f"pre-c4 clicks {len(cu):,}")
l5 = crk < 5
C5 = np.zeros((NU, Fi.shape[1]), F32); np.add.at(C5, cu[l5], Fi[ci[l5]])
n5 = np.bincount(cu[l5], minlength=NU).astype(F32)
cm = C5 / np.maximum(n5, 1)[:, None]
for lam in (0.1, 0.3):
    e = eu + lam * cm[u]
    en = np.linalg.norm(e[:, 1:], axis=1) + 1e-9; c = (e[:, 1:] * fi[:, 1:]).sum(1) / en
    F[f"q32_c{lam:g}_cos"] = c.astype(F32); F[f"q32_c{lam:g}_cos_dmax"] = dmax(c); F[f"q32_c{lam:g}_dcos"] = (c - excos).astype(F32)

# ---- groups (Q23 definition)
ni = S["ni"]; G = unit(Fi[:, 1:])
km = KMeans(KG, n_init=3, random_state=0).fit(G[np.argsort(-ni)[:8000], :19]); Cn = unit(km.cluster_centers_)
lab = (G[:, :19] @ Cn.T).argmax(1); lab[ni == 0] = -1
q23 = dict(np.load("data/r5l_q23_va.npz"))
say(f"group labels agree with Q23 g_grp on val rows: {(lab[it] == q23['g_grp']).mean():.4f}")
gi = lab[it]
# recent-5-slate group share vs all pre-c4 slates
pr_u = T["r_user"][pre_rows].astype(np.int64); pr_g = lab[T["r_item"][pre_rows]]
rank_of_ev = np.full(len(e_ts), 10 ** 9, np.int64); rank_of_ev[ev_pre] = rk
pr_rk = rank_of_ev[r_ev[pre_rows]]
okg = pr_g >= 0
n_all = np.bincount(pr_u[okg] * KG + pr_g[okg], minlength=NU * KG).astype(np.float64)
rec = okg & (pr_rk < 5)
n_rec = np.bincount(pr_u[rec] * KG + pr_g[rec], minlength=NU * KG).astype(np.float64)
N_all = np.bincount(pr_u[okg], minlength=NU)[u]; N_rec = np.bincount(pr_u[rec], minlength=NU)[u]
F["q32_grp5"] = (np.log((n_rec[u * KG + gi] + 0.5) / (N_rec + 10)) - np.log((n_all[u * KG + gi] + 0.5) / (N_all + 10))).astype(F32)
F["q32_grp5_dmax"] = dmax(F["q32_grp5"])

# ---- Q33 click-recency columns
cg = lab[ci]
n5g = np.bincount(cu[l5 & (cg >= 0)] * KG + cg[l5 & (cg >= 0)], minlength=NU * KG)
F["q33_n5"] = n5g[u * KG + gi].astype(F32)
lastg = np.full(NU, -2, np.int64); lastg[cu[crk == 0]] = cg[crk == 0]
F["q33_last"] = (lastg[u] == gi).astype(F32)
dec = np.bincount(cu[cg >= 0] * KG + cg[cg >= 0], weights=np.exp(-crk[cg >= 0] / 5.0), minlength=NU * KG)
F["q33_dec"] = dec[u * KG + gi].astype(F32)
# max cos to the last 5 clicked items and to the last click (impression basis, dims 1..23)
Gn = unit(Fi[:, 1:])
idx5 = np.full((NU, 5), -1, np.int64); idx5[cu[l5], crk[l5]] = ci[l5]
mx = np.full(len(u), np.nan, F32); c1 = np.full(len(u), np.nan, F32)
for j in range(5):
    h_ = idx5[u, j]; m = h_ >= 0
    v = (Gn[h_[m]] * Gn[it[m]]).sum(1)
    mx[m] = np.fmax(mx[m], v)
    if j == 0:
        c1[m] = v
F["q33_fcos"] = mx; F["q33_fcos1"] = c1
for k in ("q33_n5", "q33_dec", "q33_fcos", "q33_fcos1"):
    v = np.nan_to_num(F[k], nan=-2.0); F[k + "_dmax"] = dmax(v)
np.savez("data/r6b_q32_va.npz", **F)

y = np.load("data/pt2tsf20_yva.npy").astype(np.float64)
from r5l_q26_resid import within_auc  # noqa: E402
print(f"  {'ex_cos (Q11)':18s} within {within_auc(y, excos):.5f}")
for k in sorted(F):
    if k.endswith("_dmax"):
        continue
    print(f"  {k:18s} within {within_auc(y, np.nan_to_num(F[k], nan=-9)):.5f}")
say("wrote data/r6b_q32_va.npz", len(F), "columns")
