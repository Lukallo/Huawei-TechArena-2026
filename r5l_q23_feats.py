#!/usr/bin/env python3
"""Q23 columns (two-level exposure) + the Q11 exposure columns, for the VAL_DAY=4 rows of pt2tsf20_Rva.
Output: data/r5l_q23_va.npz (Q23 columns, prefix g_) and data/r5l_q23_q11_va.npz (Q11's 38 columns, as production).

Q23 columns, all from the Q11 basis at c4 (base impressions < c4 + the val slates; labels never read):
  g_grp       hard k-means label (K=20 on the 8000 most-shown items, dims 1..19 of the unit 23-d rows), categorical
  g_lpi       E[log pi_u(g(i))] under Dirichlet(5 p(g) + n_u), n_u = pre-c4 impressions + own slate + pre-c4 clicks
  g_lpi_rel   g_lpi - log p(g);  g_lpi_dmax (event max-subtracted)
  g_exgrp     e_u . m_g (group level),  g_exwin = e_u . (f_i - m_g) (within-group tilt), + cosine-normalised and dmax
  g_nsame     own-slate count of the item's group (self included)
  g_cosg      cos(f_i, m_g): how typical the item is of its group (assignment confidence)
"""
import time

import numpy as np
from scipy.special import digamma
from sklearn.cluster import KMeans

from r5b_expo import exposure_feats, first_event_mask
from r5l_q23_common import DAY, F32, NI, NU, T0, expo_state, unit

t0 = time.time(); say = lambda *x: print(f"[{time.time() - t0:5.0f}s]", *x, flush=True)
K = 20; C4 = T0 + 4 * DAY
T = np.load("data/train.npz")
r_ts = T["e_ts"][T["r_ev"]]
R = np.load("data/pt2tsf20_Rva.npy"); u = T["r_user"][R].astype(np.int64); it = T["r_item"][R].astype(np.int64)
ts = r_ts[R]; assert (ts >= C4).all()
fm = first_event_mask(u, ts); assert fm.all()

Q11 = exposure_feats(T["r_user"][r_ts < C4], T["r_item"][r_ts < C4], u, it, fm)
np.savez("data/r5l_q23_q11_va.npz", **Q11); say("Q11 columns", len(Q11))

S = expo_state(T, r_ts, C4, u, it)
Fi, eu, ni = S["Fi"], S["eu"], S["ni"]
excos = (eu[:, 1:] * Fi[it, 1:]).sum(1) / (np.linalg.norm(eu[:, 1:], axis=1) + 1e-9)
assert np.abs(excos - Q11["ex_cos"]).max() < 1e-4, "state differs from the Q11 definition"
say("basis matches Q11 ex_cos")

G = unit(Fi[:, 1:])
km = KMeans(K, n_init=3, random_state=0).fit(G[np.argsort(-ni)[:8000], :19]); Cn = unit(km.cluster_centers_)
lab = (G[:, :19] @ Cn.T).argmax(1); lab[ni == 0] = -1
assert (lab[it] >= 0).all()
w = ni.astype(np.float64)
mg = np.stack([(w[lab == g, None] * Fi[lab == g, 1:]).sum(0) / w[lab == g].sum() for g in range(K)]).astype(F32)
pg = np.bincount(lab[S["bi"]], minlength=K + 1)[:K].astype(np.float64); pg /= pg.sum()
say("group sizes (items)", np.bincount(lab[lab >= 0], minlength=K).tolist())
say("p(g)", np.round(pg, 3).tolist())

# per-user group counts: base impressions + own slate + pre-cutoff clicks (warm-up / history), labels never read
bu, bi = S["bu"], S["bi"]
lb = lab[bi]; ok = lb >= 0
Nug = np.zeros((NU, K)); np.add.at(Nug, (bu[ok], lb[ok]), 1.0)
ue = u.reshape(-1, 10)[:, 0]; ls = lab[it].reshape(-1, 10)
own = np.zeros((len(ue), K)); np.add.at(own, (np.repeat(np.arange(len(ue)), 10), ls.ravel()), 1.0)
hev = np.repeat(np.arange(len(T["e_ts"])), np.diff(T["h_off"])); hts = T["h_ts"]; mh = hts < C4
hk = np.unique(T["e_user"][hev[mh]].astype(np.int64) * NI + T["h_item"][mh]); del hev
hl = lab[hk % NI]; okh = hl >= 0
Nug[hk[okh] // NI, hl[okh]] += 1.0
N = Nug[ue] + own                                                  # (events, K)
alpha = 5.0 * pg
Elog = digamma(alpha[None] + N) - digamma(alpha.sum() + N.sum(1, keepdims=True))
g_ = ls
F = {}
lpi = np.take_along_axis(Elog, g_, 1)
F["g_grp"] = g_.ravel().astype(F32)
F["g_lpi"] = lpi.ravel().astype(F32)
F["g_lpi_rel"] = (lpi - np.log(pg)[g_]).ravel().astype(F32)
F["g_lpi_dmax"] = (lpi - lpi.max(1, keepdims=True)).ravel().astype(F32)
e1 = eu[:, 1:]; en = np.linalg.norm(e1, axis=1) + 1e-9
grp = (e1 * mg[lab[it]]).sum(1); win = (e1 * (Fi[it, 1:] - mg[lab[it]])).sum(1)
for nm, v in (("g_exgrp", grp), ("g_exwin", win), ("g_exgrp_c", grp / en), ("g_exwin_c", win / en)):
    F[nm] = v.astype(F32); vv = v.reshape(-1, 10); F[nm + "_dmax"] = (vv - vv.max(1, keepdims=True)).ravel().astype(F32)
F["g_nsame"] = (ls[:, :, None] == ls[:, None, :]).sum(2).ravel().astype(F32)
F["g_cosg"] = (unit(Fi[it, 1:]) * unit(mg)[lab[it]]).sum(1).astype(F32)
np.savez("data/r5l_q23_va.npz", **F)
y = np.load("data/pt2tsf20_yva.npy").reshape(-1, 10)
okev = (y.sum(1) == 1)
for k in sorted(F):
    v = F[k].reshape(-1, 10)[okev]; sc = v[y[okev] == 1][:, None]
    print(f"  {k:14s} standalone within {(((v < sc).sum(1) + 0.5 * ((v == sc).sum(1) - 1)) / 9).mean():.4f}")
v = Q11["ex_cos"].reshape(-1, 10)[okev]; sc = v[y[okev] == 1][:, None]
print(f"  {'ex_cos (Q11)':14s} standalone within {(((v < sc).sum(1) + 0.5 * ((v == sc).sum(1) - 1)) / 9).mean():.4f}")
say("wrote data/r5l_q23_va.npz")
