#!/usr/bin/env python3
"""Q25 step 1: two-level group-posterior exposure columns (Q23 definitions) for the tsn24 net cache rows, at each
row's own cutoff, appended to the Q11 exposure matrix: data/r6b_q25_expo_spec_{tr,va}.npy (float16; columns =
r5b_expo_cols.txt + G_COLS). Val rows at c4; train rows per block d at T0 + d DAY (as r5b_expo_dump.py).

Leak (as Q11/Q23): base impressions = train rows with event time < c (labels never read) + the first target event's
own slate per user; group counts add pre-c clicks (history entries with h_ts < c); nothing after c from any user.
  python r6b_q25_dump.py      (FINAL=1 also writes final_tr / final_ev on the final cache rows)
"""
import os
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from scipy.special import digamma
from sklearn.cluster import KMeans

from r5b_expo import first_event_mask

NU, NI, K, KG = 54456, 50000, 24, 20
T0, DAY = 1737331200, 86400
F32 = np.float32
G_COLS = ["g_lpi", "g_lpi_rel", "g_lpi_dmax", "g_exwin", "g_exwin_dmax", "g_nsame"]
unit = lambda A: A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)
t0 = time.time(); say = lambda *x: print(f"[{time.time() - t0:5.0f}s]", *x, flush=True)
T = dict(np.load("data/train.npz")); r_ts = T["e_ts"][T["r_ev"]]
hev = np.repeat(np.arange(len(T["e_ts"])), np.diff(T["h_off"]))
h_u = T["e_user"][hev].astype(np.int64); del hev


def group_feats(c, tu, ti, tts, pw=0.5):
    tu = tu.astype(np.int64); ti = ti.astype(np.int64)
    fm = first_event_mask(tu, tts)
    m = r_ts < c; bu = T["r_user"][m].astype(np.int64); bi = T["r_item"][m].astype(np.int64)
    su = np.r_[bu, tu[fm]]; si = np.r_[bi, ti[fm]]
    key = np.unique(su * NI + si); Lu, Li = key // NI, key % NI; del key
    M = sp.csr_matrix((np.ones(len(Lu), F32), (Lu, Li)), shape=(NU, NI)); del Lu, Li
    r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
    Mn = sp.diags(1 / np.maximum(r, 1) ** pw) @ M @ sp.diags(1 / np.maximum(cc, 1) ** pw)
    _, s, Vt = svds(Mn.astype(np.float64), k=K, random_state=0); del M, Mn
    o = np.argsort(-s); Fi = unit(Vt[o].T * np.sqrt(s[o])).astype(F32)
    nb = np.bincount(bu, minlength=NU).astype(F32)
    Pb = np.zeros((NU, K), F32); np.add.at(Pb, bu, Fi[bi])
    own = Fi[ti].reshape(-1, 10, K).sum(1)
    eu = (Pb[tu] + np.repeat(own, 10, 0)) / (nb[tu] + 10)[:, None]          # = r5b_expo.exposure_feats e_u
    ni = np.bincount(si, minlength=NI)
    G = unit(Fi[:, 1:])
    km = KMeans(KG, n_init=3, random_state=0).fit(G[np.argsort(-ni)[:8000], :19]); Cn = unit(km.cluster_centers_)
    lab = (G[:, :19] @ Cn.T).argmax(1); lab[ni == 0] = -1
    assert (lab[ti] >= 0).all()
    w = ni.astype(np.float64)
    mg = np.stack([(w[lab == g, None] * Fi[lab == g, 1:]).sum(0) / max(w[lab == g].sum(), 1e-9) for g in range(KG)]).astype(F32)
    pg = np.bincount(lab[bi][lab[bi] >= 0], minlength=KG).astype(np.float64) + 1.0; pg /= pg.sum()
    lb = lab[bi]; ok = lb >= 0
    Nug = np.zeros((NU, KG)); np.add.at(Nug, (bu[ok], lb[ok]), 1.0)
    mh = T["h_ts"] < c
    hk = np.unique(h_u[mh] * NI + T["h_item"][mh]); hl = lab[hk % NI]; okh = hl >= 0
    np.add.at(Nug, (hk[okh] // NI, hl[okh]), 1.0)
    ue = tu.reshape(-1, 10)[:, 0]; ls = lab[ti].reshape(-1, 10)
    ownc = np.zeros((len(ue), KG)); np.add.at(ownc, (np.repeat(np.arange(len(ue)), 10), ls.ravel()), 1.0)
    N = Nug[ue] + ownc; alpha = 5.0 * pg
    Elog = digamma(alpha[None] + N) - digamma(alpha.sum() + N.sum(1, keepdims=True))
    lpi = np.take_along_axis(Elog, ls, 1)
    win = (eu[:, 1:] * (Fi[ti, 1:] - mg[lab[ti]])).sum(1).reshape(-1, 10)
    F = {"g_lpi": lpi, "g_lpi_rel": lpi - np.log(pg)[ls], "g_lpi_dmax": lpi - lpi.max(1, keepdims=True),
         "g_exwin": win, "g_exwin_dmax": win - win.max(1, keepdims=True),
         "g_nsame": (ls[:, :, None] == ls[:, None, :]).sum(2)}
    return np.column_stack([np.asarray(F[k], np.float64).ravel() for k in G_COLS]).astype(np.float16)


def blocks(R):
    ets = r_ts[R]; blk = np.zeros(len(R), int)
    for b, s in enumerate(np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]):
        blk[s:] = b + 1
    assert (ets >= T0 + blk * DAY).all()
    return blk


if __name__ == "__main__":
    Rva = np.load("data/spec/pt2tsn24_Rva.npy")
    gva = group_feats(T0 + 4 * DAY, T["r_user"][Rva], T["r_item"][Rva], r_ts[Rva]); say("val", gva.shape)
    Eva = np.load("data/r5b_expo_spec_va.npy")
    np.save("data/r6b_q25_expo_spec_va.npy", np.hstack([Eva, gva])); del Eva
    q23 = dict(np.load("data/r5l_q23_va.npz"))  # cross-check against the Q23 val columns (pt2tsf20 rows)
    if (np.load("data/pt2tsf20_Rva.npy") == Rva).all():
        for j, k in enumerate(G_COLS):
            print(f"  {k}: corr with r5l_q23_va {np.corrcoef(gva[:, j].astype(np.float64), q23[k])[0, 1]:.4f}")
    Rtr = np.load("data/spec/pt2tsn24_Rtr.npy"); blk = blocks(Rtr); out = np.zeros((len(Rtr), len(G_COLS)), np.float16)
    for d in np.unique(blk):
        m = blk == d; rr = Rtr[m]
        out[m] = group_feats(T0 + d * DAY, T["r_user"][rr], T["r_item"][rr], r_ts[rr]); say("train block", d, m.sum())
    Etr = np.load("data/r5b_expo_spec_tr.npy")
    np.save("data/r6b_q25_expo_spec_tr.npy", np.hstack([Etr, out])); say("wrote spec_tr/va")
