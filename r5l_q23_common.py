#!/usr/bin/env python3
"""Q23/Q16 shared state: the Q11 exposure basis (r5b_expo.exposure_feats definition) at a cutoff, returned as arrays
instead of feature columns, so the group columns and the bilinear metric use exactly the production e_u and f_i.

Leak rule (Q11): base impressions = train rows with event time strictly < c (labels never read), plus the target
events' own slates (one target event per user). No later slates of any user.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

NU, NI = 54456, 50000
T0, DAY = 1737331200, 86400
F32 = np.float32
unit = lambda A: A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)


def expo_state(T, r_ts, c, tgt_u, tgt_i, k=24, pw=0.5):
    """tgt_u/tgt_i: target rows in events of 10 (first event per user). Returns Fi (NI,k unit rows), eu (rows,k),
    ni (impression count per item in the basis data), base arrays (bu, bi) and nb (base impressions per user)."""
    m = r_ts < c
    assert (r_ts[m] < c).all()
    bu = T["r_user"][m].astype(np.int64); bi = T["r_item"][m].astype(np.int64)
    tgt_u = tgt_u.astype(np.int64); tgt_i = tgt_i.astype(np.int64)
    su = np.r_[bu, tgt_u]; si = np.r_[bi, tgt_i]
    key = np.unique(su * NI + si); Lu, Li = key // NI, key % NI; del key
    M = sp.csr_matrix((np.ones(len(Lu), F32), (Lu, Li)), shape=(NU, NI)); del Lu, Li
    r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
    Mn = sp.diags(1 / np.maximum(r, 1) ** pw) @ M @ sp.diags(1 / np.maximum(cc, 1) ** pw)
    _, s, Vt = svds(Mn.astype(np.float64), k=k, random_state=0); del M, Mn
    o = np.argsort(-s); Fi = unit(Vt[o].T * np.sqrt(s[o])).astype(F32)
    nb = np.bincount(bu, minlength=NU).astype(F32)
    Pb = np.zeros((NU, k), F32); np.add.at(Pb, bu, Fi[bi])
    fi = Fi[tgt_i]; own = fi.reshape(-1, 10, k).sum(1)
    eu = (Pb[tgt_u] + np.repeat(own, 10, 0)) / (nb[tgt_u] + 10)[:, None]
    ni = np.bincount(si, minlength=NI)
    return dict(Fi=Fi, eu=eu.astype(F32), ni=ni, bu=bu, bi=bi, nb=nb)


def first_events(eu_, ets, lo, hi):
    v = np.flatnonzero((ets >= lo) & (ets < hi)); v = v[np.argsort(ets[v], kind="stable")]
    _, f = np.unique(eu_[v], return_index=True); return np.sort(v[f])


def procrustes(Fsrc, Fdst, w):
    """Orthogonal Q minimising ||Fsrc Q - Fdst|| over items weighted by w (dims 1..23 only)."""
    a = Fsrc[:, 1:].astype(np.float64) * w[:, None]; b = Fdst[:, 1:].astype(np.float64)
    U, _, Wt = np.linalg.svd(a.T @ b); return (U @ Wt).astype(F32)
