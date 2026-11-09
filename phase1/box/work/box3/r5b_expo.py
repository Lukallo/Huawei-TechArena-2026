#!/usr/bin/env python3
"""Exposure-space features (Q11), leak-safe definition shared by every family.

Label-free inputs only:
  * base impressions: every shown (user, item) row with event time < cutoff c (train rows; clicked or not, the label
    is never read),
  * the target event's OWN slate (10 items), which is given at prediction time for eval as well.
Never the user's later slates. Item factors f = SVD (k=24, row/col ^0.5) of the base impressions plus one target
slate per user (the eval set has exactly one event per user). User profile e = mean f over base impressions plus the
target event's own slate. Factor 0 is popularity and is dropped from the products.

  exposure_feats(base_u, base_i, tgt_u, tgt_i, first_mask) -> dict of float32 arrays aligned with the target rows
target rows must come in events of 10 consecutive rows; first_mask marks rows of each user's first target event.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

NU, NI = 54456, 50000
F32 = np.float32
BLOCKS = ((1, 5), (5, 9), (9, 13), (13, 17), (17, 24), (1, 17))


def _unit(A):
    return A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)


def exposure_feats(base_u, base_i, tgt_u, tgt_i, first_mask, k=24, pw=0.5):
    base_u = base_u.astype(np.int64); base_i = base_i.astype(np.int64)
    tgt_u = tgt_u.astype(np.int64); tgt_i = tgt_i.astype(np.int64)
    su = np.r_[base_u, tgt_u[first_mask]]; si = np.r_[base_i, tgt_i[first_mask]]
    key = np.unique(su * NI + si); Lu, Li = key // NI, key % NI
    M = sp.csr_matrix((np.ones(len(Lu), F32), (Lu, Li)), shape=(NU, NI))
    r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
    Mn = sp.diags(1 / np.maximum(r, 1) ** pw) @ M @ sp.diags(1 / np.maximum(cc, 1) ** pw)
    _, s, Vt = svds(Mn.astype(np.float64), k=k, random_state=0)
    o = np.argsort(-s); Fi = _unit(Vt[o].T * np.sqrt(s[o])).astype(F32)
    del M, Mn
    nb = np.bincount(base_u, minlength=NU).astype(F32)
    Pb = np.zeros((NU, k), F32); np.add.at(Pb, base_u, Fi[base_i])
    n = len(tgt_u); fi = Fi[tgt_i]
    own = fi.reshape(-1, 10, k).sum(1)                                  # the event's own slate
    eu = (Pb[tgt_u] + np.repeat(own, 10, 0)) / (nb[tgt_u] + 10)[:, None]
    F = {}
    for a, b in BLOCKS:
        v = (eu[:, a:b] * fi[:, a:b]).sum(1); vv = v.reshape(-1, 10)
        F[f"ex{a}_{b}"] = v.astype(F32)
        F[f"ex{a}_{b}_dmax"] = (vv - vv.max(1, keepdims=True)).ravel().astype(F32)
        F[f"ex{a}_{b}_rk"] = vv.argsort(1).argsort(1).ravel().astype(F32)
    F["ex_cos"] = ((eu[:, 1:] * fi[:, 1:]).sum(1) / (np.linalg.norm(eu[:, 1:], axis=1) + 1e-9)).astype(F32)
    cv = F["ex_cos"].reshape(-1, 10)
    F["ex_cos_dmax"] = (cv - cv.max(1, keepdims=True)).ravel().astype(F32)
    F["ex_unorm"] = np.linalg.norm(eu[:, 1:17], axis=1).astype(F32)
    F["ex_nimp"] = np.log1p(nb[tgt_u]).astype(F32)
    for j in range(1, 17):                                              # per-factor products: GBDT learns diag(A)
        F[f"exd{j}"] = (eu[:, j] * fi[:, j] * np.sqrt(k)).astype(F32)
    assert len(F["ex_cos"]) == n
    return F


def first_event_mask(tgt_u, tgt_ts):
    """Rows of each user's first target event (rows in events of 10)."""
    eu_ = tgt_u.reshape(-1, 10)[:, 0]; et = tgt_ts.reshape(-1, 10)[:, 0]
    o = np.lexsort((et, eu_)); first = np.zeros(len(eu_), bool)
    first[o[np.r_[True, eu_[o][1:] != eu_[o][:-1]]]] = True
    return np.repeat(first, 10)
