"""Audience view of an item (numpy only; precomputed at build time, a table lookup at inference).

Idea credited to team ATU's public Phase 1 write-up (github.com/jancastachova/techarena2026-atu,
experiments/RESULTS.md): describe an item by WHO responded to it. Their code was not used; this is our own version.

For item j with exposures (user u, response y) and user tastes q_u (unit vectors in the SVD item space):

    a_j = sum_{y=1} q_u / (n_pos + lam)  -  sum_{y=0} q_u / (n_neg + lam)  +  lam / (n_pos + n_neg + lam) * prior_j

i.e. the mean taste of the users who played it minus the mean taste of the users who were offered / shown it and did
not, each shrunk toward 0 by `lam` pseudo-exposures, plus a prior (a metadata-mapped vector, else 0) that dominates
when there are few exposures. A user's affinity to the item is q_u . a_j (dot: the shrinkage carries through) or the
cosine (GBDT feature, together with the exposure count).
"""
from __future__ import annotations

import numpy as np

F32 = np.float32


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def taste_from_clicks(cu, ci, V, n_users):
    """(n_users, d) unit mean of the vectors of each user's clicked items (zero row = no clicks / unknown)."""
    T = np.zeros((n_users, V.shape[1]), F32)
    ok = (ci >= 0) & (ci < len(V)) & (cu >= 0) & (cu < n_users)
    np.add.at(T, cu[ok], V[ci[ok]])
    return unit(T).astype(F32)


def audience_vectors(users, items, pos, taste, n_items, lam=5.0, prior=None):
    """Exposure log (users, items, pos bool) + taste (n_users, d) -> (A (n_items, d), n_exp, n_pos).
    Users outside the taste table contribute a zero vector (they still count as an exposure). prior: (n_items, d)
    or None (= 0)."""
    users, items = np.asarray(users, np.int64), np.asarray(items, np.int64)
    pos = np.asarray(pos, bool)
    d = taste.shape[1]
    ok = (items >= 0) & (items < n_items)
    users, items, pos = users[ok], items[ok], pos[ok]
    inu = (users >= 0) & (users < len(taste))
    q = np.zeros((len(users), d), F32)
    q[inu] = taste[users[inu]]
    Sp = np.zeros((n_items, d), F32)
    Sn = np.zeros((n_items, d), F32)
    np.add.at(Sp, items[pos], q[pos])
    np.add.at(Sn, items[~pos], q[~pos])
    n_pos = np.bincount(items[pos], minlength=n_items).astype(F32)
    n_neg = np.bincount(items[~pos], minlength=n_items).astype(F32)
    A = Sp / (n_pos + lam)[:, None] - Sn / (n_neg + lam)[:, None]
    if prior is not None:
        A = A + (lam / (n_pos + n_neg + lam))[:, None] * np.asarray(prior, F32)[:n_items]
    return A.astype(F32), (n_pos + n_neg), n_pos


def meta_prior(meta, V, items, n_known, l2=1.0, scale=None, A_known=None, n_known_exp=None, min_exp=20):
    """Prior vectors for `items` from a metadata hook meta(ids) -> (len, m): ridge map meta -> SVD item vector,
    fitted on the known items (ids < n_known), unit-normalised and scaled to the typical audience-vector norm
    (median |a| over known items with >= min_exp exposures when A_known is given, else `scale`, else 0.1)."""
    Mk = np.asarray(meta(np.arange(n_known)), np.float64)
    Mk1 = np.c_[Mk, np.ones(len(Mk))]
    W = np.linalg.solve(Mk1.T @ Mk1 + l2 * np.eye(Mk1.shape[1]), Mk1.T @ np.asarray(V[:n_known], np.float64))
    Mi = np.asarray(meta(np.asarray(items, np.int64)), np.float64)
    P = unit(np.c_[Mi, np.ones(len(Mi))] @ W)
    if scale is None:
        scale = 0.1
        if A_known is not None and n_known_exp is not None:
            big = n_known_exp >= min_exp
            if big.any():
                scale = float(np.median(np.linalg.norm(A_known[big], axis=1)))
    return (scale * P).astype(F32)
