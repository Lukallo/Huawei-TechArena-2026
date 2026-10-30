#!/usr/bin/env python3
"""Q19: exposure-correct companions for the warm-up pseudo-slates (the generator's two-level sampler).

Discoverer rounds 4-5: the real slate sampler draws every slot independently from the user's group mix pi_u over
about 20 item groups, then picks an item within the group in proportion to w_i * exp(kappa * e_u . (f_i - m_g)).
pipeline.warm_events draws the 9 companions from global impression rates instead, so a warm-up click looks 0.24
more exposure-matched than its companions (0.065 on logged slates).

Leak rule: the impression basis, the item groups, pi_u and e_u use only train impressions with event time strictly
before the cutoff c. The within-group item weights w_i are the same label-free impression rates the production
sampler already uses (all train + eval rows).

  setup = expo_setup(T, E, c)                      # basis, groups, pi_u, e_u
  C = draw_companions(setup, users, kappa, rng)    # (len(users), 9) item ids
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

F32 = np.float32
NU_, NI_ = 54456, 50000


def _unit(A):
    return A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)


def expo_setup(T, E, c, K=20, shrink=5.0, seed=0):
    from sklearn.cluster import KMeans
    NU, NI = NU_, NI_
    r_ts = T["e_ts"][T["r_ev"]]
    m = r_ts < c                                                      # leak rule: impressions strictly before c
    assert (r_ts[m] < c).all()
    Iu = T["r_user"][m].astype(np.int64); Ii = T["r_item"][m].astype(np.int64)
    key = np.unique(Iu * NI + Ii)
    M = sp.csr_matrix((np.ones(len(key), F32), (key // NI, key % NI)), shape=(NU, NI)); del key
    rr = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
    A = (sp.diags(1 / np.maximum(rr, 1) ** .5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** .5)).astype(np.float64)
    _, s, Vt = svds(A, k=24, random_state=0); del A, M
    o = np.argsort(-s)
    G = _unit(_unit(Vt[o].T * np.sqrt(s[o]))[:, 1:]).astype(F32)       # factor 0 (popularity) dropped, as in Q11
    ni = np.bincount(Ii, minlength=NI)
    km = KMeans(K, n_init=3, random_state=seed).fit(G[np.argsort(-ni)[:8000], :19])
    Cn = _unit(km.cluster_centers_).astype(F32)
    lab = (G[:, :19] @ Cn.T).argmax(1)
    lab = np.where(ni > 0, lab, -1)                                    # no pre-cutoff impressions: unassigned
    gi = np.bincount(Iu * K + np.maximum(lab[Ii], 0), minlength=NU * K).reshape(NU, K).astype(np.float64)
    pg = gi.sum(0) / gi.sum()
    pi = (gi + shrink * pg) / (gi.sum(1, keepdims=True) + shrink)     # pi_u shrunk to the global group shares
    Eu = np.zeros((NU, G.shape[1]), np.float64); np.add.at(Eu, Iu, G[Ii]); Eu = _unit(Eu).astype(F32)
    mg = np.zeros((K, G.shape[1])); np.add.at(mg, lab[Ii], G[Ii]); mg = (mg / np.bincount(lab[Ii], minlength=K)[:, None]).astype(F32)
    w = np.bincount(np.r_[T["r_item"], E["r_item"]], minlength=NI).astype(np.float64)  # production's w_i
    # items sorted by group for in-group draws by w; unassigned items with w > 0 form pool K
    gl = np.where(lab >= 0, lab, K)
    order = np.lexsort((np.arange(NI), gl)); order = order[w[order] > 0]
    cw = np.cumsum(w[order]); gs = gl[order]
    lo = np.searchsorted(gs, np.arange(K + 1), "left"); hi = np.searchsorted(gs, np.arange(K + 1), "right")
    cw0 = np.r_[0.0, cw]
    glo, ghi = cw0[lo], cw0[hi]
    p_un = (ghi[K] - glo[K]) / cw[-1]                                  # mass of unassigned items
    return dict(G=G, lab=lab, pi=pi, pg=pg, Eu=Eu, mg=mg, w=w, order=order, cw=cw, glo=glo, ghi=ghi, p_un=p_un, K=K,
                nimp_u=np.bincount(Iu, minlength=NU), Iu=Iu, Ii=Ii)


def draw_companions(S, users, kappa, rng, n=9, M=16, chunk=20000):
    """Per slot: with prob p_un an unassigned item by w; else g ~ pi_u, then an item within g by w tilted by
    exp(kappa * e_u . f_i) (sampling-importance-resampling over M in-group proposals; the m_g term is constant
    within a group). kappa = 0 gives the pure group-mix sampler."""
    K = S["K"]; out = np.empty((len(users), n), np.int64)
    cpi = np.cumsum(S["pi"], 1)
    for s0 in range(0, len(users), chunk):
        u = np.asarray(users[s0:s0 + chunk], np.int64); B = len(u)
        r = rng.random((B, n))
        g = (r[:, :, None] > cpi[u][:, None, :]).sum(2).clip(max=K - 1)
        g = np.where(rng.random((B, n)) < S["p_un"], K, g)
        lo, hi = S["glo"][g], S["ghi"][g]
        Mx = 1 if kappa == 0 else M
        rr = lo[..., None] + rng.random((B, n, Mx)) * (hi - lo)[..., None]
        idx = np.minimum(np.searchsorted(S["cw"], rr, "right"), len(S["cw"]) - 1)
        it = S["order"][idx]                                           # (B, n, Mx)
        if Mx > 1:
            z = kappa * np.einsum("bd,bnmd->bnm", S["Eu"][u], S["G"][it])
            z = np.where(g[..., None] == K, 0.0, z)                    # unassigned pool: no tilt
            pick = (z + rng.gumbel(size=z.shape)).argmax(2)
            it = np.take_along_axis(it, pick[..., None], 2)[..., 0]
        else:
            it = it[..., 0]
        out[s0:s0 + B] = it
    return out


def within_shift(S, users, items):
    """Mean e_u . (f_i - m_g(i)) and mean cos e_u . f_i over assigned items."""
    lab = S["lab"][items]; ok = lab >= 0
    uu = np.broadcast_to(np.asarray(users)[:, None], items.shape)[ok]; ii = items[ok]
    ef = np.einsum("bd,bd->b", S["Eu"][uu], S["G"][ii]); em = np.einsum("bd,bd->b", S["Eu"][uu], S["mg"][lab[ok]])
    return float((ef - em).mean()), float(ef.mean())
