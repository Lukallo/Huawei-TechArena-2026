"""Candidate item-appeal estimators. Every function takes a row mask `fit` (rows strictly before the held-out time)."""
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
from scipy.optimize import minimize
def cond_share(d, fit, w0, pn):
    """clicks / (impressions in clicked slates + w0 * impressions in no-click slates), shrunk with prior pn."""
    hs = d.has[d.e]; ic, clk = d.counts(fit & hs); iu, _ = d.counts(fit & ~hs)
    den = ic + w0 * iu; g = clk.sum() / den.sum(); return (clk + pn * g) / (den + pn)
def bt(d, fit, lam, perm=None):
    """MNL strength without an outside option, clicked slates only: P(i | slate, click) = exp(a_i)/sum_j exp(a_j)."""
    r = np.flatnonzero(fit & d.has[d.e] & (d.size[d.e] > 1)); _, einv = np.unique(d.e[r], return_inverse=True)
    ri, ry = d.i[r], d.y[r].astype(float); n = einv.max() + 1
    if perm is not None: ri = perm[ri]
    def f(a):
        ex = np.exp(a[ri]); Z = np.bincount(einv, weights=ex, minlength=n); g = ry - ex / Z[einv]
        return -((ry * a[ri]).sum() - np.log(Z).sum() - .5 * lam * (a ** 2).sum()), -(np.bincount(ri, weights=g, minlength=d.nI) - lam * a)
    return minimize(f, np.zeros(d.nI), jac=True, method='L-BFGS-B', options=dict(maxiter=300)).x
def vectors(d, fit, dim=12):
    """item vectors from the fit-period user x item click matrix (truncated SVD), unit rows; user = mean of clicked items."""
    r = np.flatnonzero(fit & (d.y == 1)); M = sp.csr_matrix((np.ones(len(r)), (d.u[r], d.i[r])), shape=(d.nU, d.nI))
    M.data[:] = 1.0; U, S, Vt = svds(M.asfptype() if hasattr(M, 'asfptype') else M.astype(float), k=dim, random_state=0)
    V = Vt.T * np.sqrt(S); nrm = np.linalg.norm(V, axis=1, keepdims=True); V = V / np.maximum(nrm, 1e-9)
    V[np.asarray(M.sum(0)).ravel() == 0] = 0
    Q = M @ V; Q = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-9)
    return V, Q, M
def seg_ctr(d, fit, seg, m, pn=20.0):
    """per-(segment, item) CTR shrunk to the item's global smoothed CTR with strength m. seg: (nU,) int, -1 = none."""
    base = d.ctr(fit, pn); K = seg.max() + 1; out = np.tile(base, (K + 1, 1))
    for k in range(K):
        mk = fit & (seg[d.u] == k); imp, clk = d.counts(mk); out[k] = (clk + m * base) / (imp + m)
    return out            # index with [seg[u], i]; seg -1 -> last row = global
def kmeans(X, K, seed=0, it=30):
    rng = np.random.default_rng(seed); C = X[rng.choice(len(X), K, replace=False)]
    for _ in range(it):
        a = (X @ C.T).argmax(1); C = np.stack([X[a == k].mean(0) if (a == k).any() else C[k] for k in range(K)])
        C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-9)
    return (X @ C.T).argmax(1)
def nb_prior(d, fit, V, k=20, pn=20.0, m=20.0):
    """prior mean for item i = mean smoothed CTR of its k nearest items in click-vector space (excluding itself)."""
    base = d.ctr(fit, pn); imp, clk = d.counts(fit); has = np.flatnonzero(np.abs(V).sum(1) > 0); S = V[has] @ V[has].T
    np.fill_diagonal(S, -9); nb = np.argpartition(-S, k, axis=1)[:, :k]
    # pooled raw CTR of the neighbours (their clicks/impressions) as the prior mean
    pm = np.full(d.nI, clk.sum() / imp.sum()); pm[has] = (clk[has][nb].sum(1) + 5 * pm[0]) / (imp[has][nb].sum(1) + 5)
    return (clk + m * pm) / (imp + m), pm
