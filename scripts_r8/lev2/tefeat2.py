# tefeat + a cheap SVD taste view (item vectors from the user x item click graph < cut, incl. visible-history clicks < cut).
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
from tefeat import feats as feats0, NU, NI
def svd_items(T, cut, k=32):
    rts = T["e_ts"][T["r_ev"]]; m = (rts < cut) & (T["r_click"] > 0)
    hm = T["h_ts"] < cut; hu = np.repeat(T["e_user"], np.diff(T["h_off"]))[hm]
    key = np.unique(np.r_[T["r_user"][m].astype(np.int64) * NI + T["r_item"][m], hu.astype(np.int64) * NI + T["h_item"][hm]])
    u, i = key // NI, key % NI
    M = sp.csr_matrix((np.ones(len(u), np.float32), (u, i)), shape=(NU, NI))
    du = np.asarray(M.sum(1)).ravel(); di = np.asarray(M.sum(0)).ravel()
    M = sp.diags(1 / np.sqrt(np.maximum(du, 1))) @ M @ sp.diags(1 / np.sqrt(np.maximum(di, 1)))
    _, s, vt = svds(M.astype(np.float64), k=k); V = (vt.T * np.sqrt(s)); n = np.linalg.norm(V, axis=1, keepdims=True)
    return V / np.maximum(n, 1e-9), np.log1p(di)
def feats(T, src, rows, cut, g, V):
    X, names = feats0(T, src, rows, cut, g)
    Vv, ldeg = V
    e = src["r_ev"][rows]; i = src["r_item"][rows]; ts = src["e_ts"][e]; ho = src["h_off"]
    ue, einv = np.unique(e, return_inverse=True); lens = ho[ue + 1] - ho[ue]
    hidx = np.concatenate([np.arange(ho[x], ho[x + 1]) for x in ue]); hev = np.repeat(np.arange(len(ue)), lens)
    hit = src["h_item"][hidx]; hts = src["h_ts"][hidx].astype(float)
    age = (src["e_ts"][ue][hev] - hts) / 86400.
    F = {}
    for nm, w in (("q_all", np.ones(len(hit))), ("q_rec", np.exp(-age / 2.0))):
        Q = np.zeros((len(ue), Vv.shape[1])); np.add.at(Q, hev, Vv[hit] * w[:, None])
        Q = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-9)
        c = (Q[einv] * Vv[i]).sum(1); F["cos_" + nm] = c
        mu = np.bincount(einv, weights=c) / np.bincount(einv); F["cosW_" + nm] = c - mu[einv]
        F["cosmax_" + nm] = (np.full(len(ue), -9.).__array__())
        mx = np.full(len(ue), -9.); np.maximum.at(mx, einv, c); F["cosmax_" + nm] = mx[einv]
    # last-click similarity
    last = np.full(len(ue), -1); o = np.lexsort((hts, hev)); last[hev[o]] = hit[o]
    F["cos_last"] = np.where(last[einv] >= 0, (Vv[np.maximum(last[einv], 0)] * Vv[i]).sum(1), 0.)
    F["i_ldeg"] = ldeg[i]
    X2 = np.column_stack([X] + [np.asarray(F[k], np.float32) for k in F]); return X2, names + list(F)
