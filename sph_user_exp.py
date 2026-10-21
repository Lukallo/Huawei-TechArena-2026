import numpy as np
import sphere_exp as S
X, P, T, c, F32 = S.X, S.P, S.T, S.c, S.F32
ue, it = S.ue, S.it
Vc_ = S.V0 - S.V0.mean(0); W = np.linalg.svd(Vc_, full_matrices=False)[2][:8]
Vs = Vc_ @ W.T; Vs = (Vs / np.linalg.norm(Vs, axis=1, keepdims=True)).astype(F32)
Qa = np.zeros((P.NU, 8), F32); np.add.at(Qa, X.lu, Vs[X.li]); Qa /= np.maximum(S.cntu, 1)
Qb = np.zeros((P.NU, 8), F32); np.add.at(Qb, S.su, Vs[S.si]); Qb /= np.maximum(S.ns, 1)
def ev(q, name):
    s = np.einsum("rd,rd->r", q[ue][X.ev_local], Vs[it])
    print(f"{name:40s} within-AUC {X.within_auc(s):.4f}", flush=True)
for beta in (0.4, 0.6, 0.8, 1.0, 1.3):
    for k0 in (20, 50, 100):
        ev(Qa - beta * (S.ns / (S.ns + k0)) * Qb, f"beta {beta} k0 {k0}")
# clicks weighted by recency of the click in the log (half-life in days)
lt = X.lt
for hl in (3, 7, 14):
    w = 0.5 ** ((c - lt) / (hl * P.DAY))
    Qw = np.zeros_like(Qa); np.add.at(Qw, X.lu, Vs[X.li] * w[:, None].astype(F32))
    Qw /= np.maximum(np.bincount(X.lu, weights=w, minlength=P.NU)[:, None], 1e-9)
    ev(Qw - 0.8 * (S.ns / (S.ns + 50)) * Qb, f"click half-life {hl}d, beta 0.8")
# repeated clicks on the same item counted once
uk = np.unique(X.lu.astype(np.int64) * P.NI + X.li)
uu, ii = (uk // P.NI).astype(int), (uk % P.NI).astype(int)
Qd = np.zeros_like(Qa); np.add.at(Qd, uu, Vs[ii]); Qd /= np.maximum(np.bincount(uu, minlength=P.NU)[:, None], 1)
ev(Qd - 0.8 * (S.ns / (S.ns + 50)) * Qb, "distinct clicked items, beta 0.8")
