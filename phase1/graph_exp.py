import numpy as np, scipy.sparse as sp
import sph_user_exp as U
X, P, T, c, F32 = U.X, U.P, U.T, U.c, U.F32
Vs, ue, it, ns = U.Vs, U.ue, U.it, U.S.ns
lu, li, lt = X.lu, X.li, X.lt
o = np.lexsort((lt, lu)); a, b = li[o][:-1], li[o][1:]; same = lu[o][:-1] == lu[o][1:]
for win_name, A in [("consecutive clicks", sp.coo_matrix((np.ones(same.sum()), (a[same], b[same])), shape=(P.NI, P.NI)))]:
    W = (A + A.T).tocsr(); W.setdiag(0); W.eliminate_zeros()
n = np.bincount(li, minlength=P.NI).astype(F32)[:, None]
Wn = sp.diags(1 / np.maximum(np.asarray(W.sum(1)).ravel(), 1)) @ W
def sm(lam, k0):
    nb = Wn @ (Vs * n)                                # neighbours weighted by their click count
    w_own = n / (n + k0)
    V2 = w_own * Vs * 1.0 + (1 - w_own) * lam * nb / (np.linalg.norm(nb, axis=1, keepdims=True) + 1e-9)
    return (V2 / (np.linalg.norm(V2, axis=1, keepdims=True) + 1e-9)).astype(F32)
iclk = n[:, 0]
def ev(V, name):
    Qa = np.zeros((P.NU, 8), F32); np.add.at(Qa, lu, V[li]); Qa /= np.maximum(U.S.cntu, 1)
    Qb = np.zeros((P.NU, 8), F32); np.add.at(Qb, U.S.su, V[U.S.si]); Qb /= np.maximum(ns, 1)
    s = np.einsum("rd,rd->r", (Qa - 0.8 * (ns / (ns + 50)) * Qb)[ue][X.ev_local], V[it])
    S_ = s.reshape(-1, 10)[X.has]; Yc = X.Y[X.has]; sc = S_[Yc == 1][:, None]
    win = ((sc > S_) + 0.5 * (sc == S_))[Yc == 0].reshape(len(S_), 9).mean(1)
    rare = iclk[it].reshape(-1, 10)[X.has][Yc == 1] < 15
    print(f"{name:34s} within-AUC {X.within_auc(s):.4f}  rare-clicked {win[rare].mean():.4f}", flush=True)
print("--- co-click graph smoothing ---", flush=True)
ev(Vs, "no smoothing")
for k0 in (3, 10, 30):
    for lam in (0.5, 1.0):
        ev(sm(lam, k0), f"smooth k0={k0} lam={lam}")
