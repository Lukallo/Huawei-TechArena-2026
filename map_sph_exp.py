import numpy as np
import sph_user_exp as U
X, P, T, c, F32 = U.X, U.P, U.T, U.c, U.F32
Vs, Qa, Qb, ue, it = U.Vs, U.Qa, U.Qb, U.ue, U.it
ns = U.S.ns
Q0 = Qa - 0.8 * (ns / (ns + 50)) * Qb
o = np.argsort(T["r_ev"], kind="stable")
items_by_ev = T["r_item"][o].reshape(-1, 10); y_by_ev = T["r_click"][o].reshape(-1, 10)
tr = np.where((T["e_ts"] < c) & (y_by_ev.max(1) == 1))[0]
eu, C, cp = T["e_user"][tr], items_by_ev[tr], y_by_ev[tr].argmax(1)
Vc = Vs[C]; Vclick = Vc[np.arange(len(tr)), cp]
nev = np.bincount(eu, minlength=P.NU)[:, None].astype(F32)
def score(Q): return np.einsum("rd,rd->r", Q[ue][X.ev_local], Vs[it])
print("--- per-user MAP in sphere space ---", flush=True)
U.ev(Q0, "Rocchio start")
# fit a global temperature tau for the start vectors (choice-model scale)
z0 = np.einsum("ed,ekd->ek", Q0[eu], Vc)
best = None
for tau in (2, 4, 6, 8, 12, 16):
    zz = tau * z0; zz -= zz.max(1, keepdims=True); ll = (zz[np.arange(len(tr)), cp] - np.log(np.exp(zz).sum(1))).mean()
    if best is None or ll > best[1]: best = (tau, ll)
tau = best[0]; print(f"best temperature on Rocchio vectors: {tau} (loglik {best[1]:.4f})", flush=True)
for lam in (2.0, 5.0, 10.0, 20.0):
    Q = (Q0 * tau).copy(); Qp = Q.copy()
    for step in range(30):
        zz = np.einsum("ed,ekd->ek", Q[eu], Vc); zz -= zz.max(1, keepdims=True)
        p = np.exp(zz); p /= p.sum(1, keepdims=True)
        g = Vclick - np.einsum("ek,ekd->ed", p, Vc)
        G = np.zeros_like(Q)
        for d in range(Q.shape[1]): G[:, d] = np.bincount(eu, weights=g[:, d], minlength=P.NU)
        Q += 0.5 * (G - lam * (Q - Qp)) / (nev + lam)
    U.ev(Q, f"MAP lambda={lam}")
