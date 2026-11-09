import numpy as np
exec(open("twin_diag.py", encoding="utf-8").read().split("Ve_al = ")[0])
beta = float(tr["params"][0]); F32 = np.float32
def cos_true(Q):
    q = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9); ok = nc[:, 0] > 0
    return np.median(np.einsum("ij,ij->i", q, Ut)[ok])
print("--- user estimators on the twin (true item vectors) ---", flush=True)
for b_, k0 in ((0.0, 50), (0.4, 50), (0.8, 50), (1.2, 50), (0.8, 10), (0.8, 200)):
    Qa = np.zeros((NU, 8), F32); np.add.at(Qa, lu, Vt[li]); Qa /= np.maximum(nc, 1)
    Qb = np.zeros((NU, 8), F32); np.add.at(Qb, su, Vt[si]); Qb /= np.maximum(ns, 1)
    Q = Qa - b_ * (ns / (ns + k0)) * Qb
    print(f"Rocchio skip {b_} k0 {k0:>3}: cos to truth {cos_true(Q):.4f}  within {within(Q, Vt):.4f}", flush=True)
# per-user maximum likelihood over logged slates (clicked and no-click events) with the true temperature
o = np.argsort(T["r_ev"], kind="stable"); Call = T["r_item"][o].reshape(-1, 10); Yall = T["r_click"][o].reshape(-1, 10)
evtr = np.where(T["e_ts"] < c)[0]; eu = T["e_user"][evtr]; Ce = Call[evtr]; Ye = Yall[evtr]; hasc = Ye.max(1) == 1
cu0 = float(np.median(tr["cu"]))
Vc_ = Vt[Ce]
Q0 = Qa - 0.8 * (ns / (ns + 50)) * Qb
for lam in (1.0, 3.0, 10.0):
    Qm = Q0 / (np.linalg.norm(Q0, axis=1, keepdims=True) + 1e-9)
    for step in range(25):
        z = beta * np.einsum("ed,ekd->ek", Qm[eu], Vc_); mx = np.maximum(z.max(1), cu0)
        ez = np.exp(z - mx[:, None]); den = ez.sum(1) + np.exp(cu0 - mx); p = ez / den[:, None]
        g = beta * (np.einsum("ek,ekd->ed", Ye - p, Vc_))          # gradient of log-lik incl. no-click events
        G = np.zeros_like(Qm)
        for d in range(8): G[:, d] = np.bincount(eu, weights=g[:, d], minlength=NU)
        Qm += 0.05 * (G - lam * (Qm - Q0 / (np.linalg.norm(Q0, axis=1, keepdims=True) + 1e-9)))
    print(f"per-user MLE (incl. no-click events) lambda {lam}: cos to truth {cos_true(Qm):.4f}  within {within(Qm, Vt):.4f}", flush=True)
