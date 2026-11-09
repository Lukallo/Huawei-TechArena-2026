import numpy as np
import taste_exp as X
P, T, c = X.P, X.T, X.c
F32 = np.float32
z = np.load(f"data/ft_c{int(c)}_k12_r0.4_c0.35_e8.npz"); V, b = z["V"], z["b"]
ue = T["e_user"][X.evs]; it = X.it
cnt = np.bincount(X.lu, minlength=P.NU)[:, None]
Qc = np.zeros((P.NU, 12), F32); np.add.at(Qc, X.lu, V[X.li]); Qc /= np.maximum(cnt, 1)
m = (T["r_ts"] < c) & (T["r_click"] == 0)
su, si = T["r_user"][m], T["r_item"][m]
ns = np.bincount(su, minlength=P.NU)[:, None]
Qs = np.zeros_like(Qc); np.add.at(Qs, su, V[si]); Qs /= np.maximum(ns, 1)
Q0 = Qc - 0.8 * (ns / (ns + 50)) * Qs
score = lambda Q: np.einsum("rd,rd->r", Q[ue][X.ev_local], V[it]) + b[it, 0]
print("Rocchio start within-AUC", round(X.within_auc(score(Q0)), 4), flush=True)
# past clicked events before c
o = np.argsort(T["r_ev"], kind="stable")
items_by_ev = T["r_item"][o].reshape(-1, 10); y_by_ev = T["r_click"][o].reshape(-1, 10)
tr = np.where((T["e_ts"] < c) & (y_by_ev.max(1) == 1))[0]
eu, C, cp = T["e_user"][tr], items_by_ev[tr], y_by_ev[tr].argmax(1)
Vc = V[C]; bc = b[C, 0]
Vclick = Vc[np.arange(len(tr)), cp]
nev = np.bincount(eu, minlength=P.NU)[:, None].astype(F32)
for lam in (0.5, 2.0, 5.0):
    for lr in (0.3,):
        Q = Q0.copy()
        for step in range(40):
            zz = np.einsum("ed,ekd->ek", Q[eu], Vc) + bc
            zz -= zz.max(1, keepdims=True); p = np.exp(zz); p /= p.sum(1, keepdims=True)
            g = Vclick - np.einsum("ek,ekd->ed", p, Vc)
            G = np.zeros_like(Q)
            for d in range(12):
                G[:, d] = np.bincount(eu, weights=g[:, d], minlength=P.NU)
            Q += lr * (G - lam * (Q - Q0)) / (nev + lam)
            if step in (9, 19, 39):
                print(f"lambda {lam} lr {lr} step {step+1}: within-AUC {X.within_auc(score(Q)):.4f}", flush=True)
