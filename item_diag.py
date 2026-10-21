import numpy as np
import taste_exp as X
P, T, c = X.P, X.T, X.c
z = np.load(f"data/ft_c{int(c)}_k12_r0.4_c0.35_e8.npz"); V, b = z["V"], z["b"]
ue = T["e_user"][X.evs]; it = X.it
cnt = np.bincount(X.lu, minlength=P.NU)[:, None]
Qc = np.zeros((P.NU, 12), np.float32); np.add.at(Qc, X.lu, V[X.li]); Qc /= np.maximum(cnt, 1)
m = (T["r_ts"] < c) & (T["r_click"] == 0); su, si = T["r_user"][m], T["r_item"][m]
ns = np.bincount(su, minlength=P.NU)[:, None]
Qs = np.zeros_like(Qc); np.add.at(Qs, su, V[si]); Qs /= np.maximum(ns, 1)
Q = Qc - 0.8 * (ns / (ns + 50)) * Qs
s = np.einsum("rd,rd->r", Q[ue][X.ev_local], V[it]) + b[it, 0]
iclk = np.bincount(X.li, minlength=P.NI)          # item clicks in the log before c
print("item clicks before c: quantiles", np.percentile(iclk, [10, 25, 50, 75, 90]))
# pairwise AUC: clicked item vs each non-clicked item in the same event, split by the NON-clicked item's click count
S = s.reshape(-1, 10); Y = X.Y; has = X.has
C = iclk[it].reshape(-1, 10)
sc = S[has][Y[has] == 1][:, None]; Sn, Cn, Yn = S[has], C[has], Y[has]
cc = C[has][Y[has] == 1]
win = (sc > Sn) + 0.5 * (sc == Sn)
for lo, hi in [(0, 5), (5, 15), (15, 40), (40, 1e9)]:
    mm = (Yn == 0) & (Cn >= lo) & (Cn < hi)
    print(f"  non-clicked item with {lo}-{hi} clicks: pair-AUC {win[mm].mean():.4f}  ({mm.sum():,} pairs)")
for lo, hi in [(0, 5), (5, 15), (15, 40), (40, 1e9)]:
    mm = (cc >= lo) & (cc < hi)
    print(f"  CLICKED item with {lo}-{hi} clicks: pair-AUC {win[mm].mean():.4f}  ({mm.sum():,} events)")
