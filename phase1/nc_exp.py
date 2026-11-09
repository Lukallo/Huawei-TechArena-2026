import numpy as np
from softmax_ft import finetune_nc, F32
import taste_exp as X
P, T, c = X.P, X.T, X.c
Vn = X.embed(12, 0.4, 0.35)
allH, _, _ = P.padded_hist(T, np.arange(len(T["e_ts"])))
o = np.argsort(T["r_ev"], kind="stable")
items_by_ev = T["r_item"][o].reshape(-1, 10); y_by_ev = T["r_click"][o].reshape(-1, 10)
tr = np.where(T["e_ts"] < c)[0]
cpos = np.where(y_by_ev[tr].max(1) == 1, y_by_ev[tr].argmax(1), 10)
print(f"training events {len(tr):,} (no-click {np.mean(cpos == 10):.3f})", flush=True)
ue = T["e_user"][X.evs]
m = (T["r_ts"] < c) & (T["r_click"] == 0); su, si = T["r_user"][m], T["r_item"][m]
ns = np.bincount(su, minlength=P.NU)[:, None].astype(F32); cntu = np.bincount(X.lu, minlength=P.NU)[:, None]
iclk = np.bincount(X.li, minlength=P.NI)
def ev_fn(V, b):
    Q = np.zeros((P.NU, V.shape[1]), F32); np.add.at(Q, X.lu, V[X.li]); Q /= np.maximum(cntu, 1)
    Qs = np.zeros_like(Q); np.add.at(Qs, su, V[si]); Qs /= np.maximum(ns, 1)
    Qr = Q - 0.8 * (ns / (ns + 50)) * Qs
    s = np.einsum("rd,rd->r", Qr[ue][X.ev_local], V[X.it]) + b[X.it, 0]
    S = s.reshape(-1, 10)[X.has]; Yc = X.Y[X.has]; sc = S[Yc == 1][:, None]
    win = ((sc > S) + 0.5 * (sc == S))[Yc == 0].reshape(len(S), 9).mean(1)
    rare = iclk[X.it].reshape(-1, 10)[X.has][Yc == 1] < 15
    return f"| within-AUC {X.within_auc(s):.4f}  rare-clicked {win[rare].mean():.4f}"
z = np.load(f"data/ft_c{int(c)}_k12_r0.4_c0.35_e8.npz")
print("current fine-tuned vectors (clicked events only):", ev_fn(z["V"], z["b"]), flush=True)
V2, b2, a2 = finetune_nc(Vn, items_by_ev[tr], cpos, allH[tr], epochs=7, eval_fn=ev_fn)
np.savez("data/nc_test_day6.npz", V=V2, b=b2, a=a2)
# complementarity: average the two models' scores (each standardised)
def scores(V, b):
    Q = np.zeros((P.NU, V.shape[1]), F32); np.add.at(Q, X.lu, V[X.li]); Q /= np.maximum(cntu, 1)
    Qs = np.zeros_like(Q); np.add.at(Qs, su, V[si]); Qs /= np.maximum(ns, 1)
    s = np.einsum("rd,rd->r", (Q - 0.8 * (ns / (ns + 50)) * Qs)[ue][X.ev_local], V[X.it]) + b[X.it, 0]
    return (s - s.mean()) / s.std()
s1, s2 = scores(z["V"], z["b"]), scores(V2, b2)
for w in (0.3, 0.5):
    print(f"average of old and no-click vectors (w={w}): within-AUC {X.within_auc((1 - w) * s1 + w * s2):.4f}", flush=True)
