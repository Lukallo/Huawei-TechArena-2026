import numpy as np
import taste_exp as X
P, T, c = X.P, X.T, X.c
F32 = np.float32
z = np.load(f"data/ft_c{int(c)}_k12_r0.4_c0.35_e8.npz"); V0, b = z["V"], z["b"]
ue = T["e_user"][X.evs]; it = X.it
cntu = np.bincount(X.lu, minlength=P.NU)[:, None]
m = (T["r_ts"] < c) & (T["r_click"] == 0); su, si = T["r_user"][m], T["r_item"][m]
ns = np.bincount(su, minlength=P.NU)[:, None].astype(F32)
iclk = np.bincount(X.li, minlength=P.NI)
def evaluate(V, bb, name):
    Q = np.zeros((P.NU, V.shape[1]), F32); np.add.at(Q, X.lu, V[X.li]); Q /= np.maximum(cntu, 1)
    Qs = np.zeros_like(Q); np.add.at(Qs, su, V[si]); Qs /= np.maximum(ns, 1)
    s = np.einsum("rd,rd->r", (Q - 0.8 * (ns / (ns + 50)) * Qs)[ue][X.ev_local], V[it]) + bb[it, 0]
    S = s.reshape(-1, 10)[X.has]; Yc = X.Y[X.has]; sc = S[Yc == 1][:, None]
    win = ((sc > S) + 0.5 * (sc == S))[Yc == 0].reshape(len(S), 9).mean(1)
    rare = iclk[it].reshape(-1, 10)[X.has][Yc == 1] < 15
    print(f"{name:42s} within-AUC {X.within_auc(s):.4f}  rare-clicked {win[rare].mean():.4f}", flush=True)
nrm = np.linalg.norm(V0, axis=1, keepdims=True)
print("norm vs item clicks: corr", round(float(np.corrcoef(nrm[:, 0], np.log1p(iclk))[0, 1]), 3))
evaluate(V0, b, "current fine-tuned vectors")
Vs = V0 / nrm * np.median(nrm)
evaluate(Vs, b, "all vectors forced to the same length")
evaluate(Vs, np.zeros_like(b), "same length, no item bias")
mu = V0.mean(0); W = np.linalg.svd(V0 - mu, full_matrices=False)[2]
for d in (8, 9, 10):
    Pd = (V0 - mu) @ W[:d].T
    Pd = Pd / np.linalg.norm(Pd, axis=1, keepdims=True) * np.median(nrm)
    evaluate(Pd.astype(F32), b, f"projected to top-{d} dims + same length")
print("--- refinements ---", flush=True)
for d in (6, 7, 8):
    Pd = (V0 - mu) @ W[:d].T
    Pd = (Pd / np.linalg.norm(Pd, axis=1, keepdims=True) * np.median(nrm)).astype(F32)
    evaluate(Pd, b, f"top-{d} + same length, with bias")
    evaluate(Pd, np.zeros_like(b), f"top-{d} + same length, NO bias")
    for sc in (0.5, 2.0):
        evaluate(Pd, b * sc, f"top-{d} + same length, bias x{sc}")
# without centering (sphere centred at the origin)
P8 = V0 @ np.linalg.svd(V0, full_matrices=False)[2][:8].T
evaluate((P8 / np.linalg.norm(P8, axis=1, keepdims=True) * np.median(nrm)).astype(F32), np.zeros_like(b), "top-8 uncentred + same length, NO bias")
