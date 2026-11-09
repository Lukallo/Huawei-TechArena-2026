import numpy as np
D = "data_twin_b67"; F32 = np.float32; DAY, T0 = 86400, 1737331200; c = T0 + 6 * DAY
T = dict(np.load(f"{D}/train.npz")); tr = np.load(f"{D}/truth.npz"); NU, NI = 54456, 50000
Ut, Vt = tr["U"], tr["V"]; T["r_ts"] = T["e_ts"][T["r_ev"]]
z = np.load(f"{D}/ft_c{c}_k14_r0.4_c0.35_e8.npz"); Vf = z["V"]
Vc = Vf - Vf.mean(0); W = np.linalg.svd(Vc, full_matrices=False)[2][:8]
Ve = Vc @ W.T; Ve = (Ve / np.linalg.norm(Ve, axis=1, keepdims=True)).astype(F32)
# align estimated item vectors to the truth (orthogonal Procrustes) to measure item estimation error
M = Ve.T @ Vt; Uo, _, Wo = np.linalg.svd(M); Rot = Uo @ Wo
cosv = np.einsum("ij,ij->i", Ve @ Rot, Vt)
# click log (from twin histories) before c
hu = T["e_user"][np.repeat(np.arange(len(T["e_ts"])), np.diff(T["h_off"]))]
key = np.unique((hu.astype(np.int64) * NI + T["h_item"]) * 2**21 + (T["h_ts"] - T["h_ts"].min()) // 60)
lu = ((key // 2**21) // NI).astype(int); li = ((key // 2**21) % NI).astype(int); lt = (key % 2**21) * 60 + T["h_ts"].min()
k = lt < c; lu, li = lu[k], li[k]
icl = np.bincount(li, minlength=NI)
print(f"item vector error (cos to truth after alignment): median {np.median(cosv):.3f}; items with <15 clicks {np.median(cosv[icl < 15]):.3f}; >=40 clicks {np.median(cosv[icl >= 40]):.3f}")
# validation events = first events on day 6
m6 = np.where((T["e_ts"] >= c) & (T["e_ts"] < c + DAY))[0]; _, f = np.unique(T["e_user"][m6], return_index=True); evs = np.sort(m6[f])
o = np.argsort(T["r_ev"], kind="stable"); C = T["r_item"][o].reshape(-1, 10)[evs]; Y = T["r_click"][o].reshape(-1, 10)[evs]
has = Y.max(1) == 1; ue = T["e_user"][evs]
mt = (T["r_ts"] < c) & (T["r_click"] == 0); su, si = T["r_user"][mt], T["r_item"][mt]
ns = np.bincount(su, minlength=NU)[:, None]; nc = np.bincount(lu, minlength=NU)[:, None]
def roc_user(V):
    Qa = np.zeros((NU, 8), F32); np.add.at(Qa, lu, V[li]); Qa /= np.maximum(nc, 1)
    Qb = np.zeros((NU, 8), F32); np.add.at(Qb, su, V[si]); Qb /= np.maximum(ns, 1)
    return Qa - 0.8 * (ns / (ns + 50)) * Qb
def within(Uq, V):
    S = np.einsum("ed,ekd->ek", Uq[ue], V[C])[has]; sc = S[Y[has] == 1][:, None]
    return float(((sc > S) + 0.5 * (sc == S)).sum(1).mean() / 9 - 1 / 18)
Ve_al = (Ve @ Rot).astype(F32)
print(f"within-event: TRUE users + TRUE items      {within(Ut, Vt):.4f}  (ceiling of the taste term)")
print(f"within-event: TRUE users + ESTIMATED items {within(Ut, Ve_al):.4f}")
print(f"within-event: Rocchio users(true items) + TRUE items {within(roc_user(Vt), Vt):.4f}")
print(f"within-event: Rocchio users + ESTIMATED items (= our pipeline's taste) {within(roc_user(Ve_al), Ve_al):.4f}")
u_est = roc_user(Vt); cu = np.einsum("ij,ij->i", u_est / (np.linalg.norm(u_est, axis=1, keepdims=True) + 1e-9), Ut)
print(f"user vector error (cos of Rocchio-from-true-items to true user): median {np.median(cu[nc[:, 0] > 0]):.3f}")
