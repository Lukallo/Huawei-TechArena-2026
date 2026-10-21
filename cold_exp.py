import numpy as np
import taste_exp as X
P, T, c = X.P, X.T, X.c
F32 = np.float32
z = np.load(f"data/ft_c{int(c)}_k12_r0.4_c0.35_e8.npz"); V, b = z["V"], z["b"]
ue = T["e_user"][X.evs]; it = X.it
cnt = np.bincount(X.lu, minlength=P.NU)[:, None].astype(F32)
Qc = np.zeros((P.NU, 12), F32); np.add.at(Qc, X.lu, V[X.li]); Qc /= np.maximum(cnt, 1)
m = (T["r_ts"] < c) & (T["r_click"] == 0)
su, si = T["r_user"][m], T["r_item"][m]
ns = np.bincount(su, minlength=P.NU)[:, None].astype(F32)
Qs = np.zeros_like(Qc); np.add.at(Qs, su, V[si]); Qs /= np.maximum(ns, 1)
Yev = T["r_click"][X.rows if hasattr(X, "rows") else None] if False else None
ucl = cnt[ue, 0]
qs = np.percentile(ucl, [33, 67]); strata = {"few": ucl < qs[0], "mid": (ucl >= qs[0]) & (ucl < qs[1]), "many": ucl >= qs[1]}
has = X.has
def within_sub(score, mev):
    S = score.reshape(-1, 10)[has & mev]; Yc = X.Y[has & mev]; sc = S[Yc == 1][:, None]
    return float(((S < sc).sum(1) + 0.5 * ((S == sc).sum(1) - 1)).mean() / 9)
print("click-count thirds:", qs)
for beta in (0.6, 0.8, 1.0, 1.3):
    for k0 in (0, 20, 50):
        w = ns / (ns + k0) if k0 else np.ones_like(ns)
        Q = Qc - beta * w * Qs
        s = np.einsum("rd,rd->r", Q[ue][X.ev_local], V[it]) + b[it, 0]
        print(f"beta {beta} k0 {k0:>2}: " + "  ".join(f"{k} {within_sub(s, mv):.4f}" for k, mv in strata.items()) + f"  | all {X.within_auc(s):.4f}", flush=True)
# shrink toward the population mean taste for low-click users (prior strength k1 clicks)
pop = Qc[cnt[:, 0] > 0].mean(0)
for k1 in (2, 5, 10):
    Qp = (cnt * Qc + k1 * pop) / (cnt + k1) - 0.8 * (ns / (ns + 50)) * Qs
    s = np.einsum("rd,rd->r", Qp[ue][X.ev_local], V[it]) + b[it, 0]
    print(f"pop-shrink k1={k1}: " + "  ".join(f"{k} {within_sub(s, mv):.4f}" for k, mv in strata.items()) + f"  | all {X.within_auc(s):.4f}", flush=True)
