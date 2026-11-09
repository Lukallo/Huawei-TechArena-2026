import numpy as np
import taste_exp as X
P, T, c = X.P, X.T, X.c
z = np.load(f"data/ft_c{int(c)}_k12_r0.4_c0.35_e8.npz"); V, b = z["V"], z["b"]
Vn = V / np.linalg.norm(V, axis=1, keepdims=True)
ue = T["e_user"][X.evs]; it = X.it
cnt = np.bincount(X.lu, minlength=P.NU)[:, None]
Qc = np.zeros((P.NU, 12), np.float32); np.add.at(Qc, X.lu, V[X.li]); Qc /= np.maximum(cnt, 1)
m = (T["r_ts"] < c) & (T["r_click"] == 0)
su, si = T["r_user"][m], T["r_item"][m]
ns = np.bincount(su, minlength=P.NU)[:, None]
Qs = np.zeros_like(Qc); np.add.at(Qs, su, V[si]); Qs /= np.maximum(ns, 1)
Qr = Qc - 0.8 * (ns / (ns + 50)) * Qs
base = np.einsum("rd,rd->r", Qr[ue][X.ev_local], V[it]) + b[it, 0]
print("baseline roc within-AUC", round(X.within_auc(base), 4))
# are slates taste-driven? cosine of shown items to user's click taste vs random items
qn = Qc / (np.linalg.norm(Qc, axis=1, keepdims=True) + 1e-9)
shown = np.einsum("rd,rd->r", qn[ue][X.ev_local], Vn[it]).mean()
rnd = np.einsum("rd,rd->r", qn[ue][X.ev_local], Vn[np.random.default_rng(0).integers(0, P.NI, len(it))]).mean()
print(f"mean cos(user taste, shown item) {shown:.4f} vs random item {rnd:.4f}")
# leave-one-out slate mean as extra taste signal
S = V[it].reshape(-1, 10, 12)
loo = (S.sum(1, keepdims=True) - S) / 9
sl = np.einsum("ekd,ekd->ek", loo, S).ravel()
for g in (-0.5, -0.2, 0.2, 0.5, 1.0):
    print(f"  + {g:+.1f} * slate-LOO score: {X.within_auc(base + g * sl):.4f}")
# past slates (all shown items before c, clicked or not) as taste evidence
mm = T["r_ts"] < c
na = np.bincount(T["r_user"][mm], minlength=P.NU)[:, None]
Qa = np.zeros_like(Qc); np.add.at(Qa, T["r_user"][mm], V[T["r_item"][mm]]); Qa /= np.maximum(na, 1)
qa_n = Qa / (np.linalg.norm(Qa, axis=1, keepdims=True) + 1e-9)
print(f"mean cos(user's past-shown centroid, current shown item) {np.einsum('rd,rd->r', qa_n[ue][X.ev_local], Vn[it]).mean():.4f}")
