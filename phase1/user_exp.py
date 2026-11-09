import sys, numpy as np
from taste_exp import *  # noqa
c6 = int(c)
z = np.load(f"data/ft_c{c6}_k12_r0.4_c0.35_e8.npz"); V, b = z["V"], z["b"]
ue = T["e_user"][evs]
cnt = np.bincount(lu, minlength=P.NU)[:, None]
Qc = np.zeros((P.NU, V.shape[1]), np.float32); np.add.at(Qc, lu, V[li]); Qc /= np.maximum(cnt, 1)
# skipped items: shown in train rows before c and not clicked; split by whether the event had a click
m = T["r_ts"] < c
ev_has = np.bincount(T["r_ev"], weights=T["r_click"], minlength=len(T["e_ts"])) > 0
mm = m & (T["r_click"] == 0)
su, si = T["r_user"][mm], T["r_item"][mm]
cn = np.bincount(su, minlength=P.NU)[:, None]
Qn = np.zeros_like(Qc); np.add.at(Qn, su, V[si]); Qn /= np.maximum(cn, 1)
for beta in (-0.4, -0.6, -0.8, -1.0, -1.3):
    q = Qc + beta * Qn
    s = np.einsum("rd,rd->r", q[ue][ev_local], V[it]) + b[it, 0]
    print(f"all skipped beta {beta:+.1f}: within-AUC {within_auc(s):.4f}", flush=True)
# shrink toward clicks depending on how many clicks the user has (Bayesian-ish)
for beta, k0 in ((-0.8, 20), (-0.8, 50)):
    wgt = (cn / (cn + k0)).astype(np.float32)
    q = Qc + beta * wgt * Qn
    s = np.einsum("rd,rd->r", q[ue][ev_local], V[it]) + b[it, 0]
    print(f"all skipped beta {beta:+.1f} shrink k0={k0}: within-AUC {within_auc(s):.4f}", flush=True)
