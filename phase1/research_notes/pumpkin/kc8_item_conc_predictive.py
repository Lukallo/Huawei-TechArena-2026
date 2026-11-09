# Does the impression-aware item concentration survive inside the vMF posterior-PREDICTIVE score the pipeline actually uses?
# pp = log C_d(kappa_u) - log C_d(|kappa_u mu_u + beta A_j v_j|)  (posterior_exp.py form), items scaled by A_j.
import sys, numpy as np
from sklearn.metrics import roc_auc_score
from scipy.special import ive
D = sys.argv[1]; C5, C6 = 1737849600, 1737936000; d = 8
V5 = np.load(f"{D}/sphfit_c1737849600_k24_lw.npy").astype(np.float64)
T = np.load(f"{D}/data/train.npz"); NU = int(np.load(f"{D}/data/meta.npz")["n_users"]); NI = len(V5)
ru, ri, rc, rev = T["r_user"], T["r_item"], T["r_click"].astype(bool), T["r_ev"]; ets = T["e_ts"]
rt = ets[rev]; pre = rt < C5; post = (rt >= C5) & (rt < C6)
n_pre = np.bincount(ri[pre & rc], minlength=NI).astype(float); m_pre = np.bincount(ri[pre], minlength=NI).astype(float)
Q = np.zeros((NU, 8)); np.add.at(Q, ru[pre & rc], V5[ri[pre & rc]]); Qs = np.zeros((NU, 8)); np.add.at(Qs, ru[pre & ~rc], V5[ri[pre & ~rc]])
nu_pre = np.bincount(ru[pre & rc], minlength=NU)
pu, pi, py, pe = ru[post], ri[post], rc[post], rev[post]
def log_cd(k): k = np.maximum(k, 1e-6); return (d/2 - 1) * np.log(k) - (d/2) * np.log(2*np.pi) - (np.log(ive(d/2 - 1, k)) + k)
def A(k): k = np.maximum(k, 1e-6); return ive(d/2, k) / ive(d/2 - 1, k)
def score(beta, w, a, b):
    M = beta * (Q - w * Qs); kap = np.linalg.norm(M, axis=1)
    Ai = A(a * n_pre + b * m_pre) if (a + b) > 0 else np.ones(NI)
    Vi = V5 * Ai[:, None]; dot = np.einsum("ij,ij->i", M[pu], Vi[pi]); nb = np.linalg.norm(Vi[pi], axis=1)
    k2 = np.sqrt(np.maximum(kap[pu] ** 2 + (beta * nb) ** 2 + 2 * beta * dot, 1e-12))
    return log_cd(kap[pu]) - log_cd(k2)
for beta, w in ((4.6, 0.03), (6.7, 0.1)):
    print(f"beta={beta} skip_w={w}:")
    for sel, tag in ((np.ones(len(pu), bool), "ALL users"), (nu_pre[pu] <= 2, "users with <=2 pre clicks"), (nu_pre[pu] >= 3, "users >=3 clicks")):
        row = []
        for a, b, t in ((0, 0, "no item shrink"), (2, 0, "A(2n) pipeline"), (2.55, 0, "A(2.55n)"), (2, 0.1, "A(2n+0.1m)"), (2.55, 0.1, "A(2.55n+0.1m)"), (1, 0.2, "A(n+0.2m)")):
            s = score(beta, w, a, b); row.append(f"{t}:{roc_auc_score(py[sel], s[sel]):.4f}")
        print(f"   {tag:26s} " + "  ".join(row))
    s0, s1 = score(beta, w, 2, 0), score(beta, w, 2, 0.1); r = n_pre[pi] < 3
    print(f"   rare-item rows (n<3): A(2n) {roc_auc_score(py[r], s0[r]):.4f} -> A(2n+0.1m) {roc_auc_score(py[r], s1[r]):.4f}")
