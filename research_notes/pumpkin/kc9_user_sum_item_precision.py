# Structural check: the USER posterior sums UNIT item vectors (Qsum of Vs), so a click on a 1-click item (direction ~50% wrong)
# counts as much as a click on a 500-click item. Bayes: M_u = beta * sum_j A(kappa_j) v_j. Test on the held-out last day.
import sys, numpy as np
from sklearn.metrics import roc_auc_score
from scipy.special import ive
D = sys.argv[1]; C5, C6 = 1737849600, 1737936000; d = 8
V5 = np.load(f"{D}/sphfit_c1737849600_k24_lw.npy").astype(np.float64)
T = np.load(f"{D}/data/train.npz"); NU = int(np.load(f"{D}/data/meta.npz")["n_users"]); NI = len(V5)
ru, ri, rc, rev = T["r_user"], T["r_item"], T["r_click"].astype(bool), T["r_ev"]; ets = T["e_ts"]
rt = ets[rev]; pre = rt < C5; post = (rt >= C5) & (rt < C6)
n_pre = np.bincount(ri[pre & rc], minlength=NI).astype(float); m_pre = np.bincount(ri[pre], minlength=NI).astype(float)
nu_pre = np.bincount(ru[pre & rc], minlength=NU)
pu, pi, py = ru[post], ri[post], rc[post]
def log_cd(k): k = np.maximum(k, 1e-6); return (d/2 - 1) * np.log(k) - (d/2) * np.log(2*np.pi) - (np.log(ive(d/2 - 1, k)) + k)
def A(k): k = np.maximum(k, 1e-6); return ive(d/2, k) / ive(d/2 - 1, k)
beta, w = 4.6, 0.03
A_item = A(2 * n_pre + 0.1 * m_pre)                         # item-side shrink used for the CANDIDATE (best from kc8)
def user_M(Wc, Ws):
    Q = np.zeros((NU, 8)); np.add.at(Q, ru[pre & rc], V5[ri[pre & rc]] * Wc[ri[pre & rc]][:, None])
    Qs = np.zeros((NU, 8)); np.add.at(Qs, ru[pre & ~rc], V5[ri[pre & ~rc]] * Ws[ri[pre & ~rc]][:, None])
    return beta * (Q - w * Qs)
def predictive(M, Ai):
    kap = np.linalg.norm(M, axis=1); Vi = V5 * Ai[:, None]
    dot = np.einsum("ij,ij->i", M[pu], Vi[pi]); nb = np.linalg.norm(Vi[pi], axis=1)
    k2 = np.sqrt(np.maximum(kap[pu] ** 2 + (beta * nb) ** 2 + 2 * beta * dot, 1e-12))
    return log_cd(kap[pu]) - log_cd(k2)
ones = np.ones(NI)
variants = [("unit v in user sum (shipped form)", ones, ones), ("A(2n_j) on clicked only", A(2 * n_pre), ones), ("A(2n+0.1m) on clicked only", A_item, ones),
            ("A(2n+0.1m) on clicked AND skipped", A_item, A_item), ("sqrt(A(2n+0.1m)) on clicked", np.sqrt(A_item), ones), ("A(2n+0.1m)^2 on clicked", A_item ** 2, ones)]
sl = {"ALL": np.ones(len(pu), bool), "users<=2 clk": nu_pre[pu] <= 2, "users 3-9": (nu_pre[pu] >= 3) & (nu_pre[pu] <= 9), "users>=10": nu_pre[pu] >= 10}
print(f"item-side A for candidate = A(2n+0.1m) throughout; beta {beta}, skip w {w}; held-out day rows {len(pu):,}")
for name, Wc, Ws in variants:
    s = predictive(user_M(Wc, Ws), A_item)
    print(f"  {name:38s} " + "  ".join(f"{k}:{roc_auc_score(py[v], s[v]):.4f}" for k, v in sl.items()))
# how often is a thin user's evidence a rare item?  share of pre-C5 clicks on items with <3 / <10 pre clicks, by user bucket
cl_u, cl_i = ru[pre & rc], ri[pre & rc]
for lo, hi in ((1, 2), (3, 9), (10, 10**9)):
    m = (nu_pre[cl_u] >= lo) & (nu_pre[cl_u] <= hi)
    print(f"  users with {lo}-{hi} clicks: share of their clicks on items with <3 pre clicks {np.mean(n_pre[cl_i[m]] < 3):.3f}, <10 {np.mean(n_pre[cl_i[m]] < 10):.3f}, mean A_item of clicked items {A_item[cl_i[m]].mean():.3f}")
