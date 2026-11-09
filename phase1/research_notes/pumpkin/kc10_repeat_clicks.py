# Structural check: repeated clicks on the SAME item are summed at full weight in the user posterior. Alternatives: count each
# distinct item once, or down-weight the r-th repeat by 1/r. Held-out last day, vMF predictive, item A(2n+0.1m).
import sys, numpy as np
from sklearn.metrics import roc_auc_score
from scipy.special import ive
D = sys.argv[1]; C5, C6 = 1737849600, 1737936000; d = 8
V5 = np.load(f"{D}/sphfit_c1737849600_k24_lw.npy").astype(np.float64)
T = np.load(f"{D}/data/train.npz"); NU = int(np.load(f"{D}/data/meta.npz")["n_users"]); NI = len(V5)
ru, ri, rc, rev = T["r_user"], T["r_item"], T["r_click"].astype(bool), T["r_ev"]; ets = T["e_ts"]
rt = ets[rev]; pre = rt < C5; post = (rt >= C5) & (rt < C6)
n_pre = np.bincount(ri[pre & rc], minlength=NI).astype(float); m_pre = np.bincount(ri[pre], minlength=NI).astype(float)
nu_pre = np.bincount(ru[pre & rc], minlength=NU); pu, pi, py = ru[post], ri[post], rc[post]
def log_cd(k): k = np.maximum(k, 1e-6); return (d/2 - 1) * np.log(k) - (d/2) * np.log(2*np.pi) - (np.log(ive(d/2 - 1, k)) + k)
def A(k): k = np.maximum(k, 1e-6); return ive(d/2, k) / ive(d/2 - 1, k)
beta, w = 4.6, 0.03; Ai = A(2 * n_pre + 0.1 * m_pre)
cu, ci, ct = ru[pre & rc], ri[pre & rc], rt[pre & rc]
o = np.lexsort((ct, ci, cu)); cu, ci = cu[o], ci[o]
key = cu.astype(np.int64) * NI + ci; first = np.r_[True, key[1:] != key[:-1]]
grp = np.cumsum(first) - 1; pos = np.arange(len(key)) - np.flatnonzero(first)[grp]   # 0 for first click on (user,item), 1 for 2nd repeat...
print(f"pre-C5 clicks {len(cu):,}; repeat clicks (same user,item again) {np.mean(pos>0):.3f}; users<=2 clicks: repeat share {np.mean(pos[nu_pre[cu]<=2]>0):.3f}; >=10: {np.mean(pos[nu_pre[cu]>=10]>0):.3f}")
Qs = np.zeros((NU, 8)); np.add.at(Qs, ru[pre & ~rc], V5[ri[pre & ~rc]])
sl = {"ALL": np.ones(len(pu), bool), "users<=2 clk": nu_pre[pu] <= 2, "users 3-9": (nu_pre[pu] >= 3) & (nu_pre[pu] <= 9), "users>=10": nu_pre[pu] >= 10}
for name, wt in (("each click full weight (shipped)", np.ones(len(cu))), ("distinct items once", (pos == 0).astype(float)), ("r-th repeat weight 1/r", 1.0 / (pos + 1)), ("repeat weight 0.5", np.where(pos > 0, 0.5, 1.0)), ("repeats weight 1.5 (more evidence)", np.where(pos > 0, 1.5, 1.0))):
    Q = np.zeros((NU, 8)); np.add.at(Q, cu, V5[ci] * wt[:, None]); M = beta * (Q - w * Qs); kap = np.linalg.norm(M, axis=1)
    Vi = V5 * Ai[:, None]; dot = np.einsum("ij,ij->i", M[pu], Vi[pi]); nb = np.linalg.norm(Vi[pi], axis=1)
    s = log_cd(kap[pu]) - log_cd(np.sqrt(np.maximum(kap[pu] ** 2 + (beta * nb) ** 2 + 2 * beta * dot, 1e-12)))
    print(f"  {name:36s} " + "  ".join(f"{k}:{roc_auc_score(py[v], s[v]):.4f}" for k, v in sl.items()))
