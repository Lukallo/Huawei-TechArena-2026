import sys, numpy as np
from sklearn.metrics import roc_auc_score
from scipy.special import ive
D = sys.argv[1]; C5, C6 = 1737849600, 1737936000
V5 = np.load(f"{D}/sphfit_c1737849600_k24_lw.npy").astype(np.float64)
T = np.load(f"{D}/data/train.npz"); NU = int(np.load(f"{D}/data/meta.npz")["n_users"]); NI = len(V5)
ru, ri, rc, rev = T["r_user"], T["r_item"], T["r_click"].astype(bool), T["r_ev"]; ets = T["e_ts"]
rt = ets[rev]; pre = rt < C5; post = (rt >= C5) & (rt < C6)
n_pre = np.bincount(ri[pre & rc], minlength=NI); m_pre = np.bincount(ri[pre], minlength=NI)
U = np.zeros((NU, 8)); np.add.at(U, ru[pre & rc], V5[ri[pre & rc]]); Us = np.zeros((NU, 8)); np.add.at(Us, ru[pre & ~rc], V5[ri[pre & ~rc]])
U = U - 0.03 * Us; Ud = U / np.maximum(np.linalg.norm(U, axis=1), 1e-9)[:, None]; nu_pre = np.bincount(ru[pre & rc], minlength=NU)
pu, pi, py = ru[post], ri[post], rc[post]; has_u = nu_pre[pu] >= 3; H = has_u
def A(k): k = np.maximum(k, 1e-6); return ive(4, k) / ive(3, k)
dot = np.einsum("ij,ij->i", Ud[pu], V5[pi]); n, m = n_pre[pi].astype(float), m_pre[pi].astype(float)
auc = lambda s: roc_auc_score(py[H], s[H]); rare = H & (n < 3)
auc_r = lambda s: roc_auc_score(py[rare], s[rare])
print(f"raw u.v {auc(dot):.4f} (rare rows {auc_r(dot):.4f}) | pipeline-style A(2 clicks)*u.v {auc(A(2*n)*dot):.4f} (rare {auc_r(A(2*n)*dot):.4f})")
print("clicks+impressions concentration  : " + "  ".join(f"a={a},b={b}:{auc(A(a*n+b*m)*dot):.4f}" for a, b in ((2,0.05),(2,0.1),(2,0.2),(2,0.5),(1,0.2),(0,0.1),(0,0.2),(0,0.5),(0,2))))
print("popularity-only controls          : " + "  ".join(f"{t}:{auc(s):.4f}" for t, s in (("u.v+0.02log m", dot+0.02*np.log1p(m)), ("u.v+0.05log m", dot+0.05*np.log1p(m)), ("u.v+0.1log m", dot+0.1*np.log1p(m)), ("u.v*log m", dot*np.log1p(m)), ("log m alone", np.log1p(m)), ("u.v+0.05log n", dot+0.05*np.log1p(n)))))
print("item CTR control                  : " + "  ".join(f"{t}:{auc(s):.4f}" for t, s in (("u.v+ctr*1", dot+ (n+0.5)/(m+10)), ("u.v+ctr*3", dot+3*(n+0.5)/(m+10)), ("ctr alone", (n+0.5)/(m+10)))))
# rare-row (n<3) view: is the gain on rare rows real with impressions in the concentration?
print("rare rows (n<3) with concentration: " + "  ".join(f"a={a},b={b}:{auc_r(A(a*n+b*m)*dot):.4f}" for a, b in ((2,0),(2,0.05),(2,0.1),(2,0.2),(0,0.2))))
# does per-bucket AUC change?  (within-bucket AUC is scale-invariant for a=0 only if the bucket has equal m; show n=0 bucket split by impressions)
z = H & (n == 0); lo = z & (m < np.median(m[z])); hi = z & (m >= np.median(m[z]))
print(f"0-click items: AUC of u.v on low-impression half {roc_auc_score(py[lo], dot[lo]):.4f} (median m {np.median(m[lo]):.0f}) vs high-impression half {roc_auc_score(py[hi], dot[hi]):.4f} (median m {np.median(m[hi]):.0f})")
