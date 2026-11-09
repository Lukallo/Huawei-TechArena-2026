# Follow-up: (1) Procrustes-align the C6 fit to the C5 frame, then stability + in-sample reference by bucket;
# (2) does weighting IMPRESSIONS into the per-item concentration (score scale) help global AUC on the held-out day?
import sys, numpy as np
from sklearn.metrics import roc_auc_score
from scipy.special import ive
D = sys.argv[1]; C5, C6 = 1737849600, 1737936000
V5 = np.load(f"{D}/sphfit_c1737849600_k24_lw.npy").astype(np.float64); V6 = np.load(f"{D}/sphfit_c1737936000_k24_r172.npy").astype(np.float64)
T = np.load(f"{D}/data/train.npz"); NU = int(np.load(f"{D}/data/meta.npz")["n_users"]); NI = len(V5)
ru, ri, rc, rev = T["r_user"], T["r_item"], T["r_click"].astype(bool), T["r_ev"]; ets = T["e_ts"]
rt = ets[rev]; pre = rt < C5; post = (rt >= C5) & (rt < C6)
n_pre = np.bincount(ri[pre & rc], minlength=NI); m_pre = np.bincount(ri[pre], minlength=NI)
well = n_pre >= 20
Wm, _, Vt = np.linalg.svd(V6[well].T @ V5[well]); Rot = Wm @ Vt; V6a = V6 @ Rot            # orthogonal Procrustes V6 -> V5 frame
print(f"Procrustes on {well.sum():,} items with >=20 clicks: det {np.linalg.det(Rot):+.0f}, mean cos after alignment (well items) {np.einsum('ij,ij->i', V5[well], V6a[well]).mean():.3f}")
print("(C) cos(v_C5, v_C6 aligned) by pre-C5 click count:", "  ".join(f"n={lo}:{np.einsum('ij,ij->i', V5, V6a)[(n_pre>=lo)&(n_pre<=hi)].mean():.3f}" for lo, hi in ((0,0),(1,1),(2,2),(3,4),(5,9),(10,19),(20,49),(50,10**9))))
print("    impressions m_j (pre) by bucket:                 ", "  ".join(f"n={lo}:{np.median(m_pre[(n_pre>=lo)&(n_pre<=hi)]):.0f}" for lo, hi in ((0,0),(1,1),(2,2),(3,4),(5,9),(10,19),(20,49),(50,10**9))))
U = np.zeros((NU, 8)); np.add.at(U, ru[pre & rc], V5[ri[pre & rc]]); Us = np.zeros((NU, 8)); np.add.at(Us, ru[pre & ~rc], V5[ri[pre & ~rc]])
U = U - 0.03 * Us; un = np.linalg.norm(U, axis=1); Ud = U / np.maximum(un, 1e-9)[:, None]; nu_pre = np.bincount(ru[pre & rc], minlength=NU)
pu, pi, py = ru[post], ri[post], rc[post]; has_u = nu_pre[pu] >= 3
s6 = np.einsum("ij,ij->i", Ud[pu], V6a[pi])
print("(A') C6-aligned (in-sample ref) AUC by bucket:", "  ".join(f"n={lo}:{roc_auc_score(py[has_u&(n_pre[pi]>=lo)&(n_pre[pi]<=hi)], s6[has_u&(n_pre[pi]>=lo)&(n_pre[pi]<=hi)]):.4f}" for lo, hi in ((0,0),(1,1),(2,2),(3,4),(5,9),(10,19),(20,49),(50,10**9))))
# (2) per-item concentration from clicks and impressions: score = A(kappa_j) * u.v_j, A(k) = I_4(k)/I_3(k) (vMF mean resultant length, d=8)
def A(k): k = np.maximum(k, 1e-6); return ive(4, k) / ive(3, k)
dot = np.einsum("ij,ij->i", Ud[pu], V5[pi]); base = roc_auc_score(py[has_u], dot[has_u]); print(f"\n(2) global AUC on held-out day, users>=3 clicks, raw u.v: {base:.4f}")
for a in (1.0, 2.0, 4.0):
    row = []
    for b in (0.0, 0.005, 0.01, 0.02, 0.05, 0.1):
        k = a * n_pre + b * m_pre; s = A(k)[pi] * dot
        row.append(f"b={b:g}:{roc_auc_score(py[has_u], s[has_u]):.4f}")
    print(f"    kappa_j = {a:g}*clicks + b*impressions -> " + "  ".join(row))
# per-bucket view of the best impressions weight
for a, b in ((2.0, 0.0), (2.0, 0.02)):
    k = a * n_pre + b * m_pre; s = A(k)[pi] * dot
    print(f"    a={a} b={b}: AUC rare rows (n<3) {roc_auc_score(py[has_u&(n_pre[pi]<3)], s[has_u&(n_pre[pi]<3)]):.4f}, mid (3-9) {roc_auc_score(py[has_u&(n_pre[pi]>=3)&(n_pre[pi]<10)], s[has_u&(n_pre[pi]>=3)&(n_pre[pi]<10)]):.4f}, global {roc_auc_score(py[has_u], s[has_u]):.4f}")
