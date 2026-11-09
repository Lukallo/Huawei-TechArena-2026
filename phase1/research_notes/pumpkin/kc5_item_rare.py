# Item-side precision pre-test. Item vectors fitted at cutoff C5 (sphfit_c1737849600_k24_lw) are evaluated on events in [C5, C6).
# (A) learning curve: AUC of u.v on rows whose candidate item had n_j pre-C5 clicks, by n_j bucket;
# (B) for rare items (n_j < 3) shrink v_j toward the mean vector of co-click / co-exposure neighbours and re-read the AUC;
# (C) stability cos(v_C5, v_C6) by n_j bucket.
import sys, numpy as np, scipy.sparse as sp
from sklearn.metrics import roc_auc_score
D = sys.argv[1]; C5, C6 = 1737849600, 1737936000
V5 = np.load(f"{D}/sphfit_c1737849600_k24_lw.npy").astype(np.float64); V6 = np.load(f"{D}/sphfit_c1737936000_k24_r172.npy").astype(np.float64)
T = np.load(f"{D}/data/train.npz"); NU = int(np.load(f"{D}/data/meta.npz")["n_users"]); NI = len(V5)
ru, ri, rc, rev = T["r_user"], T["r_item"], T["r_click"].astype(bool), T["r_ev"]; ets = T["e_ts"]
print(f"train events {len(ets):,}, ts range {ets.min()}..{ets.max()}; C5 {C5} C6 {C6}; events in [C5,C6): {((ets>=C5)&(ets<C6)).sum():,}")
rt = ets[rev]; pre = rt < C5; post = (rt >= C5) & (rt < C6)
n_pre = np.bincount(ri[pre & rc], minlength=NI); m_pre = np.bincount(ri[pre], minlength=NI)
# user directions from pre rows (skip-aware, lam 0.03)
U = np.zeros((NU, 8)); np.add.at(U, ru[pre & rc], V5[ri[pre & rc]]); Us = np.zeros((NU, 8)); np.add.at(Us, ru[pre & ~rc], V5[ri[pre & ~rc]])
U = U - 0.03 * Us; un = np.linalg.norm(U, axis=1); Ud = U / np.maximum(un, 1e-9)[:, None]
nu_pre = np.bincount(ru[pre & rc], minlength=NU)
pu, pi, py = ru[post], ri[post], rc[post]
has_u = nu_pre[pu] >= 3                                  # only users with a usable direction
def auc_by_bucket(Vx, tag):
    s = np.einsum("ij,ij->i", Ud[pu], Vx[pi])
    out = []
    for lo, hi in ((0, 0), (1, 1), (2, 2), (3, 4), (5, 9), (10, 19), (20, 49), (50, 10**9)):
        m = has_u & (n_pre[pi] >= lo) & (n_pre[pi] <= hi)
        out.append(f"n={lo}" + (f"-{hi}" if hi != lo and hi < 10**9 else ("+" if hi >= 10**9 else "")) + f":{roc_auc_score(py[m], s[m]):.4f}({m.sum()//1000}k)")
    print(f"  {tag:34s} " + "  ".join(out))
print("\n(A) AUC of u.v on post rows by candidate's pre-C5 click count (users with >=3 pre clicks):")
auc_by_bucket(V5, "C5 item vectors (held out)")
auc_by_bucket(V6, "C6 vectors (in-sample, upper ref)")
rng = np.random.default_rng(0); R = rng.standard_normal(V5.shape); R /= np.linalg.norm(R, axis=1, keepdims=True)
auc_by_bucket(R, "random item vectors (floor)")
print("\n(C) cos(v_C5, v_C6) by pre-C5 click count:", "  ".join(f"n={lo}:{np.einsum('ij,ij->i', V5, V6)[(n_pre>=lo)&(n_pre<=hi)].mean():.3f}" for lo, hi in ((0,0),(1,1),(2,2),(3,4),(5,9),(10,19),(20,49),(50,10**9))))
# (B) neighbour means for rare items
rare = n_pre < 3; well = n_pre >= 10
# co-click: items clicked by the same users (pre)
Xc = sp.csr_matrix((np.ones(int((pre & rc).sum())), (ru[pre & rc], ri[pre & rc])), shape=(NU, NI)); Xc.data[:] = 1
CC = (Xc.T @ Xc).tocsr(); CC.setdiag(0); CC.eliminate_zeros()
# co-exposure: items shown in the same events (pre), sampled 1.5M rows for speed
idx = np.flatnonzero(pre); idx = rng.choice(idx, min(len(idx), 1_500_000), replace=False)
Xe = sp.csr_matrix((np.ones(len(idx)), (rev[idx], ri[idx])), shape=(rev.max() + 1, NI)); Xe.data[:] = 1
CE = (Xe.T @ Xe).tocsr(); CE.setdiag(0); CE.eliminate_zeros()
def nbr_mean(C):
    Cw = C.multiply(well[None, :].astype(float)).tocsr()          # only well-estimated neighbours
    M = Cw @ V5; w = np.asarray(Cw.sum(1)).ravel()
    return M / np.maximum(w, 1e-9)[:, None], w
Mcc, wcc = nbr_mean(CC); Mce, wce = nbr_mean(CE)
print(f"\n(B) rare items (n<3): {rare.sum():,}; with >=1 well-estimated co-click nbr {((wcc>0)&rare).sum():,}; co-exposure nbr {((wce>0)&rare).sum():,}")
print(f"    mean |nbr-mean| co-click {np.linalg.norm(Mcc[rare & (wcc>0)], axis=1).mean():.3f}, co-exposure {np.linalg.norm(Mce[rare & (wce>0)], axis=1).mean():.3f} (uniform items -> near 0)")
print(f"    cos(nbr-mean, v_C6) for rare items: co-click {np.einsum('ij,ij->i', Mcc[rare]/np.maximum(np.linalg.norm(Mcc[rare],axis=1,keepdims=True),1e-9), V6[rare]).mean():+.3f}, co-exposure {np.einsum('ij,ij->i', Mce[rare]/np.maximum(np.linalg.norm(Mce[rare],axis=1,keepdims=True),1e-9), V6[rare]).mean():+.3f}")
m = has_u & rare[pi]; s0 = np.einsum("ij,ij->i", Ud[pu], V5[pi]); print(f"    rows with rare candidates: {m.sum():,}; AUC with C5 vector {roc_auc_score(py[m], s0[m]):.4f}; zero vector (popularity-free floor) 0.5")
for name, M in (("co-click", Mcc), ("co-exposure", Mce)):
    res = []
    for ks in (0.5, 1, 2, 4, 8, 1e9):
        Vs = V5.copy(); sh = (np.maximum(n_pre, 0.5)[:, None] * V5 + ks * M); sh /= np.maximum(np.linalg.norm(sh, axis=1, keepdims=True), 1e-9)
        Vs[rare] = sh[rare]; s = np.einsum("ij,ij->i", Ud[pu], Vs[pi]); res.append(f"k_s={ks:g}:{roc_auc_score(py[m], s[m]):.4f}")
    print(f"    shrink rare v_j toward {name:12s} nbr mean (v' ∝ n_j v_j + k_s m_j): " + "  ".join(res))
