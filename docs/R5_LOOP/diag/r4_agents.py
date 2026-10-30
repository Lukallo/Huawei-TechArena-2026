# Discoverer round 4, part c: is the ~19-D exposure space a set of discrete item groups ("agents" competing for
# attention)? If items belong to K groups, the impression SVD factors of well-measured items sit near K points, and a
# per-user x per-group click rate is a sharper, more data-efficient feature than e_u . f_i.
#  1 clusterability of item factors (popular items): k-means inertia curve, cos to own centre, null = Gaussian
#    with the same covariance
#  2 if groups exist: per-user group CTR (pre-cutoff clicks / impressions, shrunk) as a within-event score on
#    VAL_DAY=4 fresh rows, alone and with taste + e_u cos
import time, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.cluster import KMeans
t0 = time.time(); T0, DAY = 1737331200, 86400; C = T0 + 4 * DAY; NU, NI = 54456, 50000; F32 = np.float32
unit = lambda A: A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)
T = np.load('data/train.npz')
r_item = T['r_item'].astype(np.int64); r_ev = T['r_ev']; ets = T['e_ts']; eu = T['e_user'].astype(np.int64)
o2 = np.argsort(r_ev, kind='stable'); cand = r_item[o2].reshape(-1, 10); ycl = T['r_click'][o2].reshape(-1, 10).astype(bool); del o2
def basis(cut, k=24):
    pe = np.flatnonzero(ets < cut); Iu = np.repeat(eu[pe], 10); Ii = cand[pe].ravel(); Iy = ycl[pe].ravel()
    key = np.unique(Iu * NI + Ii); M = sp.csr_matrix((np.ones(len(key), F32), (key // NI, key % NI)), shape=(NU, NI))
    rr = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
    _, s, Vt = svds((sp.diags(1 / np.maximum(rr, 1) ** .5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** .5)).astype(np.float64), k=k, random_state=0)
    o = np.argsort(-s); return unit(unit(Vt[o].T * np.sqrt(s[o]))[:, 1:]).astype(F32), s[o], Iu, Ii, Iy
Gall, sv, _, _, _ = basis(T0 + 7 * DAY, 40)                     # all train impressions: best-measured items (diagnostic only)
print('singular values (all train, k=40):', np.round(sv[:40] / sv[1], 3).tolist(), flush=True)
nimp = np.bincount(r_item, minlength=NI)
top = np.argsort(-nimp)[:8000]; Gt = Gall[top][:, :19]                  # 19 replicable dims, popular items
rng = np.random.default_rng(0)
Gn = unit(rng.multivariate_normal(np.zeros(Gt.shape[1]), np.cov(Gt.T), len(Gt))).astype(F32)
print('\n[1] k-means on 8000 most-shown items, 19 dims (unit rows): inertia real / Gaussian null, mean cos to centre')
for K in (5, 10, 15, 20, 25, 30, 40, 60):
    a = KMeans(K, n_init=2, random_state=0).fit(Gt); b = KMeans(K, n_init=2, random_state=0).fit(Gn)
    ca = (Gt * unit(a.cluster_centers_)[a.labels_]).sum(1); cb = (Gn * unit(b.cluster_centers_)[b.labels_]).sum(1)
    print(f'  K={K:2d}: inertia {a.inertia_:8.1f} / {b.inertia_:8.1f}  ratio {a.inertia_ / b.inertia_:.3f}  cos-to-centre {ca.mean():.3f} / {cb.mean():.3f}'
          f'  (p10 {np.quantile(ca, .1):.3f})', flush=True)
# nearest-neighbour gap: in discrete groups, an item's 1st NN and its 50th NN are both near 1
S = Gt[:2000] @ Gt.T; S[np.arange(2000), np.arange(2000)] = -1; Ss = -np.sort(-S, 1)
Sn = Gn[:2000] @ Gn.T; Sn[np.arange(2000), np.arange(2000)] = -1; Sns = -np.sort(-Sn, 1)
print('  NN cos at rank 1/10/50/200/1000 real:', np.round(Ss[:, [0, 9, 49, 199, 999]].mean(0), 3).tolist(),
      ' null:', np.round(Sns[:, [0, 9, 49, 199, 999]].mean(0), 3).tolist(), flush=True)
del S, Sn, Gall

# 2 per-user group CTR at the VAL_DAY=4 cutoff, within-event on fresh rows
G, _, Iu, Ii, Iy = basis(C)
vev = np.flatnonzero(ets >= C); vev = vev[np.unique(eu[vev], return_index=True)[1]]
U_ = eu[vev]; Cv = cand[vev]; Yv = ycl[vev]
ck = np.unique(Iu[Iy] * NI + Ii[Iy]); fresh = ~np.isin(U_[:, None] * NI + Cv, ck)
nimp_u = np.bincount(Iu, minlength=NU); ncl_u = np.bincount(Iu[Iy], minlength=NU)
M0 = fresh & ((nimp_u[U_] >= 30) & (ncl_u[U_] >= 3))[:, None]
def within(Sc, M=M0):
    ok = ((Yv & M).sum(1) == 1) & ((M & ~Yv).sum(1) > 0); s_, y, m = Sc[ok], Yv[ok], M[ok]; sc = s_[y & m][:, None]; neg = m & ~y
    return ((((s_ < sc) & neg).sum(1) + 0.5 * ((s_ == sc) & neg).sum(1)) / neg.sum(1)).mean()
Es = np.zeros((NU, 23)); np.add.at(Es, Iu[~Iy], G[Ii[~Iy]]); Es = unit(Es).astype(F32)
xs = np.einsum('bd,bkd->bk', Es[U_], G[Cv])
print(f'\n[2] fresh rows {M0.sum():,}; e_u cos within {within(xs):.4f}', flush=True)
gctr = Iy.mean()
for K in (10, 20, 40, 80):
    lab = KMeans(K, n_init=2, random_state=0).fit(G[np.argsort(-np.bincount(Ii, minlength=NI))[:15000], :19]).predict(G[:, :19])
    ki = lab[Ii]; key_ = Iu * K + ki
    imp_uk = np.bincount(key_, minlength=NU * K); clk_uk = np.bincount(key_[Iy], minlength=NU * K)
    gk = np.bincount(ki[Iy], minlength=K) / np.bincount(ki, minlength=K)
    q = U_[:, None] * K + lab[Cv]
    ctr = (clk_uk[q] + 20 * gk[lab[Cv]]) / (imp_uk[q] + 20)
    share = imp_uk[q] / np.maximum(nimp_u[U_], 1)[:, None]
    ccl = clk_uk[q] / np.maximum(ncl_u[U_], 1)[:, None]                      # user's click share on the group
    print(f'  K={K:2d}: group CTR within {within(np.log(ctr)):.4f}  group impression share {within(share):.4f}  group click share {within(ccl):.4f}', flush=True)
print(f'done [{time.time()-t0:.0f}s]')
