# Discoverer round 2: shape of the exposure effect. CTR of non-repeat candidates on VAL_DAY=4 first events by decile of
# cos(e_u, f_i) (impression SVD k=24; e_u = mean factor of the user's pre-cutoff skipped impressions), overall and
# within taste-score terciles (sphere PCs 1-8 mean-history cos). Linear-in-logit => bilinear is the right form.
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
T0 = 1737331200; C = T0 + 4 * 86400; NU, NI = 54456, 50000
T = np.load('data/train.npz'); rev = T['r_ev']; y = T['r_click'].astype(bool); ets = T['e_ts']
eu = T['e_user'].astype(np.int64); ri = T['r_item'].astype(np.int64); pre = ets[rev] < C
key = np.unique(eu[rev[pre]] * NI + ri[pre]); iu = key // NI; ii = key % NI
X = sp.csr_matrix((np.ones(len(iu)), (iu, ii)), shape=(NU, NI))
rn = np.asarray(X.sum(1)).ravel(); X = sp.diags(1 / np.maximum(rn, 1) ** 0.4) @ X
cn = np.asarray(X.sum(0)).ravel(); X = X @ sp.diags(1 / np.maximum(cn, 1) ** 0.35)
_, s, Gt = svds(X, k=24, random_state=0); o = np.argsort(-s); G = Gt[o].T[:, 1:]  # drop the popularity factor
G /= np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-9)
m = pre & ~y; n = np.bincount(eu[rev[m]], minlength=NU)
Eu = np.stack([np.bincount(eu[rev[m]], weights=G[ri[m], k], minlength=NU) for k in range(G.shape[1])], 1) / np.maximum(n, 1)[:, None]
Eu /= np.maximum(np.linalg.norm(Eu, axis=1, keepdims=True), 1e-9)
V = np.load(f'data/ft_c{C}_k20_r0.4_c0.35_e8_w0.5s1t0.npz')['V'].astype(np.float64); Vc = V - V.mean(0)
P = Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:8].T; P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-9
fe = np.flatnonzero(ets >= C); fe = fe[np.unique(eu[fe], return_index=True)[1]]
first_row = np.full(len(ets), -1, np.int64); chg = np.r_[True, rev[1:] != rev[:-1]]; first_row[rev[chg]] = np.flatnonzero(chg)
R10 = (first_row[fe][:, None] + np.arange(10)).ravel(); ev = np.repeat(fe, 10)
ho = T['h_off']; ucl = np.zeros((NU, 8)); cnt = np.zeros(NU)
# user taste = mean sphere vector of clicks before the cutoff (logged + history of the target event)
hist_u = np.repeat(np.arange(len(ets)), np.diff(ho)); hm = T['h_ts'] < C
np.add.at(ucl, eu[hist_u[hm]], P[T['h_item'][hm]]); np.add.at(cnt, eu[hist_u[hm]], 1)
u = eu[ev]; it = ri[R10]; yy = y[R10]
rep = np.zeros(len(R10), bool)
hset = set((eu[hist_u[hm]] * NI + T['h_item'][hm]).tolist()); rep = np.array([k in hset for k in (u * NI + it).tolist()])
ok = (~rep) & (n[u] >= 20) & (cnt[u] >= 3)
ex = (Eu[u] * G[it]).sum(1); ta = (ucl[u] / np.maximum(cnt[u], 1)[:, None] * P[it]).sum(1)
ex, ta, yy = ex[ok], ta[ok], yy[ok]
print(f'non-repeat rows {ok.sum()}, CTR {yy.mean():.4f}; corr(exposure cos, taste cos) {np.corrcoef(ex, ta)[0, 1]:+.3f}')
q = np.quantile(ex, np.linspace(0, 1, 11)); d = np.clip(np.searchsorted(q, ex) - 1, 0, 9)
lg = lambda p: np.log(p / (1 - p))
print('exposure-cos decile CTR :', ' '.join(f'{yy[d == k].mean():.4f}' for k in range(10)))
print('              logit     :', ' '.join(f'{lg(yy[d == k].mean()):+.2f}' for k in range(10)))
qt = np.quantile(ta, [1 / 3, 2 / 3]); t = np.searchsorted(qt, ta)
for k in range(3):
    mm = t == k
    print(f'taste tercile {k}: CTR {yy[mm].mean():.4f}; by exposure decile', ' '.join(f'{yy[mm & (d == j)].mean():.4f}' for j in range(10)))
