# Discoverer round 4, part b: user-side structure jointly with exposure, and the WARM companion sampler.
#  1 has-click residual (any - sum p, the MNL-consistent form) vs activity and e_u; null = one multinomial draw from p
#  2 per-region choice weights: k-means(12) on e_u, conditional logit [taste, expo cos] per region on user half A,
#    within-event AUC on half B with region-specific vs pooled weights (and per-region taste slope reliability)
#  3 WARM pseudo-slates: exposure gap between clicked item and companions, real logged slates vs popularity-drawn
#    companions (what pipeline.warm_events uses) vs exposure-matched companions
import time, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score as AUC
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.cluster import KMeans
t0 = time.time(); T0, DAY = 1737331200, 86400; C = T0 + 4 * DAY; NU, NI = 54456, 50000; F32 = np.float32
unit = lambda A: A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)
T = np.load('data/train.npz')
r_item = T['r_item'].astype(np.int64); r_ev = T['r_ev']; ets = T['e_ts']; eu = T['e_user'].astype(np.int64)
R = np.load('data/pt2tsf20_Rva.npy'); y = np.load('data/pt2tsf20_yva.npy').astype(bool); p = np.load('data/pt2tsf20_pva_lgb.npy').astype(float)
it = r_item[R].reshape(-1, 10); ev = r_ev[R].reshape(-1, 10)[:, 0]; U = eu[ev]; Y = y.reshape(-1, 10); P = p.reshape(-1, 10); nE = len(ev)
cols = open('data/pt2tsf20_cols.txt').read().split(); X = np.load('data/pt2tsf20_Xva.npy', mmap_mode='r')
col = lambda nm: np.asarray(X[:, cols.index(nm)], np.float64).reshape(-1, 10)
taste = col('sph_roc'); rep = col('in_hist_cnt') > 0; hlen = col('h_len')[:, 0]
o2 = np.argsort(r_ev, kind='stable'); cand = r_item[o2].reshape(-1, 10); ycl = T['r_click'][o2].reshape(-1, 10).astype(bool); del o2
pe = np.flatnonzero(ets < C); Iu = np.repeat(eu[pe], 10); Ii = cand[pe].ravel(); Iy = ycl[pe].ravel()
key = np.unique(Iu * NI + Ii); M = sp.csr_matrix((np.ones(len(key), F32), (key // NI, key % NI)), shape=(NU, NI))
rr = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
_, s, Vt = svds((sp.diags(1 / np.maximum(rr, 1) ** .5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** .5)).astype(np.float64), k=24, random_state=0)
o = np.argsort(-s); G = unit(unit(Vt[o].T * np.sqrt(s[o]))[:, 1:]).astype(F32); del M, key
Pm = np.zeros((NU, 23)); np.add.at(Pm, Iu, G[Ii]); nimp_u = np.bincount(Iu, minlength=NU)
Eu = Pm.copy(); np.add.at(Eu, U, G[it].sum(1)); Eu = unit(Eu).astype(F32)
xc = np.einsum('bd,bkd->bk', Eu[U], G[it])
half = (U * 2654435761 % 1000003) % 2 == 0
print(f'setup [{time.time()-t0:.0f}s]', flush=True)

# 1 has-click residual, MNL-consistent
S = P.sum(1); anyY = Y.any(1); rng = np.random.default_rng(0); anyN = rng.random(nE) < np.minimum(S, 1)
lgS = np.log(S / np.maximum(1 - S, 1e-3))
ncl_u = np.bincount(Iu[Iy], minlength=NU); nev_u = np.bincount(eu[pe], minlength=NU)
Za = np.c_[np.log1p(nimp_u[U]), np.log1p(ncl_u[U]), np.log1p(nev_u[U]), np.log1p(hlen), lgS]
Ze = np.c_[Za, Eu[U], xc.mean(1), xc.max(1)]
print('\n[1] has-click residual (any - sum p): cross-fitted ridge, has-click AUC gain over logit(sum p)')
print(f'  has-click AUC real {AUC(anyY, S):.4f}  multinomial null {AUC(anyN, S):.4f}')
for nm, Yl in (('real', anyY), ('null', anyN)):
    for nmz, Z in (('activity', Za), ('activity + e_u + slate expo', Ze)):
        g = []
        for h in (half, ~half):
            pr = Ridge(10.0).fit(Z[h], Yl[h] - S[h]).predict(Z)
            lr = LogisticRegression().fit(np.c_[lgS, pr][h], Yl[h])
            g.append(AUC(Yl[~h], lr.decision_function(np.c_[lgS, pr][~h])) - AUC(Yl[~h], S[~h]))
        print(f'  {nm} {nmz:30s} gain {np.mean(g):+.5f} ({g[0]:+.5f}/{g[1]:+.5f})', flush=True)

# 2 region-specific choice weights
print('\n[2] e_u regions (k-means 12): conditional logit [taste, expo cos] on clicked events, fit half A, score half B')
cl = (Y.sum(1) == 1); km = KMeans(12, n_init=3, random_state=0).fit(Eu[np.unique(U)]); reg = km.predict(Eu[U])
z = lambda a: (a - a.mean()) / a.std()
Ft = np.stack([z(taste), z(xc)], -1)
def fit(m):
    Fm, Ym = Ft[m], Y[m]
    def nll(b):
        u = Fm @ b; u = u - u.max(1, keepdims=True); return -(u[Ym] - np.log(np.exp(u).sum(1))).sum()
    return minimize(nll, np.array([1.0, 0.2]), method='L-BFGS-B').x
def within(sc, m):
    s_, yy = sc[m], Y[m]; c = s_[yy][:, None]; return ((((s_ < c) & ~yy).sum(1) + 0.5 * ((s_ == c) & ~yy).sum(1)) / 9).mean()
for hA in (half, ~half):
    bp = fit(cl & hA); sc_p = Ft @ bp; sc_r = np.zeros_like(sc_p); B = []
    for k in range(12):
        bk = fit(cl & hA & (reg == k)); B.append(bk); mk = reg == k; sc_r[mk] = Ft[mk] @ bk
    B = np.array(B); mB = cl & ~hA
    print(f'  pooled b {bp.round(3)}  within(B) pooled {within(sc_p, mB):.4f} region-specific {within(sc_r, mB):.4f}'
          f' | region b_taste {B[:,0].min():.2f}..{B[:,0].max():.2f}  b_expo {B[:,1].min():.2f}..{B[:,1].max():.2f}', flush=True)
BA = np.array([fit(cl & half & (reg == k)) for k in range(12)]); BB = np.array([fit(cl & ~half & (reg == k)) for k in range(12)])
print(f'  split-half corr of region weights: taste {np.corrcoef(BA[:,0], BB[:,0])[0,1]:+.3f}  expo {np.corrcoef(BA[:,1], BB[:,1])[0,1]:+.3f}')

# 3 WARM companions
print('\n[3] WARM pseudo-slates: mean expo cos(e_u, f) clicked minus companions')
hi_ = T['h_item'].astype(np.int64); hts = T['h_ts']; hev = np.repeat(np.arange(len(ets)), np.diff(T['h_off']))
m = hts < T0; wk = np.unique(eu[hev[m]] * NI + hi_[m]); del hi_, hts, hev
wu, wi = wk // NI, wk % NI; sel = rng.choice(len(wu), 200000, replace=False); wu, wi = wu[sel], wi[sel]
Es = np.zeros((NU, 23)); np.add.at(Es, Iu[~Iy], G[Ii[~Iy]]); Es = unit(Es).astype(F32)   # skip-mean e_u, pre-cutoff
ok = nimp_u[wu] >= 30; wu, wi = wu[ok], wi[ok]
imp = np.bincount(r_item, minlength=NI).astype(float)
Cp = rng.choice(NI, size=(len(wu), 9), p=imp / imp.sum())
cs = lambda uu, ii: np.einsum('bd,b...d->b...', Es[uu], G[ii])
print(f'  warm-up click:  {cs(wu, wi).mean():+.4f}   popularity companions (pipeline WARM): {cs(wu, Cp).mean():+.4f}')
pc = np.flatnonzero(Iy & (nimp_u[Iu] >= 30)); pc = rng.choice(pc, 200000, replace=False)
evr = pc // 10 * 10; comp = Ii[evr[:, None] + np.arange(10)]; compm = comp != Ii[pc][:, None]
cc_ = cs(Iu[pc], comp)
print(f'  logged click:   {cs(Iu[pc], Ii[pc]).mean():+.4f}   its real slate companions: {(cc_ * compm).sum(1).mean() / 9:+.4f}')
# exposure-matched sampler: P ~ imp * exp(a cos(e_u, f)); a fitted so shown-item mean cos matches real slates
pool = rng.choice(NI, size=4000, p=imp / imp.sum()); us = rng.choice(np.flatnonzero(nimp_u >= 30), 3000)
cos_pool = Es[us] @ G[pool].T; real_mean = np.mean([np.einsum('d,kd->k', Es[u_], G[Ii[Iu == u_]]).mean() for u_ in us[:300]])
for a in (0, 2, 4, 6, 8, 10):
    w_ = np.exp(a * cos_pool); print(f'    a={a:2d}: sampler mean cos {((w_ * cos_pool).sum(1) / w_.sum(1)).mean():+.4f}  (real shown items {real_mean:+.4f})')
print(f'done [{time.time()-t0:.0f}s]')
