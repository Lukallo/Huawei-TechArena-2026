# Discoverer round 3: what form does the exposure channel take, and which estimator is the bottleneck?
# VAL_DAY=4 first events, non-repeat ("fresh") candidates, within-event AUC (one click per slate).
#  1 formula: CTR by taste quintile x exposure decile (logit and log lift)
#  2 mixture: cos(e_u, f_i) of shown items vs popularity-drawn random items for the same user (filler slots?)
#  3 kernel propensity: log-mean-exp(kappa * f_j.f_i) over the user's skips vs the mean-vector cos
#  4 choice side vs sampler side: click-mean exposure vector vs skip-mean
#  5 noise budget: e_u from half the impressions; f_i from an SVD on half the users; k=48
#  6 taste debiasing: Rocchio taste with clicks down-weighted / skips up-weighted by exposure
import time, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
t0 = time.time(); T0, DAY = 1737331200, 86400; C = T0 + 4 * DAY; NU, NI = 54456, 50000; F32 = np.float32
unit = lambda A: A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)
T = np.load('data/train.npz'); E = np.load('data/eval.npz')
rev = T['r_ev']; ets = T['e_ts']; eu = T['e_user'].astype(np.int64); nE = len(ets)
o2 = np.argsort(rev, kind='stable'); cand = T['r_item'][o2].reshape(-1, 10).astype(np.int64); yev = T['r_click'][o2].reshape(-1, 10).astype(bool)
pre_ev = ets < C
h_ev = np.repeat(np.arange(nE), np.diff(T['h_off']))
hu = np.r_[eu[h_ev], E['e_user'][np.repeat(np.arange(len(E['e_ts'])), np.diff(E['h_off']))]].astype(np.int64)
hi = np.r_[T['h_item'], E['h_item']].astype(np.int64); hts = np.r_[T['h_ts'], E['h_ts']]
ck = np.unique(hu[hts < C] * NI + hi[hts < C]); cku, cki = ck // NI, ck % NI          # pre-cutoff clicked (user,item)
del h_ev
# impression rows before the cutoff (event-major)
pe = np.flatnonzero(pre_ev); Iu = np.repeat(eu[pe], 10); Ii = cand[pe].ravel(); Iy = yev[pe].ravel()


def imp_svd(keep_user=None, k=24, pw=0.5):
    m = np.ones(len(Iu), bool) if keep_user is None else keep_user[Iu]
    key = np.unique(Iu[m] * NI + Ii[m]); M = sp.csr_matrix((np.ones(len(key), F32), (key // NI, key % NI)), shape=(NU, NI))
    r = np.asarray(M.sum(1)).ravel(); c = np.asarray(M.sum(0)).ravel()
    _, s, Vt = svds((sp.diags(1 / np.maximum(r, 1) ** pw) @ M @ sp.diags(1 / np.maximum(c, 1) ** pw)).astype(np.float64), k=k, random_state=0)
    o = np.argsort(-s); return unit(unit(Vt[o].T * np.sqrt(s[o]))[:, 1:]).astype(F32)   # drop popularity factor


def umean(G, m, w=None):
    w = np.ones(m.sum(), F32) if w is None else w
    P = np.zeros((NU, G.shape[1]), np.float64); np.add.at(P, Iu[m], G[Ii[m]] * w[:, None]); return unit(P).astype(F32)


# validation: first event per user on/after the cutoff
vev = np.flatnonzero(ets >= C); vev = vev[np.unique(eu[vev], return_index=True)[1]]
U_ = eu[vev]; Cv = cand[vev]; Yv = yev[vev]
fresh = ~np.isin(U_[:, None] * NI + Cv, ck)
nimp = np.bincount(Iu, minlength=NU); ncl = np.bincount(cku, minlength=NU)
okev = (nimp[U_] >= 30) & (ncl[U_] >= 3)
M0 = fresh & okev[:, None]
print(f'val events {len(vev):,}; usable fresh rows {M0.sum():,}; CTR fresh {Yv[M0].mean():.4f}  [{time.time()-t0:.0f}s]', flush=True)


def within(S, M=M0, ev=None):
    ok = ((Yv & M).sum(1) == 1) & ((M & ~Yv).sum(1) > 0)
    if ev is not None: ok &= ev
    s, y, m = S[ok], Yv[ok], M[ok]; sc = s[y & m][:, None]; neg = m & ~y
    return ((((s < sc) & neg).sum(1) + 0.5 * ((s == sc) & neg).sum(1)) / neg.sum(1)).mean()


half = (U_ * 2654435761 % 1000003) % 2 == 0   # event halves for cross-fitted weights
def combo(a, b, name):
    z = lambda x: (x - x[M0].mean()) / x[M0].std()
    a, b = z(a), z(b); ws = np.linspace(-1, 2, 31)
    w0 = ws[np.argmax([within(a + w * b, ev=half) for w in ws])]; w1 = ws[np.argmax([within(a + w * b, ev=~half) for w in ws])]
    r = 0.5 * (within(a + w0 * b, ev=~half) + within(a + w1 * b, ev=half))
    print(f'  {name:44s} within {r:.4f}  (w {w0:+.2f}/{w1:+.2f})', flush=True); return r


G = imp_svd(); print(f'svd k24 [{time.time()-t0:.0f}s]', flush=True)
Es = umean(G, ~Iy); Ea = umean(G, np.ones(len(Iu), bool))
Pc = np.zeros((NU, G.shape[1])); np.add.at(Pc, cku, G[cki]); Ec = unit(Pc).astype(F32)
cos = lambda Eu_, G_=G: np.einsum('bd,bkd->bk', Eu_[U_], G_[Cv])
xs, xa, xc = cos(Es), cos(Ea), cos(Ec)
print('\n[4/5] exposure estimators, within-event AUC on fresh rows')
for nm, x in (('skip-mean cos (sampler side)', xs), ('all-impression mean cos (production)', xa), ('click-mean cos (choice side)', xc)):
    print(f'  {nm:44s} within {within(x):.4f}')
combo(xs, xc, 'skip-mean + w * click-mean')
# noise budget: half impressions per user
rng = np.random.default_rng(0); hm = (~Iy) & (rng.random(len(Iu)) < 0.5)
print(f'  {"skip-mean, random 50% of skips":44s} within {within(cos(umean(G, hm))):.4f}')
Gh = imp_svd(keep_user=(np.arange(NU) * 2654435761 % 1000003) % 2 == 1)  # SVD on the other user half only
print(f'  {"skip-mean, f_i from SVD on half the users":44s} within {within(cos(umean(Gh, ~Iy), Gh), M0 & ~half[:, None]):.4f}'
      f'  (full-SVD same events {within(xs, M0 & ~half[:, None]):.4f})')
del Gh
G48 = imp_svd(k=48); x48 = cos(umean(G48, ~Iy), G48)
print(f'  {"skip-mean cos, k=48 (47 dims, equal weight)":44s} within {within(x48):.4f}  [{time.time()-t0:.0f}s]', flush=True)
combo(xs, x48, 'k24 + w * k48')

# 3 kernel propensity over the user's skips (up to 200 sampled per user)
print('\n[3] kernel propensity  log mean_j exp(kappa f_j.f_i)  over the user\'s skips')
sk = np.flatnonzero(~Iy); sk = sk[np.argsort(Iu[sk], kind='stable')]; su = Iu[sk]
st = np.searchsorted(su, np.arange(NU + 1)); NS = 200
KAP = (3.0, 8.0, 20.0); X3 = {k: np.zeros(Cv.shape, F32) for k in KAP}
for b0 in range(0, len(vev), 4000):
    ub = U_[b0:b0 + 4000]; n = np.minimum(st[ub + 1] - st[ub], NS)
    off = (rng.random((len(ub), NS)) * (st[ub + 1] - st[ub])[:, None]).astype(np.int64) + st[ub][:, None]
    J = Ii[sk[np.minimum(off, len(sk) - 1)]]; valid = np.arange(NS)[None] < np.maximum(n, 1)[:, None]
    S = np.einsum('bjd,bkd->bkj', G[J], G[Cv[b0:b0 + 4000]])
    for k in KAP:
        a = k * S; mx = a.max(2, keepdims=True)
        X3[k][b0:b0 + 4000] = (np.log((np.exp(a - mx) * valid[:, None]).sum(2) / np.maximum(n, 1)[:, None] + 1e-30) + mx[..., 0])
for k in KAP:
    print(f'  kappa {k:4.0f}: within {within(X3[k]):.4f}')
combo(xs, X3[8.0], 'skip-mean cos + w * KDE(kappa 8)')
combo(xs, X3[20.0], 'skip-mean cos + w * KDE(kappa 20)')
print(f'[{time.time()-t0:.0f}s]', flush=True)

# 2 mixture: shown vs random-popularity items for the same users
print('\n[2] shown-candidate cos vs random popular items (same users)')
pop = np.bincount(Ii, minlength=NI).astype(np.float64); pop /= pop.sum()
Rnd = rng.choice(NI, size=Cv.shape, p=pop)
xr = np.einsum('bd,bkd->bk', Es[U_], G[Rnd])
qs = np.quantile(xr[okev], np.linspace(0, 1, 11))
dsh = np.histogram(np.clip(xs[M0], qs[0], qs[-1]), qs)[0] / M0.sum()
print('  share of shown fresh items in random-item deciles:', ' '.join(f'{v:.3f}' for v in dsh))
print(f'  implied filler fraction (min density ratio x10): {10 * dsh.min():.2f}')
hi90 = (xs > qs[9]) & okev[:, None]
print('  per-slate count of items above random 90th pct:', np.bincount(hi90[okev].sum(1), minlength=11).round(-1).tolist())

# 1 formula: taste quintile x exposure decile
print('\n[1] taste x exposure (fresh rows)')
Vf = np.load(f'data/ft_c{C}_k14_r0.4_c0.35_e8.npz')['V']; Vc = Vf - Vf.mean(0)
V = unit(Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:8].T).astype(F32)


def taste(lam_c=0.0, lam_s=0.0):
    hx = lambda u, it: np.maximum(0, (Es[u] * G[it]).sum(1) - q40)
    wc = np.exp(-lam_c * hx(cku, cki)); Q = np.zeros((NU, 8)); np.add.at(Q, cku, V[cki] * wc[:, None]); nq = np.bincount(cku, wc, NU)
    sm = ~Iy; ws = np.exp(lam_s * hx(Iu[sm], Ii[sm])); Qb = np.zeros((NU, 8)); np.add.at(Qb, Iu[sm], V[Ii[sm]] * ws[:, None])
    nsk = np.bincount(Iu[sm], ws, NU)
    Uq = Q / np.maximum(nq, 1e-9)[:, None] - 0.8 * (nsk / (nsk + 50))[:, None] * Qb / np.maximum(nsk, 1e-9)[:, None]
    return np.einsum('bd,bkd->bk', Uq[U_], V[Cv])


q40 = np.quantile(xs[M0], 0.4)
ta = taste(); lg = lambda p: np.log(p / (1 - p))
qt = np.quantile(ta[M0], [.2, .4, .6, .8]); tq = np.searchsorted(qt, ta); qx = np.quantile(xs[M0], np.linspace(0, 1, 11)); dx = np.clip(np.searchsorted(qx, xs) - 1, 0, 9)
for k in range(5):
    m = M0 & (tq == k); c = np.array([Yv[m & (dx == j)].mean() for j in range(10)])
    print(f'  taste q{k}: CTR {Yv[m].mean():.4f}  logit by expo decile ' + ' '.join(f'{lg(v):+.2f}' for v in c)
          + f' | lift top-vs-d1-4 logit {lg(c[9]) - lg(c[:4].mean()):+.2f} log {np.log(c[9] / c[:4].mean()):+.2f}')
print(f'  taste-only within {within(ta):.4f}')
combo(ta, xs, 'taste + w * skip-mean cos')
combo(ta, X3[8.0], 'taste + w * KDE8')
combo(ta, np.maximum(0, xs - q40), 'taste + w * hinge(skip-mean cos)')
print('\n[6] taste with exposure-debiased Rocchio (fresh rows)')
for lc, ls in ((1, 0), (3, 0), (0, 1), (0, 3), (3, 3), (-3, 0)):
    print(f'  clicks x exp(-{lc} h), skips x exp(+{ls} h): taste within {within(taste(lc, ls)):.4f}', flush=True)
print(f'done [{time.time()-t0:.0f}s]')
