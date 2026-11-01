# Discoverer round 4: residual-structure scan against the production model (tsf20 LightGBM, VAL_DAY=4).
# Under a correct, calibrated model the residual y - p has no reliable structure along any variable. Each test
# compares real labels with labels drawn from p itself (the "correct generator" null: y* ~ Bernoulli(p)).
#  1 item residual: split-half (users by hash) reliability of per-item O-E, intercept and taste slope
#  2 user has-click residual vs exposure vector e_u and activity (cross-fitted ridge)
#  3 within-slate structure: crowding (taste / exposure similarity to the other 9), slate centroid
#  4 cross-fitted global-AUC gain of each label-free feature over logit(p) and over the exposure bag
import time, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.metrics import roc_auc_score as AUC
from sklearn.linear_model import LogisticRegression, Ridge
t0 = time.time(); T0, DAY = 1737331200, 86400; C = T0 + 4 * DAY; NU, NI = 54456, 50000; F32 = np.float32
unit = lambda A: A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
T = np.load('data/train.npz')
r_item = T['r_item'].astype(np.int64); r_ev = T['r_ev']; r_click = T['r_click']; ets = T['e_ts']; eu = T['e_user'].astype(np.int64)
R = np.load('data/pt2tsf20_Rva.npy'); y = np.load('data/pt2tsf20_yva.npy').astype(bool)
p = np.load('data/pt2tsf20_pva_lgb.npy').astype(np.float64)
Rb = np.load('data/pt2tsx24e_Rva.npy'); bag = np.load('data/pt2tsx24e_pva_bag.npy').astype(np.float64)
assert (Rb == R).all(), 'bag row order differs'
it = r_item[R].reshape(-1, 10); ev = r_ev[R].reshape(-1, 10); assert (ev == ev[:, :1]).all()
ev = ev[:, 0]; U = eu[ev]; Y = y.reshape(-1, 10); P = p.reshape(-1, 10); nE = len(ev)
assert (r_click[R].astype(bool) == y).all()
cols = open('data/pt2tsf20_cols.txt').read().split(); X = np.load('data/pt2tsf20_Xva.npy', mmap_mode='r')
col = lambda nm: np.asarray(X[:, cols.index(nm)], np.float64).reshape(-1, 10)
taste = col('sph_roc'); rep = col('in_hist_cnt') > 0; hlen = col('h_len')[:, 0]
print(f'val events {nE:,} rows {len(R):,}; AUC tsf20 {AUC(y, p):.5f} bag {AUC(y, bag):.5f}  [{time.time()-t0:.0f}s]', flush=True)
rng = np.random.default_rng(0); YS = rng.random(P.shape) < P            # labels from the model itself (null)
half = (U * 2654435761 % 1000003) % 2 == 0

# ---------- 1 item residual reliability
print('\n[1] item residual split-half (A/B = user halves); real vs y* ~ Bern(p) null')
w = P * (1 - P); tc = taste - taste.mean(1, keepdims=True)
def item_stats(Yl, m):
    ii = it[m].ravel(); r = (Yl[m] - P[m]).ravel(); ww = w[m].ravel(); t = tc[m].ravel()
    return (np.bincount(ii, r, NI), np.bincount(ii, ww, NI), np.bincount(ii, r * t, NI), np.bincount(ii, ww * t * t, NI),
            np.bincount(ii, minlength=NI))
for nm, Yl in (('real', Y), ('null', YS)):
    a = item_stats(Yl, half); b = item_stats(Yl, ~half)
    for mn in (10, 30):
        ok = (a[4] >= mn) & (b[4] >= mn)
        dA, dB = a[0][ok] / a[1][ok], b[0][ok] / b[1][ok]                 # logit-scale item shift (one Newton step)
        sA, sB = a[2][ok] / a[3][ok], b[2][ok] / b[3][ok]                 # taste-slope shift
        cv = np.cov(dA, dB)[0, 1]
        print(f'  {nm} items>= {mn:2d}/half n={ok.sum():5d}: intercept corr {np.corrcoef(dA, dB)[0,1]:+.4f} (cov {cv:+.4f} -> sd item logit {np.sqrt(max(cv,0)):.3f})'
              f' | slope corr {np.corrcoef(sA, sB)[0,1]:+.4f}', flush=True)
# what explains the item shift? regress real dA+dB on item covariates
a = item_stats(Y, np.ones(nE, bool)); ok = a[4] >= 30; d = a[0] / np.maximum(a[1], 1e-9)
pe = np.flatnonzero(ets < C); o2 = np.argsort(r_ev, kind='stable')
cand = r_item[o2].reshape(-1, 10); ycl = r_click[o2].reshape(-1, 10).astype(bool)
Iu = np.repeat(eu[pe], 10); Ii = cand[pe].ravel(); Iy = ycl[pe].ravel(); del o2, cand, ycl
ni = np.bincount(Ii, minlength=NI).astype(float); nc = np.bincount(Ii[Iy], minlength=NI).astype(float)
key = np.unique(Iu * NI + Ii); M = sp.csr_matrix((np.ones(len(key), F32), (key // NI, key % NI)), shape=(NU, NI))
rr = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
_, s, Vt = svds((sp.diags(1 / np.maximum(rr, 1) ** .5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** .5)).astype(np.float64), k=24, random_state=0)
o = np.argsort(-s); G = unit(unit(Vt[o].T * np.sqrt(s[o]))[:, 1:]).astype(F32); del M, key
Vf = np.load(f'data/ft_c{C}_k14_r0.4_c0.35_e8.npz')['V']; Vc = Vf - Vf.mean(0)
V = unit(Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:8].T).astype(F32); vnorm = np.linalg.norm(Vf, axis=1)
Zi = np.c_[np.log1p(ni), np.log((nc + 2) / (ni + 30)), vnorm, G, V]
for nmz, Z in (('log imp, ctr, |v|', Zi[:, :3]), ('+ 23 exposure factors', Zi[:, :26]), ('+ 8 taste dims', Zi)):
    from sklearn.model_selection import cross_val_predict
    pr = cross_val_predict(Ridge(1.0), Z[ok], d[ok], cv=2)
    print(f'  item shift ~ {nmz:24s} R2 {1 - ((d[ok] - pr) ** 2).mean() / d[ok].var():+.4f}')
print(f'[{time.time()-t0:.0f}s]', flush=True)

# exposure vectors
Pm = np.zeros((NU, G.shape[1])); np.add.at(Pm, Iu, G[Ii]); nimp_u = np.bincount(Iu, minlength=NU)
Eu = Pm.copy(); np.add.at(Eu, U, G[it].sum(1)); Eu = unit(Eu).astype(F32)         # pre-cutoff + own slate (Q11 form)
xcos = np.einsum('bd,bkd->bk', Eu[U], G[it])

# ---------- 2 user has-click residual
print('\n[2] event has-click residual vs user covariates (cross-fitted ridge; corr of prediction with held-out residual)')
Pany = 1 - np.prod(1 - P, 1); anyY = Y.any(1); anyS = YS.any(1)
nev_u = np.bincount(eu[pe], minlength=NU); ncl_u = np.bincount(Iu[Iy], minlength=NU)
Zu_act = np.c_[np.log1p(nimp_u[U]), np.log1p(ncl_u[U]), np.log1p(nev_u[U]), np.log1p(hlen), lg(Pany)]
Zu_exp = np.c_[Zu_act, Eu[U], np.einsum('bd,bkd->bk', Eu[U], G[it]).mean(1), xcos.max(1)]
Ve = V[it]; slate_taste_disp = 1 - np.linalg.norm(Ve.mean(1), axis=1)
Zu_sl = np.c_[Zu_exp, slate_taste_disp, 1 - np.linalg.norm(G[it].mean(1), axis=1), taste.max(1), taste.std(1)]
for nm, Yl in (('real', anyY), ('null', anyS)):
    res = Yl - Pany
    for nmz, Z in (('activity', Zu_act), ('activity + e_u (23) + slate expo mean/max', Zu_exp), ('+ slate diversity, taste max/std', Zu_sl)):
        pr = np.zeros(nE)
        for h in (half, ~half): pr[~h] = Ridge(10.0).fit(Z[h], res[h]).predict(Z[~h])
        g = []
        for h in (half, ~half):
            base = AUC(Yl[~h], Pany[~h])
            lr = LogisticRegression(C=1.0).fit(np.c_[lg(Pany), pr][h], Yl[h]); g.append(AUC(Yl[~h], lr.decision_function(np.c_[lg(Pany), pr][~h])) - base)
        print(f'  {nm} {nmz:44s} corr {np.corrcoef(pr, res)[0,1]:+.4f}  has-click AUC gain {np.mean(g):+.5f}', flush=True)
print(f'  has-click AUC real {AUC(anyY, Pany):.4f}; null {AUC(anyS, Pany):.4f}')

# ---------- 3/4 within-slate features, global gain
print('\n[3] label-free per-row features: cross-fitted logistic on [base, s, s - event mean], global AUC gain (2 user halves)')
S = np.einsum('bkd,bjd->bkj', Ve, Ve); np.einsum('bkk->bk', S)[:] = -np.inf
crowd_t_max = S.max(2); np.einsum('bkk->bk', S)[:] = 0; crowd_t_mean = S.sum(2) / 9
Ge = G[it]; Sg = np.einsum('bkd,bjd->bkj', Ge, Ge); np.einsum('bkk->bk', Sg)[:] = 0
crowd_x_mean = Sg.sum(2) / 9; np.einsum('bkk->bk', Sg)[:] = -np.inf; crowd_x_max = Sg.max(2)
loo = unit(Ge.sum(1, keepdims=True) - Ge); cent_x = (loo * Ge).sum(2)
# taste-neighbour competition: softmax-weighted similarity to stronger competitors
tz = (taste - taste.mean(1, keepdims=True)) / (taste.std(1, keepdims=True) + 1e-9)
S2 = np.einsum('bkd,bjd->bkj', Ve, Ve); np.einsum('bkk->bk', S2)[:] = 0
nest = (S2 * np.exp(tz)[:, None, :]).sum(2) / np.exp(tz).sum(1, keepdims=True)     # similarity to the slate's appeal mass
del S, Sg, S2
probit_rank = lambda r: lg(np.clip(r, 1e-6, 1 - 1e-6))
bases = {'tsf20': lg(p), 'expo bag': probit_rank(bag)}
feats = {'crowd taste max cos': crowd_t_max, 'crowd taste mean cos': crowd_t_mean, 'crowd expo mean cos': crowd_x_mean,
         'crowd expo max cos': crowd_x_max, 'expo cos to slate LOO centroid': cent_x, 'taste-sim to slate appeal (nest)': nest,
         'expo cos e_u (Q11 form)': xcos}
hr = np.repeat(half, 10)
def gain(base, F, Yl=y):
    Fm = [f.ravel() for f in F] + [(f - f.mean(1, keepdims=True)).ravel() for f in F]
    Z = np.c_[base, np.column_stack(Fm)]; Z = (Z - Z.mean(0)) / Z.std(0); g = []
    for h in (hr, ~hr):
        b = LogisticRegression(C=1.0).fit(Z[h][:, :1], Yl[h]); f = LogisticRegression(C=1.0, max_iter=300).fit(Z[h], Yl[h])
        g.append(AUC(Yl[~h], f.decision_function(Z[~h])) - AUC(Yl[~h], b.decision_function(Z[~h][:, :1])))
    return g
for bn, b in bases.items():
    print(f'  base {bn}')
    for fn, f in feats.items():
        g = gain(b, [f]); gn = gain(lg(p), [f], YS.ravel()) if bn == 'tsf20' else [np.nan, np.nan]
        print(f'    {fn:36s} gain {np.mean(g):+.5f} ({g[0]:+.5f}/{g[1]:+.5f})' + (f'  null {np.mean(gn):+.5f}' if bn == 'tsf20' else ''), flush=True)
    g = gain(b, [feats[k] for k in list(feats)[:6]]); print(f'    {"all crowding/centroid together":36s} gain {np.mean(g):+.5f} ({g[0]:+.5f}/{g[1]:+.5f})', flush=True)
# by user-impression volume: own slate centroid vs history e_u for sparse users
print('\n[d] sparse users: within-event (clicked events) AUC of exposure scores by pre-cutoff impressions')
Eh = unit(Pm).astype(F32); xh = np.einsum('bd,bkd->bk', Eh[U], Ge)
def within(Sc, m):
    ok = m & (Y.sum(1) == 1) ; s_, yy = Sc[ok], Y[ok]; sc = s_[yy][:, None]
    return ((((s_ < sc) & ~yy).sum(1) + 0.5 * ((s_ == sc) & ~yy).sum(1)) / 9).mean(), ok.sum()
for lo, hi in ((0, 1), (1, 30), (30, 100), (100, 300), (300, 10**9)):
    m = (nimp_u[U] >= lo) & (nimp_u[U] < hi)
    a1, n1 = within(xh, m); a2, _ = within(cent_x, m); a3, _ = within(xcos, m); a4, _ = within(taste, m)
    print(f'  imp [{lo},{hi}): events {n1:6d}  history e_u {a1:.4f}  slate LOO centroid {a2:.4f}  Q11 e_u {a3:.4f}  taste {a4:.4f}')
print(f'done [{time.time()-t0:.0f}s]')
