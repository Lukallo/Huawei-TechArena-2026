#!/usr/bin/env python3
"""W5 (wolf discoverer): sampler-side exposure DIVERSITY traits, label-free, pre-C4 impressions (+ own val slate for the user side).
 item: d_i = distinct users shown / impressions (1 = never re-shown to the same user; low = sticky re-recommendation pool), shrunk.
 user: d_u = distinct items shown / impressions (low = the sampler keeps re-showing the same items to this user), shrunk; event column.
"""
import numpy as np, time
t0 = time.time(); say = lambda *a: print(f'[{time.time()-t0:5.0f}s]', *a, flush=True)
T0, DAY, NU, NI = 1737331200, 86400, 54456, 50000; C4 = T0 + 4 * DAY; OUT = '/home/user/work/disc'
T = np.load('/home/user/cdev/data/train.npz'); T = {k: T[k] for k in T.files}
rev = T['r_ev'].astype(np.int64); ets = T['e_ts']; pre = ets[rev] < C4
ru = T['r_user'][pre].astype(np.int64); rit = T['r_item'][pre].astype(np.int64)
P = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz'); ri = P['va_rowidx']; E = len(ri) // 10
iv = T['r_item'][ri].astype(np.int64); uv = T['r_user'][ri].astype(np.int64)
pair = np.unique(ru * NI + rit)
ni = np.bincount(rit, minlength=NI); di = np.bincount(pair % NI, minlength=NI)
nu = np.bincount(ru, minlength=NU); du = np.bincount(pair // NI, minlength=NU)
gi = di.sum() / ni.sum(); d_i = (di + 20 * gi) / (ni + 20); d_u = (du + 20 * gi) / (nu + 20)
say(f'item distinct/imps: global {gi:.4f}, sd (n>=50) {d_i[ni>=50].std():.4f}; user {d_u[nu>=50].std():.4f}')
rng = np.random.default_rng(0); half = np.repeat(rng.random(len(ets)) < 0.5, 10)[pre]
def ratio(mask):
    p = np.unique(ru[mask] * NI + rit[mask]); n_ = np.bincount(rit[mask], minlength=NI); return np.bincount(p % NI, minlength=NI) / np.maximum(n_, 1), n_
ra, na = ratio(half); rb, nb = ratio(~half); ok = (na >= 30) & (nb >= 30)
print(f'W5 split-half reliability of item exposure diversity ({ok.sum()} items): {np.corrcoef(ra[ok], rb[ok])[0,1]:+.4f}')
y = T['r_click'][pre].astype(float); ctr = np.bincount(rit, weights=y, minlength=NI) / np.maximum(ni, 1)
print(f'corr(item diversity, CTR) n>=50: {np.corrcoef(d_i[ni>=50], ctr[ni>=50])[0,1]:+.3f}; corr with log n {np.corrcoef(d_i[ni>=50], np.log(ni[ni>=50]))[0,1]:+.3f}')
np.save(f'{OUT}/w5_itemdiv_va.npy', (d_i[iv] - gi).astype(np.float32))
# user side incl. own val slate
own = np.unique(np.concatenate([pair, uv * NI + iv]))
du2 = np.bincount(own // NI, minlength=NU); nu2 = nu + np.bincount(uv, minlength=NU)
d_u2 = (du2 + 20 * gi) / (nu2 + 20)
np.save(f'{OUT}/w5_userdiv_va.npy', (d_u2[uv] - gi).astype(np.float32))
hc = P['y_va'].reshape(E, 10).max(1); dd = d_u2[uv[::10]]; q = np.digitize(dd, np.quantile(dd, [1/3, 2/3]))
print('has-click by user exposure-diversity tercile:', [round(float(hc[q == t].mean()), 4) for t in range(3)])
say('done')
