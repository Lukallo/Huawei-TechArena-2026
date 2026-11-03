#!/usr/bin/env python3
"""W1 (wolf discoverer): per-ITEM repeat-bonus heterogeneity gamma_i as a row offset.
DGP has utility beta u.v + gamma 1[item in user's last-20 clicks]. Members carry the repeat flag and the user repeat rate (dead),
but not a per-item gamma_i. Here: for each item, logit lift of its CTR on repeat-flagged rows vs non-repeat rows (pre-C4 events,
beta-binomial shrinkage), split-half reliability, and val column z = lift_i * repeat_flag(row) (0 on non-repeat rows).
Also W2: item x time-bucket CTR lift (shrunk to the item's CTR), row-level.
Leak rule: labels of events < C4 only; the val row's own repeat flag comes from its own history (allowed).
"""
import numpy as np, time, os
from scipy.stats import norm
t0 = time.time(); say = lambda *a: print(f'[{time.time()-t0:5.0f}s]', *a, flush=True)
T0, DAY, NU, NI = 1737331200, 86400, 54456, 50000; C4 = T0 + 4 * DAY
OUT = '/home/user/work/disc'
T = np.load('/home/user/cdev/data/train.npz'); T = {k: T[k] for k in T.files}
rev = T['r_ev'].astype(np.int64); ritem = T['r_item'].astype(np.int64); y = T['r_click'].astype(np.float64)
ets = T['e_ts']; etb = T['e_tb'].astype(np.int64); hl = np.diff(T['h_off'])
# repeat flag per row: item in the event's history
hk = np.repeat(np.arange(len(ets), dtype=np.int64), hl) * NI + T['h_item'].astype(np.int64)
rk = rev * NI + ritem
rep = np.isin(rk, np.unique(hk)); say(f'repeat rows {rep.mean():.4f}; CTR rep {y[rep].mean():.4f} nonrep {y[~rep].mean():.4f}')
pre = ets[rev] < C4
P = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz'); ri = P['va_rowidx']; yv = P['y_va']
assert (ets[rev[ri]] >= C4).all()

def lift(mask, prior_n=20.0):
    """per-item logit(CTR rep) - logit(CTR nonrep) with beta shrinkage of both rates toward the item's pooled CTR (then global)."""
    m1 = mask & rep; m0 = mask & ~rep
    n1 = np.bincount(ritem[m1], minlength=NI); k1 = np.bincount(ritem[m1], weights=y[m1], minlength=NI)
    n0 = np.bincount(ritem[m0], minlength=NI); k0 = np.bincount(ritem[m0], weights=y[m0], minlength=NI)
    g1 = k1.sum() / max(n1.sum(), 1); g0 = k0.sum() / max(n0.sum(), 1)
    p1 = (k1 + prior_n * g1) / (n1 + prior_n); p0 = (k0 + prior_n * g0) / (n0 + prior_n)
    return np.log(p1 / (1 - p1)) - np.log(p0 / (1 - p0)) - (np.log(g1 / (1 - g1)) - np.log(g0 / (1 - g0))), n1, n0

rng = np.random.default_rng(0); half = np.repeat(rng.random(len(ets)) < 0.5, 10)
la, n1a, _ = lift(pre & half); lb, n1b, _ = lift(pre & ~half)
for th in (10, 20, 40):
    ok = (n1a >= th) & (n1b >= th); print(f'W1 split-half corr of item repeat lift (n_rep >= {th} both halves, {ok.sum()} items): {np.corrcoef(la[ok], lb[ok])[0,1]:+.4f}')
L, n1, n0 = lift(pre); say(f'items with any repeat imp pre-C4: {(n1>0).sum()}, sd lift {L[n1>0].std():.3f}')
# val column
rv = rep[ri]; iv = ritem[ri]
z = np.where(rv, L[iv], 0.0); print('val repeat rows', rv.mean(), 'CTR rep', yv[rv].mean(), 'nonrep', yv[~rv].mean())
np.save(f'{OUT}/w1_itemrep_va.npy', z.astype(np.float32))
# variant: repeat lift shrunk to the user's... no (dead). Variant: flag times n-shrunk sign only
np.save(f'{OUT}/w1_itemrep_sh_va.npy', (np.where(rv, L[iv] * n1[iv] / (n1[iv] + 50.0), 0.0)).astype(np.float32))

# ---- W2: item x time-bucket lift
def tblift(mask, prior_n=30.0):
    key = ritem[mask] * 4 + etb[rev[mask]]
    n = np.bincount(key, minlength=NI * 4).reshape(NI, 4); k = np.bincount(key, weights=y[mask], minlength=NI * 4).reshape(NI, 4)
    pi = (k.sum(1) + 5 * y[mask].mean()) / (n.sum(1) + 5)                      # item CTR
    gtb = k.sum(0) / n.sum(0); g = k.sum() / n.sum()
    p = (k + prior_n * pi[:, None]) / (n + prior_n)
    return np.log(p / (1 - p)) - np.log(pi / (1 - pi))[:, None] - (np.log(gtb / (1 - gtb)) - np.log(g / (1 - g)))[None, :], n
Ta, na = tblift(pre & half); Tb, nb = tblift(pre & ~half)
ok = (na >= 20) & (nb >= 20); print(f'W2 split-half corr item x tb lift (n>=20 both halves, {ok.sum()} cells): {np.corrcoef(Ta[ok], Tb[ok])[0,1]:+.4f}')
Lt, nt = tblift(pre); tbv = etb[rev[ri]]
np.save(f'{OUT}/w2_itemtb_va.npy', Lt[iv, tbv].astype(np.float32))
say('done')
