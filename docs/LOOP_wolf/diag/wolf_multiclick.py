#!/usr/bin/env python3
"""W2 multi-click propensity (Wolf): per-user traits from events < cut, one value per event (val: pool va rows, cut C4).
  mc  : E[#clicks | event has a click], gamma-Poisson-shrunk on (n_clk - n_hc) excess clicks per clicking event (MoM prior)
  lam : E[#clicks per event] (gamma-Poisson, MoM prior)
  frac: beta-binomial clicked-row share within clicking events (k clicks of 10 n_hc rows)
Leak-free: labels of events < C4 only. Columns std-ed, written to OUTD/w2_<arm>_va.npy.
"""
import os, numpy as np
T0, DAY, NU = 1737331200, 86400, 54456; CUT = T0 + 4 * DAY; OUTD = os.environ.get('OUTD', '/home/user/work/w2'); os.makedirs(OUTD, exist_ok=True)
T = np.load('/home/user/cdev/data/train.npz'); e_ts, e_user = T['e_ts'], T['e_user'].astype(np.int64)
o = np.argsort(T['r_ev'], kind='stable'); nc = T['r_click'][o].reshape(-1, 10).sum(1).astype(float)
pre = np.flatnonzero(e_ts < CUT); u = e_user[pre]; c = nc[pre]
n = np.bincount(u, minlength=NU).astype(float); k = np.bincount(u, weights=c, minlength=NU); h = np.bincount(u, weights=(c > 0).astype(float), minlength=NU)
x = np.bincount(u, weights=np.clip(c - 1, 0, None), minlength=NU)   # excess clicks in clicking events
def gp(cnt, exp, mask):   # gamma-Poisson MoM: rate_u = cnt/exp; prior shape a, rate b
    r = cnt[mask] / exp[mask]; m = r.mean(); v = r.var() - np.mean(r / exp[mask]); v = max(v, 1e-6); b = m / v; a = m * b
    return (a + cnt) / (b + exp), a, b
lam, a1, b1 = gp(k, n, n >= 5)
ex, a2, b2 = gp(x, h, h >= 5)
mc = 1 + ex
ok = h >= 5; r = k[ok] / (10 * h[ok]); m_, v_ = r.mean(), r.var() - np.mean(r * (1 - r) / (10 * h[ok])); s = m_ * (1 - m_) / max(v_, 1e-5) - 1
frac = (m_ * s + k) / (s + 10 * h)
print(f'lam prior a {a1:.2f} b {b1:.2f}; excess prior a {a2:.2f} b {b2:.2f} (mean excess {a2/b2:.3f}); frac prior s {s:.1f} mean {m_:.4f}')
ri = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz')['va_rowidx']; su = e_user[T['r_ev'][ri][::10]]
std = lambda v: ((v - v.mean()) / v.std()).astype(np.float32)
for nm, val in (('mc', np.log(mc)), ('lam', np.log(lam)), ('frac', np.log(frac))):
    np.save(f'{OUTD}/w2_{nm}_va.npy', std(np.repeat(val[su], 10)))
print('written', OUTD)
