#!/usr/bin/env python3
"""W3 per-user feature slopes over the joint-MAP b14 MNL (Wolf). For a per-item feature x (centred within slate) the user's
deviation from the population is estimated by one shrunk Newton step at delta = 0:
  delta_u = sum_e [x_clicked - E_p x] / (sum_e Var_p x + LAM),  p = MNL share at the MAP (taste + outside option)
over the user's clicking events < C4 (score uses only clicking events; no-click events carry no info about which item).
Row column = delta_u * (x_i - slate mean x). Features: lpop = log(1 + item clicks < C4), limp = log(1 + impressions < C4),
lctr = beta-shrunk item CTR < C4 (logit). Leak-free: labels/impressions < C4 only.
"""
import os, numpy as np
T0, DAY, NU, NI, B, C = 1737331200, 86400, 54456, 50000, 14.0, 3.5; CUT = T0 + 4 * DAY
LAM = float(os.environ.get('LAM', 5)); OUTD = os.environ.get('OUTD', '/home/user/work/w3'); os.makedirs(OUTD, exist_ok=True)
T = np.load('/home/user/cdev/data/train.npz'); o = np.argsort(T['r_ev'], kind='stable')
cand = T['r_item'][o].reshape(-1, 10).astype(np.int64); yev = T['r_click'][o].reshape(-1, 10)
pre = np.flatnonzero(T['e_ts'] < CUT); eu = T['e_user'][pre].astype(np.int64); Ce = cand[pre]; Ye = yev[pre]
nclk = np.bincount(Ce[Ye == 1], minlength=NI).astype(float); nimp = np.bincount(Ce.ravel(), minlength=NI).astype(float)
m0 = nclk.sum() / nimp.sum(); ctr = (nclk + 20 * m0) / (nimp + 20)
feats = {'lpop': np.log1p(nclk), 'limp': np.log1p(nimp), 'lctr': np.log(ctr / (1 - ctr))}
Z = np.load('/home/user/work/r10/joint_b14.npz'); U, V = Z['U'], Z['V']
Un = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-9); Vn = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
hc = Ye.sum(1) > 0; eh = pre[hc]; uh = eu[hc]; Ch = Ce[hc]; Yh = Ye[hc]
zz = B * np.einsum('ed,ekd->ek', Un[uh], Vn[Ch]); zz -= zz.max(1, keepdims=True); p = np.exp(zz); p /= p.sum(1, keepdims=True)   # share given a click
ri = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz')['va_rowidx']; vu = T['r_user'][ri].astype(np.int64); vi = T['r_item'][ri].astype(np.int64)
std = lambda v: ((v - v.mean()) / v.std()).astype(np.float32)
for nm, f in feats.items():
    x = f[Ch]; Ex = (p * x).sum(1); Vx = (p * x * x).sum(1) - Ex ** 2; xc = (Yh * x).sum(1)
    num = np.bincount(uh, weights=xc - Ex, minlength=NU); den = np.bincount(uh, weights=Vx, minlength=NU)
    # population slope check (sum over all users)
    d = num / (den + LAM); print(f'{nm}: pop score {num.sum() / den.sum():+.4f} (global slope step), sd(delta) {d[den > 0].std():.4f}', flush=True)
    xv = f[vi].reshape(-1, 10); xv = xv - xv.mean(1, keepdims=True)
    np.save(f'{OUTD}/w3_{nm}_l{LAM:g}_va.npy', std((d[vu].reshape(-1, 10) * xv).ravel()))
