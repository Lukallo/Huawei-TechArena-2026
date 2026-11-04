#!/usr/bin/env python3
"""Lee's §14 long/short-term taste columns (Marsellus 03:50), VAL side, on box1's CLEAN pool (box/box1_gA_clean.py: unique (u,i,ts) over
history entries h_ts < cut of events e_ts < cut OR of the scored events, + slate clicks < cut). V = R25 (_r25gb1, C4). Per scored row (u, i, te):
  k2/k3/k5 : cos(v_i, unit(u_k) - unit(u_all))           u_k = sum of the user's last k pool clicks (by ts)   [W]
  drift    : mean cos of consecutive pool clicks (user)  [E];  driftxt : drift x taste_all [W]
  lastexp  : cos(v_i, v_last) * exp(-dt_last / 3 d)       [W];  lastgap : log(max(dt_last, 0.5 d)) [E]
  hl       : cos(v_i, u_h1) - cos(v_i, u_h2), u_h = sum exp(-age/h) v, h1 1 d, h2 14 d  [W]
z-scored within side, W = within-event demeaned, E = event mean; residualised on P5's offsets (f24 / R102 / r95 probit-rank / W6b; W parts
or event means + 1), final z-score; skipped later if |rho| >= 0.8 with box1c_anti10_add.  -> /home/user/work/lee14/l14_<name>_va.npy
"""
import os, numpy as np, pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
NI = 50000; T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY; BR = '/home/user/br'; OUT = '/home/user/work/lee14'; os.makedirs(OUT, exist_ok=True)
T = np.load('/home/user/cdev/data/train.npz'); Z = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz'); E_ = np.load('/home/user/cdev/data/eval.npz')
r_ev, r_u, r_i, r_c, ets, eu = T['r_ev'], T['r_user'].astype(np.int64), T['r_item'].astype(np.int64), T['r_click'], T['e_ts'], T['e_user'].astype(np.int64); rt = ets[r_ev]
unit = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12); zs = lambda x: (x - x.mean()) / (x.std() + 1e-12); zst = lambda v: zs(ndtri(rankdata(v) / (len(v) + 1)))
NU = int(max(eu.max(), E_['e_user'].max(), r_u.max())) + 1; cut = C4
rows = Z['va_rowidx']; u, i, ev = r_u[rows], r_i[rows], r_ev[rows]; te = ets[ev].astype(np.int64)
hevT = np.repeat(np.arange(len(ets)), np.diff(T['h_off'])); sc = np.zeros(len(ets), bool); sc[ev] = True; keepT = (ets[hevT] < cut) | sc[hevT]
hu = eu[hevT][keepT]; hi = T['h_item'][keepT].astype(np.int64); ht = T['h_ts'][keepT]; hk = ht < cut; pre = rt < cut; cl = pre & (r_c == 1)
cu = np.r_[hu[hk], r_u[cl]]; ci = np.r_[hi[hk], r_i[cl]]; ct = np.r_[ht[hk], rt[cl]].astype(np.int64)
key = np.unique(np.stack([cu, ci, ct], 1), axis=0); cu, ci, ct = key[:, 0], key[:, 1], key[:, 2]
o = np.lexsort((ct, cu)); cu, ci, ct = cu[o], ci[cu.argsort(kind='stable')] if False else ci[o], ct[o]
V = unit(np.load('/home/user/work/k24r25/sphfit_c1737676800_k24_r25gb1.npy').astype(np.float64))
off = np.searchsorted(cu, np.arange(NU + 1)); n = np.diff(off)
print(f'pool {len(cu):,} unique clicks; val users with >= 2 clicks {(n[np.unique(u)] >= 2).mean():.3f}', flush=True)
Sall = np.zeros((NU, 8)); np.add.at(Sall, cu, V[ci]); Uall = unit(Sall)
pos = np.arange(len(cu)) - off[cu]; rk = n[cu] - 1 - pos            # rank from the most recent (0 = last)
Uk = {}
for k in (2, 3, 5):
    S = np.zeros((NU, 8)); m = rk < k; np.add.at(S, cu[m], V[ci[m]]); Uk[k] = unit(S)
nxt = np.flatnonzero(np.diff(cu) == 0); cc = (V[ci[nxt]] * V[ci[nxt + 1]]).sum(1)
drift = np.bincount(cu[nxt + 1], weights=cc, minlength=NU) / np.maximum(np.bincount(cu[nxt + 1], minlength=NU), 1)
dmean = cc.mean(); drift = np.where(np.bincount(cu[nxt + 1], minlength=NU) > 0, drift, dmean)
last = np.where(n > 0, off[1:] - 1, -1); vlast = np.where(last[:, None] >= 0, V[ci[np.maximum(last, 0)]], 0); tlast = np.where(last >= 0, ct[np.maximum(last, 0)], 0)
f = {}; tall = (Uall[u] * V[i]).sum(1)
for k in (2, 3, 5): f[f'k{k}'] = ((unit(Uk[k][u] - Uall[u]) * V[i]).sum(1))
f['drift'] = drift[u]; f['driftxt'] = zs(drift[u]) * zs(tall)
dt = np.where(last[u] >= 0, (te - tlast[u]) / 86400.0, 30.0)
f['lastexp'] = (vlast[u] * V[i]).sum(1) * np.exp(-dt / 3.0); f['lastgap'] = np.log(np.maximum(dt, 0.5))
Uh = {}
for h in (1.0, 14.0):
    # age vs the user's scored-event time (one scored event per val user)
    tev = np.zeros(NU); tev[u] = te; age = (tev[cu] - ct) / 86400.0; S = np.zeros((NU, 8)); np.add.at(S, cu, V[ci] * np.exp(-np.maximum(age, 0) / h)[:, None]); Uh[h] = unit(S)
f['hl'] = (Uh[1.0][u] * V[i]).sum(1) - (Uh[14.0][u] * V[i]).sum(1)
ARM = {'k2': 'W', 'k3': 'W', 'k5': 'W', 'drift': 'E', 'driftxt': 'W', 'lastexp': 'W', 'lastgap': 'E', 'hl': 'W'}
r = np.load(f'{BR}/c13/box5_r95clogit_Rva.npy'); pz = pd.Series(np.arange(len(r)), index=r).reindex(rows).values
v = np.load(f'{BR}/c13/box5_r95clogit_va.npy').ravel().astype(float); r95 = np.where(np.isnan(pz), np.nan, v[np.nan_to_num(pz, nan=0).astype(int)]); r95 = np.where(np.isnan(r95), np.nanmedian(r95), r95)
Ov = [np.load(f'{BR}/fm_f24_va.npy').astype(float), np.load(f'{BR}/box3_r102_va.npy').astype(float), zst(r95), np.load('/home/user/work/out/wolf_w6b_va.npy').astype(float)]
_, inv = np.unique(ev, return_inverse=True); cnt = np.bincount(inv); gm = lambda x: (np.bincount(inv, weights=x) / cnt)[inv]
anti = np.load(f'{BR}/c3/box1c_anti10_add_va.npy').astype(float)
for nm, x in f.items():
    p = zs(x)
    if ARM[nm] == 'W':
        c = p - gm(p); X = np.column_stack([o_ - gm(o_) for o_ in Ov]); c = c - X @ np.linalg.lstsq(X, c, rcond=None)[0]
    else:
        m_ = gm(p); X = np.column_stack([np.ones(len(p))] + [gm(o_) for o_ in Ov]); c = m_ - X @ np.linalg.lstsq(X[::10], m_[::10], rcond=None)[0]
    c = zs(c); rho = np.corrcoef(c, anti)[0, 1]
    np.save(f'{OUT}/l14_{nm}_va.npy', c.astype(np.float32)); print(f'{nm} [{ARM[nm]}]: rho with anti10 {rho:+.3f}{"  SKIP" if abs(rho) >= 0.8 else ""}', flush=True)
