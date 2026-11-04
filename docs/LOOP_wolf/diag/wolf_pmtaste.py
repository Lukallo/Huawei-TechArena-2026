#!/usr/bin/env python3
"""Posterior-mean taste rebuilds of two B176 components (Marsellus 02:42, osprey's twin oracle), VAL side.
E[u] = IS-weighted mean of the bu03 posterior samples (f24 MNL b14, per-user beta BUA 0.3), averaged over 5 IS seeds (/home/user/work/pm/EU_*).
(1) gA5 (box1_gridA_cols.py): the three taste_r25 columns rebuilt with taste_pm = cos(E[u], v_b14) [and a variant with E[u]-direction
    projected into R25 is not possible: different geometry], same z / W|E / residualisation; composite with box1's internal weights.
(2) t_b14_max (box2_gridE_feats/export.py): slate max of cos(E[u], v_b14) instead of the Rocchio(history) user; same probit-rank,
    residualised on the event means of f24 / R102 / r95 m / W6b. Old columns are rebuilt with the same code and checked vs the shipped files.
-> /home/user/work/pm/{gA5old,gA5pm,tbmaxold,tbmaxpm}_va.npy
"""
import numpy as np, pandas as pd, glob
from scipy.special import ndtri
from scipy.stats import rankdata
NI = 50000; T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY; BR = '/home/user/br'; OUT = '/home/user/work/pm'
T = np.load('/home/user/cdev/data/train.npz'); Z = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz')
r_ev, r_u, r_i, r_c, ets, eu = T['r_ev'], T['r_user'].astype(np.int64), T['r_item'].astype(np.int64), T['r_click'], T['e_ts'], T['e_user'].astype(np.int64); rt = ets[r_ev]
unit = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12); zs = lambda x: (x - x.mean()) / (x.std() + 1e-12)
zst = lambda v: zs(ndtri(rankdata(v) / (len(v) + 1)))
E_ = np.load('/home/user/cdev/data/eval.npz'); NU = int(max(eu.max(), E_['e_user'].max(), r_u.max())) + 1
o = np.argsort(r_ev, kind='stable'); hc_ev = r_c[o].reshape(-1, 10).max(1)
rows = Z['va_rowidx']; u, i, ev = r_u[rows], r_i[rows], r_ev[rows]; te = ets[ev]; hlen = np.diff(T['h_off'])[ev]
hu = np.repeat(T['e_user'], np.diff(T['h_off'])).astype(np.int64); hi = T['h_item'].astype(np.int64); ht = T['h_ts']
pre = rt < C4; hk = ht < C4; cl = pre & (r_c == 1)
V = unit(np.load('/home/user/work/k24r25/sphfit_c1737676800_k24_r25gb1.npy').astype(np.float64)); jb = np.load('/home/user/work/wolfin/wolfin_joint_b14_c4.npz')
Us = np.zeros((NU, 8)); np.add.at(Us, np.r_[hu[hk], r_u[cl]], V[np.r_[hi[hk], r_i[cl]]]); U = unit(Us)
Ub, Vb = jb['U'].astype(np.float64), unit(jb['V'].astype(np.float64))
EU = np.mean([np.load(f).astype(np.float64) for f in sorted(glob.glob(f'{OUT}/EU_bu03_c4_s*.npy'))], 0); EUn = unit(EU)
print('E[u] seeds', len(glob.glob(f'{OUT}/EU_bu03_c4_s*.npy')), '| mean |E[u]|', np.linalg.norm(EU, axis=1)[np.unique(u)].mean().round(3),
      '| cos(E[u], U_MAP b14) on val users', (EUn[np.unique(u)] * unit(Ub)[np.unique(u)]).sum(1).mean().round(3), flush=True)
f = {'taste_r25': (U[u] * V[i]).sum(1), 'taste_b14': (Ub[u] * Vb[i]).sum(1), 'taste_pm': (EUn[u] * Vb[i]).sum(1)}
clk = np.bincount(r_i[pre], weights=r_c[pre].astype(float), minlength=NI); f['i_lclk'] = np.log1p(clk)[i]
lastic = np.full(NI, -1, np.int64); np.maximum.at(lastic, r_i[cl], rt[cl]); f['i_lastclk'] = np.where(lastic[i] > 0, np.log1p((te - lastic[i]) / 3600), np.log1p(1000))
pe = ets < C4; nev = np.bincount(eu[pe], minlength=NU).astype(float); f['u_lev'] = np.log1p(nev)[u]
hcn = np.bincount(eu[pe], weights=hc_ev[pe].astype(float), minlength=NU); f['u_hc'] = ((hcn + 0.63 * 9) / (nev + 9))[u]
f['h_len'] = np.log1p(hlen.astype(float)); F = {k: zs(v) for k, v in f.items()}
# offsets (val): f24, R102, std probit-rank r95, W6b
r = np.load(f'{BR}/c13/box5_r95clogit_Rva.npy'); pos = pd.Series(np.arange(len(r)), index=r).reindex(rows).values
v = np.load(f'{BR}/c13/box5_r95clogit_va.npy').ravel().astype(float); r95 = np.where(np.isnan(pos), np.nan, v[np.nan_to_num(pos, nan=0).astype(int)]); r95 = np.where(np.isnan(r95), np.nanmedian(r95), r95)
Ov = [np.load(f'{BR}/fm_f24_va.npy').astype(float), np.load(f'{BR}/box3_r102_va.npy').astype(float), zst(r95), np.load('/home/user/work/out/wolf_w6b_va.npy').astype(float)]
_, inv = np.unique(ev, return_inverse=True); cnt = np.bincount(inv); gm = lambda x: (np.bincount(inv, weights=x) / cnt)[inv]
def col(a, b, arm):
    p = F[a] * F[b]
    if arm == 'W':
        c = p - gm(p); X = np.column_stack([o_ - gm(o_) for o_ in Ov]); c = c - X @ np.linalg.lstsq(X, c, rcond=None)[0]
    else:
        m = gm(p); X = np.column_stack([np.ones(len(p))] + [gm(o_) for o_ in Ov]); c = m - X @ np.linalg.lstsq(X[::10], m[::10], rcond=None)[0]
    return zs(c)
STACK = [('i_lclk', 'W', 0.025), ('u_lev', 'W', 0.0175), ('i_lastclk', 'E', -0.015), ('u_hc', 'E', -0.015), ('h_len', 'W', 0.005)]
def comp(tname):
    cs = []
    for b, arm, w in STACK:
        a = 'taste_b14' if b == 'h_len' else ('i_lastclk' if b == 'i_lastclk' else tname)
        cs.append((col(a, b, arm), w, f'{a}_x_{b}_{arm}'))
    return cs
old = comp('taste_r25')
for c, w, nm in old:
    ref = np.load(f'{BR}/c13/box1_gA_{nm}_va.npy').astype(float); print(f'  repro {nm}: corr {np.corrcoef(c, ref)[0, 1]:.5f}', flush=True)
gold = zs(sum(w * c for c, w, _ in old)); gnew = zs(sum(w * c for c, w, _ in comp('taste_pm')))
gnew3 = zs(sum(w * c for c, w, _ in comp('taste_pm')[:4]) + 0.005 * col('taste_pm', 'h_len', 'W'))   # also h_len with pm taste
np.save(f'{OUT}/gA5old_va.npy', gold.astype(np.float32)); np.save(f'{OUT}/gA5pm_va.npy', gnew.astype(np.float32)); np.save(f'{OUT}/gA5pm5_va.npy', gnew3.astype(np.float32))
print(f'gA5 composite corr old/new {np.corrcoef(gold, gnew)[0, 1]:.4f}', flush=True)
# t_b14_max
hev = np.repeat(np.arange(len(ets)), np.diff(T['h_off'])); emask = np.zeros(len(ets), bool); emask[ev[::10]] = True
Ue = np.zeros((len(ets), 8)); m = emask[hev]; np.add.at(Ue, hev[m], Vb[hi[m]])
evs = ev[::10]; noh = np.linalg.norm(Ue[evs], axis=1) < 1e-9
pcu = np.zeros((NU, 8)); pc = np.flatnonzero(pre & (r_c == 1)); np.add.at(pcu, r_u[pc], Vb[r_i[pc]])
Uev = Ue[evs].copy(); Uev[noh] = pcu[eu[evs][noh]]; Uev = unit(Uev)
sl = i.reshape(-1, 10); S_old = np.einsum('ek,ejk->ej', Uev, Vb[sl]); S_new = np.einsum('ek,ejk->ej', EUn[eu[evs]], Vb[sl])
EM = np.column_stack([o_.reshape(-1, 10).mean(1) for o_ in Ov]); EM = (EM - EM.mean(0)) / EM.std(0); Q = np.column_stack([np.ones(len(evs)), EM])
def gE(x):
    z = zst(x); r_ = z - Q @ np.linalg.lstsq(Q, z, rcond=None)[0]; return np.repeat(r_ / r_.std(), 10)
tb_old, tb_new = gE(S_old.max(1)), gE(S_new.max(1))
ref = np.load(f'{BR}/c13/box2_gE_tb14max_va.npy').astype(float); print(f'  repro t_b14_max: corr {np.corrcoef(tb_old, ref)[0, 1]:.5f}; old/new corr {np.corrcoef(tb_old, tb_new)[0, 1]:.4f}', flush=True)
np.save(f'{OUT}/tbmaxold_va.npy', tb_old.astype(np.float32)); np.save(f'{OUT}/tbmaxpm_va.npy', tb_new.astype(np.float32))
