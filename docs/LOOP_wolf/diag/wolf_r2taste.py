#!/usr/bin/env python3
"""Lee's small-sample bias (Marsellus 02:23, wolf lane): r2_u = max(0, (n Rbar^2 - 1)/(n - 1)), Rbar = |sum of the user's clicked-item
unit vectors| / n over clicks < cut (train labels + history entries of train and eval npz with h_ts < cut, box4 s2 style), n >= 2 else 0.
Column = within-event part of (r2_u - mean) * taste, taste = <u_joint, v_joint> (b14 joint MAP: wolfin c4 for val, c7 for eval);
standardised per side. Also writes the plain-Rbar^2 (uncorrected) control.  -> /home/user/work/r2/wr2_{taste,raw}_{va,ev}.npy
"""
import os, numpy as np
NI = 50000; OUT = '/home/user/work/r2'; os.makedirs(OUT, exist_ok=True)
T = np.load('/home/user/cdev/data/train.npz'); E = np.load('/home/user/cdev/data/eval.npz'); Z = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz')
r_ts = T['e_ts'][T['r_ev']]
def side(cut, joint, users, items, evs):
    J = np.load(joint); U = J['U'].astype(np.float64); V = J['V'].astype(np.float64)
    Vn = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12); Un = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-12)
    clk = T['r_click'].astype(bool) & (r_ts < cut); cu = [T['r_user'][clk].astype(np.int64)]; ci = [T['r_item'][clk].astype(np.int64)]
    for D in (T, E):
        hu = np.repeat(D['e_user'].astype(np.int64), np.diff(D['h_off'])); mk = D['h_ts'] < cut; cu.append(hu[mk]); ci.append(D['h_item'][mk].astype(np.int64))
    key = np.unique(np.concatenate(cu) * NI + np.concatenate(ci)); ku, kiv = key // NI, key % NI; NU = int(max(ku.max(), users.max())) + 1
    S = np.zeros((NU, 8)); np.add.at(S, ku, Vn[kiv]); n = np.bincount(ku, minlength=NU).astype(float)
    Rb2 = (np.linalg.norm(S, axis=1) / np.maximum(n, 1)) ** 2; r2 = np.where(n >= 2, np.maximum(0, (n * Rb2 - 1) / np.maximum(n - 1, 1)), 0.0)
    raw = np.where(n >= 1, Rb2, 0.0)
    taste = (Un[users] * Vn[items]).sum(1); _, inv = np.unique(evs, return_inverse=True); cnt = np.bincount(inv); assert (cnt == 10).all()
    out = {}
    for nm, r in (('taste', r2), ('raw', raw)):
        x = (r[users] - r[users].mean()) * taste; d = x - (np.bincount(inv, weights=x) / cnt)[inv]; out[nm] = (d / d.std()).astype(np.float32)
    print(f'cut {cut}: users n>=2 {(n[users] >= 2).mean():.3f}, mean r2 {r2[users].mean():.3f} vs raw Rbar2 {raw[users].mean():.3f}; corr(r2, log n) {np.corrcoef(r2[users], np.log1p(n[users]))[0, 1]:.3f}', flush=True)
    return out
vri = Z['va_rowidx']
va = side(1737676800, '/home/user/work/wolfin/wolfin_joint_b14_c4.npz', T['r_user'][vri].astype(np.int64), T['r_item'][vri].astype(np.int64), T['r_ev'][vri])
ev = side(1737936000, '/home/user/work/wolfin/wolfin_joint_ev_b14_c7.npz', E['r_user'].astype(np.int64), E['r_item'].astype(np.int64), E['r_ev'])
for k in va: np.save(f'{OUT}/wr2_{k}_va.npy', va[k]); np.save(f'{OUT}/wr2_{k}_ev.npy', ev[k])
print('written')
