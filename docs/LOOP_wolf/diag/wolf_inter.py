#!/usr/bin/env python3
"""Wolf within-slate interaction offsets (box4 s2pt form: within part of x, standardised per side). taste = <u_Rocchio, v_j>,
v = R25 _r25gb1 at the cut, u = unit sum of v over the user's clicks < cut (train labels + history, both npz), as box/box4_s2_files.py.
  rep  : (repeat flag - mean) * taste, repeat = item in the user's click set < cut
  act  : (log1p user clicks < cut - mean) * taste          (within part = per-user taste strength)
  popact: (log1p item clicks - mean) * (log1p user clicks - mean)
  age  : (log1p hours since the item's first impression < cut - mean) * taste
val: cut C4, pool va rows; ev: cut C7, eval.npz rows. -> /home/user/work/inter/wi_<name>_{va,ev}.npy
"""
import os, numpy as np
NI = 50000; OUT = '/home/user/work/inter'; os.makedirs(OUT, exist_ok=True)
T = np.load('/home/user/cdev/data/train.npz'); E = np.load('/home/user/cdev/data/eval.npz'); Z = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz')
r_ts = T['e_ts'][T['r_ev']]
def side(cut, users, items, evs):
    V = np.load(f'/home/user/work/k24r25/sphfit_c{cut}_k24_r25gb1.npy').astype(np.float64); V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-12
    pre = r_ts < cut; clk = T['r_click'].astype(bool) & pre
    pop = np.log1p(np.bincount(T['r_item'][clk].astype(np.int64), minlength=NI))
    ri_pre = T['r_item'][pre].astype(np.int64); first = np.full(NI, np.inf); np.minimum.at(first, ri_pre, r_ts[pre].astype(float))
    age = np.log1p(np.where(np.isfinite(first), (cut - first) / 3600.0, 0.0))
    cu = [T['r_user'][clk].astype(np.int64)]; ci = [T['r_item'][clk].astype(np.int64)]
    for D in (T, E):
        hu = np.repeat(D['e_user'].astype(np.int64), np.diff(D['h_off'])); mk = D['h_ts'] < cut; cu.append(hu[mk]); ci.append(D['h_item'][mk].astype(np.int64))
    allk = np.concatenate(cu) * NI + np.concatenate(ci); key = np.unique(allk); NU = int(max(key.max() // NI, users.max())) + 1
    U = np.zeros((NU, 8)); np.add.at(U, key // NI, V[key % NI]); U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-12
    act = np.log1p(np.bincount(allk // NI, minlength=NU).astype(float))
    taste = (U[users] * V[items]).sum(1); rep = np.isin(users * NI + items, key).astype(float)
    c_ = lambda v: v - v.mean()
    xs = {'rep': c_(rep) * taste, 'act': c_(act[users]) * taste, 'popact': c_(pop[items]) * c_(act[users]), 'age': c_(age[items]) * taste}
    _, inv = np.unique(evs, return_inverse=True); cnt = np.bincount(inv); assert (cnt == 10).all()
    out = {}
    for k, x in xs.items():
        d = x - (np.bincount(inv, weights=x) / cnt)[inv]; out[k] = (d / d.std()).astype(np.float32)
    print(f'cut {cut}: repeat share {rep.mean():.4f}, mean act {act[users].mean():.2f}', flush=True)
    return out
vri = Z['va_rowidx']
va = side(1737676800, T['r_user'][vri].astype(np.int64), T['r_item'][vri].astype(np.int64), T['r_ev'][vri])
ev = side(1737936000, E['r_user'].astype(np.int64), E['r_item'].astype(np.int64), E['r_ev'])
for k in va:
    np.save(f'{OUT}/wi_{k}_va.npy', va[k]); np.save(f'{OUT}/wi_{k}_ev.npy', ev[k])
print('written', list(va))
