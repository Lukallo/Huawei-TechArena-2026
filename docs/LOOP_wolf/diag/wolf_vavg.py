#!/usr/bin/env python3
"""Better-V lane (Marsellus 03:21): V_avg = Procrustes-aligned average of R25 (_r25gb1), joint-b14 and sphfit-R10 item vectors at a cut,
renormalised; V_avgS = V_avg with low-click items shrunk toward their impression-weighted slate neighbours:
v_i <- unit(v_i + LAM / (clicks_i + LAM) * unit(m_i)), m_i = sum over slates < cut containing i of the other 9 items' V_avg.
usage: python wolf_vavg.py CUT -> /home/user/work/vavg/V_{avg,avgS}_c<CUT>.npy  (+ alignment diagnostics)
"""
import sys, numpy as np
CUT = int(sys.argv[1]); LAM = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0; OUT = '/home/user/work/vavg'; import os; os.makedirs(OUT, exist_ok=True)
unit = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
src = {'r25': f'/home/user/work/k24r25/sphfit_c{CUT}_k24_r25gb1.npy',
       'b14': {1737676800: '/home/user/work/wolfin/wolfin_joint_b14_c4.npz', 1737936000: '/home/user/work/wolfin/wolfin_joint_ev_b14_c7.npz'}.get(CUT),
       'r10': f'/home/user/work/vavg/sphfit_c{CUT}_k24_r10.npy' if os.environ.get('R10') else None}
Vs = {}
for k, p in src.items():
    if p is None or not os.path.exists(p): print('missing', k, p); continue
    Vs[k] = unit((np.load(p)['V'] if p.endswith('.npz') else np.load(p)).astype(np.float64))
T = np.load('/home/user/cdev/data/train.npz'); rt = T['e_ts'][T['r_ev']]; pre = rt < CUT
clk = np.bincount(T['r_item'][pre].astype(np.int64), weights=T['r_click'][pre].astype(float), minlength=50000)
w = np.log1p(clk)[:, None] + 1e-3   # alignment weights: well-measured items dominate the rotation
ref = Vs['r25']; A = [ref]
for k, V in Vs.items():
    if k == 'r25': continue
    Um, _, Vt = np.linalg.svd((V * w).T @ ref); R = Um @ Vt; Va = V @ R; A.append(Va)
    c = (Va * ref).sum(1); print(f'{k} -> r25: mean cos {c.mean():.3f}, clicks>=20 {c[clk >= 20].mean():.3f}, clicks<3 {c[clk < 3].mean():.3f}', flush=True)
Vavg = unit(np.mean(A, 0)); np.save(f'{OUT}/V_avg_c{CUT}.npy', Vavg.astype(np.float32))
o = np.argsort(T['r_ev'], kind='stable'); cand = T['r_item'][o].reshape(-1, 10).astype(np.int64); pe = np.flatnonzero(T['e_ts'] < CUT)
C = cand[pe]; Ssum = Vavg[C].sum(1); M = np.zeros_like(Vavg); np.add.at(M, C.ravel(), (Ssum[:, None, :] - Vavg[C]).reshape(-1, 8))
sh = (LAM / (clk + LAM))[:, None]; VavgS = unit(Vavg + sh * unit(M)); np.save(f'{OUT}/V_avgS{LAM:g}_c{CUT}.npy', VavgS.astype(np.float32))
print(f'cut {CUT}: sources {list(Vs)}; cos(V_avgS, V_avg) mean {(VavgS * Vavg).sum(1).mean():.3f}, clicks<3 {(VavgS * Vavg).sum(1)[clk < 3].mean():.3f}', flush=True)
