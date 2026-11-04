#!/usr/bin/env python3
"""R178 bagging (pre-registered 16:58): align each bootstrap fit to the full-data reference by a click-weighted orthogonal Procrustes on V
(weights log1p item clicks < cut), apply the same rotation to U; V_bag = unit(mean_b V_b), U_bag = mean_b U_b (row norm clamped <= 1).
  python wolf_bag.py CUTDAY REF.npz OUT.npz boot1.npz boot2.npz ...   (also writes OUT_Vbag.npy = V_bag for VFIX)"""
import sys, numpy as np
T0, DAY = 1737331200, 86400
cutday, ref, out, boots = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]
T = np.load('/home/user/cdev/data/train.npz'); rt = T['e_ts'][T['r_ev']]; pre = rt < T0 + cutday * DAY
w = np.log1p(np.bincount(T['r_item'][pre].astype(np.int64), weights=T['r_click'][pre].astype(float), minlength=50000))[:, None] + 1e-3
unit = lambda X: X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
R = np.load(ref); V0 = unit(R['V'].astype(np.float64))
Us, Vs = [], []
for f in boots:
    Z = np.load(f); V = unit(Z['V'].astype(np.float64)); U = Z['U'].astype(np.float64)
    a, _, b = np.linalg.svd((V * w).T @ V0); Q = a @ b
    Vs.append(V @ Q); Us.append(U @ Q); print(f'{f}: aligned cos to ref mean {(unit(V @ Q) * V0).sum(1).mean():.4f}, 20+ clicks {(unit(V @ Q) * V0).sum(1)[w[:, 0] > np.log1p(20)].mean():.4f}')
Vb = unit(np.mean(Vs, 0)); Ub = np.mean(Us, 0); n = np.linalg.norm(Ub, axis=1, keepdims=True); Ub = Ub / np.maximum(n, 1.0)
s2 = np.mean([((v - np.mean(Vs, 0)) ** 2).sum(1) for v in Vs], 0)
print(f'bagged: cos(V_bag, ref) mean {(Vb * V0).sum(1).mean():.4f}; between-fit var median {np.median(s2):.4f}, items <3 clicks {np.median(s2[w[:, 0] < np.log1p(3)]):.4f}, 20+ {np.median(s2[w[:, 0] > np.log1p(20)]):.4f}')
np.savez(out, U=Ub.astype(np.float32), V=Vb.astype(np.float32)); np.save(out.replace('.npz', '_Vbag.npy'), Vb.astype(np.float32)); print('saved', out)
