#!/usr/bin/env python3
"""R125 item-specific taste slopes (Wolf). Joint-MAP b14 MNL (U, V fixed, outside c 3.5), events < C4. Item j's utility
(1 + d_j) * x_ej, x = B u.v_j; d_j by Newton (exact MNL gradient / Fisher) with L2 1/s^2, s^2 by EB (excess variance of raw d on
items with >= 500 showings). Kill check: number of items with |d_raw| > 2 SE. Row offset d_j * x (val rows, plug-in user), written
as is (ADD) — the screen also reports MEAN / DEMEAN. Leak-free: events < C4 + warm-ups only.
"""
import os, numpy as np, torch
T0, DAY, NU, NI, B, C = 1737331200, 86400, 54456, 50000, 14.0, 3.5; CUT = T0 + 4 * DAY
OUTD = '/home/user/work/r125'; os.makedirs(OUTD, exist_ok=True)
T = np.load('/home/user/cdev/data/train.npz'); o = np.argsort(T['r_ev'], kind='stable')
cand = T['r_item'][o].reshape(-1, 10).astype(np.int64); yev = T['r_click'][o].reshape(-1, 10)
pre = np.flatnonzero(T['e_ts'] < CUT); eu = T['e_user'][pre].astype(np.int64); Ce = torch.from_numpy(cand[pre]); Ye = torch.from_numpy(yev[pre].astype(np.float64))
Z = np.load('/home/user/work/wolfin/wolfin_joint_b14_c4.npz'); U = Z['U'].astype(np.float64); V = Z['V'].astype(np.float64)
Un = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-9); Un[np.linalg.norm(U, axis=1) < 1e-6] = 0
Vn = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
X = B * torch.einsum('ed,ekd->ek', torch.from_numpy(Un[eu]), torch.from_numpy(Vn)[Ce]); Cf = Ce.reshape(-1); cnt = torch.bincount(Cf, minlength=NI).numpy()
def fit(lam, iters=25):
    d = torch.zeros(NI, dtype=torch.float64)
    for _ in range(iters):
        z = X * (1 + d[Ce]); lse = torch.logsumexp(torch.cat([z, torch.full((len(z), 1), C, dtype=torch.float64)], 1), 1); p = torch.exp(z - lse[:, None])
        g = torch.zeros(NI, dtype=torch.float64).index_add_(0, Cf, ((Ye - p) * X).reshape(-1)) - lam * d
        h = torch.zeros(NI, dtype=torch.float64).index_add_(0, Cf, (p * (1 - p) * X * X).reshape(-1)) + lam + 1e-6
        d = d + 0.8 * g / h
    return d.numpy(), h.numpy()
draw, h = fit(1e-3); se = 1 / np.sqrt(h); m5 = cnt >= 500
nsig = int((np.abs(draw[m5]) > 2 * se[m5]).sum()); exp_ = int(round(m5.sum() * 0.0455)); mu5 = draw[m5].mean(); nsc = int((np.abs(draw[m5] - mu5) > 2 * se[m5]).sum()); print(f"mean d on >=500 {mu5:+.4f}; around that mean |d - mean| > 2 SE: {nsc}")
ex = draw[m5].var() - np.mean(se[m5] ** 2); s2 = max(ex, 1e-6)
print(f'items >= 500 showings {m5.sum()}; |d| > 2 SE: {nsig} (chance ~{exp_}); raw sd {draw[m5].std():.3f}, mean SE {se[m5].mean():.3f}, EB s {np.sqrt(s2):.3f}', flush=True)
d, _ = fit(1 / s2); print(f'posterior d: sd {d.std():.4f} (>=500: {d[m5].std():.4f}); corr with log showings {np.corrcoef(d, np.log1p(cnt))[0, 1]:+.3f}', flush=True)
ri = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz')['va_rowidx']; vu = T['r_user'][ri].astype(np.int64); vi = T['r_item'][ri].astype(np.int64)
xv = B * np.einsum('nd,nd->n', Un[vu], Vn[vi]); col = d[vi] * xv
np.save(f'{OUTD}/r125_va.npy', ((col - col.mean()) / col.std()).astype(np.float32)); print('written', flush=True)
