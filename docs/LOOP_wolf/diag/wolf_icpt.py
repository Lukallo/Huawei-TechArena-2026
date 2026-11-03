#!/usr/bin/env python3
"""W5 item quality intercepts inside the joint-MAP b14 MNL (Wolf). U, V fixed at the joint MAP (events < C4 + warm-ups);
b_i by damped diagonal Newton on the exact 11-way MNL (outside c 3.5) with L2 prior 1/s^2 (sum-0 centred), s^2 by EB from the
excess variance var(b_raw) - mean(1/h_i) on items with >= 50 showings. Columns (val rows, pool order):
  b    : posterior-mean b_i (row level)
  dlp  : log p_MNL(with b) - log p_MNL(without b), plug-in user (row level; carries the event-level logsumexp change too)
Leak-free: events < C4 + warm-ups < T0 only.
"""
import os, numpy as np, torch
T0, DAY, NU, NI, B, C = 1737331200, 86400, 54456, 50000, 14.0, 3.5; CUT = T0 + 4 * DAY
OUTD = os.environ.get('OUTD', '/home/user/work/w5'); os.makedirs(OUTD, exist_ok=True); JOINT = os.environ.get('JOINT', '/home/user/work/r10/joint_b14.npz')
T = np.load('/home/user/cdev/data/train.npz'); o = np.argsort(T['r_ev'], kind='stable')
cand = T['r_item'][o].reshape(-1, 10).astype(np.int64); yev = T['r_click'][o].reshape(-1, 10)
pre = np.flatnonzero(T['e_ts'] < CUT); eu = T['e_user'][pre].astype(np.int64); Ce = torch.from_numpy(cand[pre]); Ye = torch.from_numpy(yev[pre].astype(np.float64))
Z = np.load(JOINT); U = Z['U'].astype(np.float64); V = Z['V'].astype(np.float64)
Un = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-9); Un[np.linalg.norm(U, axis=1) < 1e-6] = 0
Vn = torch.from_numpy(V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9))
z0 = B * torch.einsum('ed,ekd->ek', torch.from_numpy(Un[eu]), Vn[Ce])
Cf = Ce.reshape(-1); h_cnt = torch.bincount(Cf, minlength=NI).double()

def fit(lam):
    b = torch.zeros(NI, dtype=torch.float64)
    for it in range(30):
        z = z0 + b[Ce]; lse = torch.logsumexp(torch.cat([z, torch.full((len(z), 1), C, dtype=torch.float64)], 1), 1); p = torch.exp(z - lse[:, None])
        g = torch.zeros(NI, dtype=torch.float64).index_add_(0, Cf, (Ye - p).reshape(-1)) - lam * b
        h = torch.zeros(NI, dtype=torch.float64).index_add_(0, Cf, (p * (1 - p)).reshape(-1)) + lam + 1e-6
        b = b + 0.8 * g / h; b = b - (b * h_cnt).sum() / h_cnt.sum()
    return b.numpy(), h.numpy()

braw, hraw = fit(1.0)
m50 = h_cnt.numpy() >= 50; ex = braw[m50].var() - np.mean(1 / hraw[m50]); s2 = max(ex, 1e-4)
print(f'raw sd(b) {braw[m50].std():.3f}, mean noise var {np.mean(1 / hraw[m50]):.4f}, EB s^2 {s2:.4f} (sd {np.sqrt(s2):.3f})', flush=True)
b, _ = fit(1.0 / s2)
print(f'posterior b: sd {b.std():.3f}; corr with log1p(showings) {np.corrcoef(b, np.log1p(h_cnt.numpy()))[0, 1]:+.3f}', flush=True)
ri = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz')['va_rowidx']; vu = T['r_user'][ri].astype(np.int64); vi = T['r_item'][ri].astype(np.int64)
zv = B * np.einsum('nd,nd->n', Un[vu], Vn.numpy()[vi]).reshape(-1, 10); zb = zv + b[vi].reshape(-1, 10)
lp = lambda z: z - np.logaddexp(np.log(np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)) + z.max(1, keepdims=True), C)
std = lambda v: ((v - v.mean()) / v.std()).astype(np.float32)
np.save(f'{OUTD}/w5_b_va.npy', std(b[vi])); np.save(f'{OUTD}/w5_dlp_va.npy', std((lp(zb) - lp(zv)).ravel()))
print('written', flush=True)
