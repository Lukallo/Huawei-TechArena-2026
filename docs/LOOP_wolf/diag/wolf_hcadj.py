#!/usr/bin/env python3
"""W8 slate-adjusted user has-click propensity (Wolf, 08:06 lane: per-user posterior offsets beyond f24 / W6b).
R102 = beta-binomial of the user's has-click rate, blind to slate quality. Here: joint-MAP b14 MNL (U, V, outside c 3.5) gives each past
event's expected has-click p_e = 1 - softmax_outside(beta u.v_slate; c); the user's propensity shift delta_u (logit scale on the outside
constant) = shrunk one-step Newton  sum_e (hc_e - p_e) / (sum_e p_e (1 - p_e) + 1/s^2), s by EB (excess variance on users with >= 10 events).
Columns per scored event (all 10 rows): 'adj' = delta_u; 'adjx' = delta_u rescaled by the scored slate's own p(1-p) (marginal effect).
MODE=va (C4, pool rows, wolfin c4 joint) | d6 (C6, box5_d6_rows, JOINT=<c6 joint npz>). Leak-free: events < cut only.
"""
import os, numpy as np, torch
T0, DAY, NU, B, C = 1737331200, 86400, 54456, 14.0, 3.5
MODE = os.environ.get('MODE', 'va'); CUT = T0 + (4 if MODE == 'va' else 6) * DAY; OUT = '/home/user/work/hcadj'; os.makedirs(OUT, exist_ok=True)
JOINT = os.environ.get('JOINT', '/home/user/work/wolfin/wolfin_joint_b14_c4.npz')
T = np.load('/home/user/cdev/data/train.npz'); o = np.argsort(T['r_ev'], kind='stable')
cand = T['r_item'][o].reshape(-1, 10).astype(np.int64); hc = T['r_click'][o].reshape(-1, 10).max(1).astype(np.float64)
Z = np.load(JOINT); U = Z['U'].astype(np.float64); V = Z['V'].astype(np.float64)
Un = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-9); Un[np.linalg.norm(U, axis=1) < 1e-6] = 0
Vn = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
def lse(users, slates):
    z = B * np.einsum('ed,ekd->ek', Un[users], Vn[slates]); m = z.max(1, keepdims=True); return np.log(np.exp(z - m).sum(1)) + m[:, 0]
pe = np.flatnonzero(T['e_ts'] < CUT); eu = T['e_user'][pe].astype(np.int64)
L = np.concatenate([lse(eu[a:a + 100000], cand[pe][a:a + 100000]) for a in range(0, len(pe), 100000)])
for _ in range(30):   # global outside constant refit so mean p == mean has-click (c 3.5 is a within-slate fit, misscaled for P(any))
    p = 1 / (1 + np.exp(C - L)); C -= (hc[pe].mean() - p.mean()) / np.mean(p * (1 - p))
p = 1 / (1 + np.exp(C - L)); print(f'refit global c {C:.3f}', flush=True)
pany = lambda users, slates: 1 / (1 + np.exp(C - lse(users, slates)))
r = hc[pe] - p; w = p * (1 - p)
num = np.bincount(eu, weights=r, minlength=NU); den = np.bincount(eu, weights=w, minlength=NU); n = np.bincount(eu, minlength=NU)
raw = num / np.maximum(den, 1e-9); ok = n >= 10; s2 = max(np.var(raw[ok]) - np.mean(1 / den[ok]), 1e-4)
delta = num / (den + 1 / s2)
print(f'{MODE}: events < cut {len(pe):,}; mean hc {hc[pe].mean():.4f} vs mean p {p.mean():.4f}; EB s {np.sqrt(s2):.3f}; sd(delta) {delta[n > 0].std():.3f}', flush=True)
if MODE == 'va':
    ri = np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz')['va_rowidx']
else:
    ri = np.load('/home/user/br/d6/box5_d6_rows.npy')
su = T['r_user'][ri][::10].astype(np.int64); ss = T['r_item'][ri].reshape(-1, 10).astype(np.int64); ps = pany(su, ss)
std = lambda v: ((v - v.mean()) / v.std()).astype(np.float32)
np.save(f'{OUT}/w8_adj_{MODE}.npy', std(np.repeat(delta[su], 10))); np.save(f'{OUT}/w8_adjx_{MODE}.npy', std(np.repeat(delta[su] * ps * (1 - ps), 10)))
R = np.load('/home/user/br/box3_r102_va.npy' if MODE == 'va' else '/home/user/br/d6m/magpie_d6_r102.npy').astype(float)[::10]
print(f'  event corr with R102: adj {np.corrcoef(delta[su], R)[0, 1]:+.3f}, adjx {np.corrcoef(delta[su] * ps * (1 - ps), R)[0, 1]:+.3f}', flush=True)
