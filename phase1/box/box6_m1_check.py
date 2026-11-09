#!/usr/bin/env python3
"""box6 independent M1 LATER-CUT scales check (box3 pre-reg 18:47): 9 scales theta on B+L22,
coordinate ascent on fresh d6 train halves, read on the held-out halves vs theta=1.
Files: /tmp/opencode/m1 (downloaded box-results-3 assets) + local L22/weights.
usage: python box/box6_m1_check.py
"""
import json
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

D = '/tmp/opencode/m1/'
T = np.load('data/train.npz'); Z = np.load('adx/pool_rg/pool_r6_rg.npz')
rows = np.load('box5_d6_rows.npy').astype(np.int64); y = T['r_click'][rows].astype(int); N = len(y); E = N // 10
pr = lambda x: norm.ppf((rankdata(x) - 0.5) / len(x))
z = lambda v: (v - v.mean()) / v.std()
ld = lambda f: np.load(D + f).astype(np.float64).ravel()

X = np.load(D + 'box3_r171_X_d6.npy').astype(np.float64)
F = json.load(open('box/work/r170/r170_final_weights.json'))
w = np.array(F['w_p5_control_all_c4'], np.float64)
assert X.shape[1] == len(w) == 29
fin = np.isfinite(X).all(0); assert fin.sum() == 18, fin.sum()
Xa = X[:, fin]; wa = w[fin]
bc = pr((Xa * wa).sum(1) / wa.sum())

PD = {'f24': 0.07 * ld('magpie_d6_f24.npy'), 'r102': 0.02 * ld('magpie_d6_r102.npy'),
      'w6b': 0.034 * ld('wolf_w6b_d6.npy'), 'r95': ld('box5_r95off_d6.npy')}
PI = {'gF_limpctrW': ld('box1c_gA_i_limp_x_i_ctr_W_d6.npy'), 'anti10': ld('box1c_anti10_add_d6.npy'),
      'cdm': ld('jules_cdm_meansim_d6.npy'), 'L1': ld('box4_L1_d6.npy')}
G11 = json.load(open(D + 'P11c_L11_c125_recipe.json'))['g']
P11x = sum(G11[k] * (PI[k] if k == 'L1' else z(PI[k])) for k in PI)
J6 = ld('box1_j6n16_d6.npy')
L22d = np.load('/tmp/opencode/l22/unz/data/r8/d6/lev2_L22B30_d6.npy').astype(np.float64).ravel()
L22va = np.load('/tmp/opencode/l22/unz/data/r8/d6/lev2_L22B30_va.npy').astype(np.float64).ravel()
lo, hi = np.percentile(L22va, [0.1, 99.9]); vv = np.clip(L22va, lo, hi)
zL22 = lambda x: (np.clip(x, lo, hi) - vv.mean()) / vv.std()

KEYS = ['f24', 'r102', 'r95', 'w6b', 'gF_limpctrW', 'anti10', 'cdm', 'L1', 'L22']
def ray(th):
    p5 = bc + sum(th[k] * PD[k] for k in ('f24', 'r102', 'r95', 'w6b'))
    p11 = p5 + sum(th[k] * G11[k] * (PI[k] if k == 'L1' else z(PI[k])) for k in PI)
    p10 = p5 + 0.025 * J6
    return pr(0.25 * pr(p5) + 1.25 * pr(p11) - 0.5 * pr(p10)) + 0.79 * 0.010 * th['L22'] * zL22(L22d)

GRID = [0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
one = {k: 1.0 for k in KEYS}
base = ray(one)
ev6 = T['r_ev'][rows].reshape(-1, 10)[:, 0]
fresh = ~np.isin(ev6, np.unique(T['r_ev'][Z['va_rowidx']]))
evf = np.flatnonzero(fresh); print('fresh events', len(evf), 'base AUC fresh', round(AUC(y[np.repeat(fresh, 10)], base[np.repeat(fresh, 10)]), 6), flush=True)
rng = np.random.default_rng(0); splits = []
for _ in range(2):
    m = rng.random(len(evf)) < 0.5
    splits += [(evf[m], evf[~m]), (evf[~m], evf[m])]
res = []
for si, (tr, te) in enumerate(splits):
    trm = np.repeat(np.isin(ev6, ev6[tr]), 10); tem = np.repeat(np.isin(ev6, ev6[te]), 10)
    th = dict(one)
    for sweep in range(2):
        for k in KEYS:
            best = th[k]; ba = AUC(y[trm], ray(th)[trm])
            for v in GRID:
                th2 = dict(th); th2[k] = v; a = AUC(y[trm], ray(th2)[trm])
                if a > ba: ba, best = a, v
            th[k] = best
    d = AUC(y[tem], ray(th)[tem]) - AUC(y[tem], base[tem])
    res.append(d); print('split', si, 'theta', {k: th[k] for k in KEYS}, 'held-out delta %+.6f' % d, flush=True)
print('mean held-out delta %+.6f' % np.mean(res), 'per-split', ['%+.1e' % x for x in res], flush=True)
print('M1_CHECK_DONE')
