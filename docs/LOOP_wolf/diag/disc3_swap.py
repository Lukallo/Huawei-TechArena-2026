#!/usr/bin/env python3
"""Paired SWAP test on the P4 val side (house halves as wolf_screen.py): for a candidate column NEW and a reference column REF
(both std-ed), fit g separately for each on the train half (ADD arm, grid 0..0.14), score P4 + g NEW and P4 + g REF on the test half,
report the paired difference per fold, and a 1000-event bootstrap of the paired difference at the median g's.
  python disc3_swap.py REF_va.npy NEW_va.npy [NEW2_va.npy ...]      (env BASE= to override the P4 base)
"""
import os, sys, numpy as np
BR = '/home/user/br'; POOL = '/home/user/cdev/adx/pool_rg/pool_r6_rg.npz'
y = np.load(POOL)['y_va'].astype(np.int8); N = len(y); E = N // 10
base = np.load(os.environ.get('BASE', f'{BR}/box2_PROBE_P4_va.npy')).astype(np.float64)
GR = np.round(np.arange(0, 0.141, 0.01), 3)
rng = np.random.default_rng(0); splits = []
for rep in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); splits += [h, ~h]
rb = np.random.default_rng(1); BWE = np.stack([np.bincount(rb.choice(E, E), minlength=E).astype(np.int8) for _ in range(1000)])
def sub_auc(s, m):
    o = np.argsort(s[m], kind='stable'); yy = y[m][o]; neg = (yy == 0); cn = np.cumsum(neg) - neg
    return float((cn * (yy == 1)).sum() / ((yy == 1).sum() * neg.sum()))
def wauc(s, w):
    o = np.argsort(s, kind='stable'); yy = y[o]; ww = w[o]; wn = ww * (yy == 0); wp = ww * (yy == 1); cn = np.cumsum(wn) - wn
    return float((wp * cn).sum() / (wp.sum() * wn.sum()))
std = lambda v: (v - v.mean()) / v.std()
ref = std(np.load(sys.argv[1]).astype(np.float64).ravel())
def fit(z):
    gs, d = [], []
    for tr in splits:
        te = ~tr; g = max(GR, key=lambda g: sub_auc(base + g * z, tr)); gs.append(g); d.append(sub_auc(base + g * z, te) - sub_auc(base, te))
    return np.array(gs), np.array(d)
g_ref, d_ref = fit(ref)
print(f'REF {os.path.basename(sys.argv[1])}: honest {d_ref.mean():+.7f} folds {np.round(d_ref * 1e5, 1).tolist()} g {g_ref.tolist()}', flush=True)
for p in sys.argv[2:]:
    z = std(np.load(p).astype(np.float64).ravel()); g_new, d_new = fit(z); dd = d_new - d_ref
    gr, gn = float(np.median(g_ref)), float(np.median(g_new))
    s_new, s_ref = base + gn * z, base + gr * ref
    bs = np.array([wauc(s_new, w) - wauc(s_ref, w) for w in (np.repeat(c.astype(np.float64), 10) for c in BWE)])
    print(f'NEW {os.path.basename(p)}: honest {d_new.mean():+.7f} folds {np.round(d_new * 1e5, 1).tolist()} g {g_new.tolist()}; '
          f'corr with REF {np.corrcoef(z, ref)[0, 1]:.4f}\n   SWAP new - ref: {dd.mean():+.7f} folds {np.round(dd * 1e5, 1).tolist()} ({(dd > 0).sum()}/4); '
          f'boot (g {gn} vs {gr}) P {np.mean(bs > 0):.3f} p10 {np.percentile(bs, 10):+.7f} median {np.median(bs):+.7f}', flush=True)
