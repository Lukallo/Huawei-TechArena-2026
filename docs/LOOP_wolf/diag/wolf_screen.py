#!/usr/bin/env python3
"""Wolf fast offset screen on the FIXED P4 val side (P2 + R95 clogit split offset; since 23:30 3 Nov, was P2), pool va_rowidx order.
Not the formal gate (no Caruana refit per half: the base is box2_PROBE_P2_va.npy as shipped), but same house halves
(rng(0), 2 reps x 2 halves by event), g picked on the train half, scored on the test half, 1000-event bootstrap at the median g.
  python wolf_screen.py NEW_va.npy [NEW2_va.npy ...]      (env BASE= to override, GRID=neg to allow negative g)
Arms: ADD (g z), MEAN (g event-mean z), DEMEAN (g (z - event mean)). Prints corr with F24 / R102 event values.
"""
import os, sys, numpy as np
BR = os.environ.get('BR', '/home/user/br'); POOL = os.environ.get('POOL', '/home/user/cdev/adx/pool_rg/pool_r6_rg.npz')
y = np.load(POOL)['y_va'].astype(np.int8); N = len(y); E = N // 10
base = np.load(os.environ.get('BASE', f'{BR}/box2_PROBE_P5_va.npy')).astype(np.float64)
F = np.load(f'{BR}/fm_f24_va.npy').astype(np.float64); R = np.load(f'{BR}/box3_r102_va.npy').astype(np.float64)
evm = lambda v: v.reshape(E, 10).mean(1)

def wauc(s, w=None, order=None):
    """AUC with row weights (bootstrap counts); ties broken arbitrarily (continuous scores)."""
    o = np.argsort(s, kind='stable') if order is None else order
    yy = y[o]; ww = np.ones(N) if w is None else w[o]
    wn = ww * (yy == 0); wp = ww * (yy == 1)
    cn = np.cumsum(wn) - wn
    return float((wp * cn).sum() / (wp.sum() * wn.sum()))

GR = np.round(np.arange(-0.14 if os.environ.get('GRID') == 'neg' else 0, 0.141, 0.01), 3)
rng = np.random.default_rng(0); splits = []
for rep in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); splits += [h, ~h]
rb = np.random.default_rng(1); BWE = np.stack([np.bincount(rb.choice(E, E), minlength=E).astype(np.int8) for _ in range(1000)])   # per-event counts (48 MB)

def sub_auc(s, m):
    o = np.argsort(s[m], kind='stable'); yy = y[m][o]; neg = (yy == 0); cn = np.cumsum(neg) - neg
    return float((cn * (yy == 1)).sum() / ((yy == 1).sum() * neg.sum()))

def screen(name, z):
    z = (z - z.mean()) / z.std(); zb = np.repeat(evm(z), 10); zw = z - zb
    ce = lambda a: np.corrcoef(evm(z), evm(a))[0, 1]
    print(f'== {name}: AUC alone {sub_auc(z, np.ones(N, bool)):.5f}; event corr F24 {ce(F):+.3f} R102 {ce(R):+.3f}; '
          f'row corr F24 {np.corrcoef(z, F)[0, 1]:+.3f}; between-var share {zb.var():.3f}', flush=True)
    AR = os.environ.get('ARMS', 'ADD,MEAN,DEMEAN').split(',')
    for arm, x in [(a, v) for a, v in (('ADD', z), ('MEAN', zb), ('DEMEAN', zw)) if a in AR]:
        d, gs = [], []
        for tr in splits:
            te = ~tr; g = max(GR, key=lambda g: sub_auc(base + g * x, tr)); gs.append(g)
            d.append(sub_auc(base + g * x, te) - sub_auc(base, te))
        d = np.array(d); gm = float(np.median(gs))
        if gm == 0:
            print(f'  {arm:6s} honest {d.mean():+.7f} folds {np.round(d * 1e5, 1).tolist()} g {gs} -> 0 (no bootstrap)', flush=True); continue
        s = base + gm * x; o1 = np.argsort(s, kind='stable'); o0 = np.argsort(base, kind='stable')
        bs = np.array([wauc(s, w, o1) - wauc(base, w, o0) for w in (np.repeat(c.astype(np.float64), 10) for c in BWE)])
        print(f'  {arm:6s} honest {d.mean():+.7f} folds {np.round(d * 1e5, 1).tolist()} ({(d > 0).sum()}/4) g {gs} -> {gm}; '
              f'boot P {np.mean(bs > 0):.3f} p10 {np.percentile(bs, 10):+.7f}', flush=True)

if __name__ == '__main__':
    for p in sys.argv[1:]:
        screen(os.path.basename(p), np.load(p).astype(np.float64).ravel())
