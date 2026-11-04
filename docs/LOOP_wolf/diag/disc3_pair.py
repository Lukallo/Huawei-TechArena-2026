#!/usr/bin/env python3
"""Joint 2-column fit on the P4 val side: base + g1 A + g2 B, (g1, g2) chosen on the train half over a 2-D grid, scored on the test
half (house halves as wolf_screen.py). Reports honest delta of the pair, of A alone, of B alone, and pair - best single.
  python disc3_pair.py A_va.npy B_va.npy        (env BASE=, GMAX=0.1, STEP=0.01)
"""
import os, sys, numpy as np
BR = '/home/user/br'; POOL = '/home/user/cdev/adx/pool_rg/pool_r6_rg.npz'
y = np.load(POOL)['y_va'].astype(np.int8); N = len(y); E = N // 10
base = np.load(os.environ.get('BASE', f'{BR}/box2_PROBE_P4_va.npy')).astype(np.float64)
GMAX = float(os.environ.get('GMAX', 0.1)); STEP = float(os.environ.get('STEP', 0.01)); GR = np.round(np.arange(0, GMAX + 1e-9, STEP), 3)
rng = np.random.default_rng(0); splits = []
for rep in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); splits += [h, ~h]
def sub_auc(s, m):
    o = np.argsort(s[m], kind='stable'); yy = y[m][o]; neg = (yy == 0); cn = np.cumsum(neg) - neg
    return float((cn * (yy == 1)).sum() / ((yy == 1).sum() * neg.sum()))
std = lambda v: (v - v.mean()) / v.std()
A = std(np.load(sys.argv[1]).astype(np.float64).ravel()); B = std(np.load(sys.argv[2]).astype(np.float64).ravel())
print(f'A {os.path.basename(sys.argv[1])}  B {os.path.basename(sys.argv[2])}  corr {np.corrcoef(A, B)[0, 1]:.4f}', flush=True)
dp, da, db, gs = [], [], [], []
for tr in splits:
    te = ~tr; b0 = sub_auc(base, te)
    tab = {(g1, g2): sub_auc(base + g1 * A + g2 * B, tr) for g1 in GR for g2 in GR}
    g1, g2 = max(tab, key=tab.get); ga = max(GR, key=lambda g: tab[(g, 0.0)]); gb = max(GR, key=lambda g: tab[(0.0, g)])
    dp.append(sub_auc(base + g1 * A + g2 * B, te) - b0); da.append(sub_auc(base + ga * A, te) - b0); db.append(sub_auc(base + gb * B, te) - b0); gs.append((g1, g2, ga, gb))
    print(f'  fold: pair g ({g1}, {g2}) {dp[-1] * 1e5:+.1f}e-5 | A alone g {ga} {da[-1] * 1e5:+.1f}e-5 | B alone g {gb} {db[-1] * 1e5:+.1f}e-5', flush=True)
dp, da, db = map(np.array, (dp, da, db))
print(f'PAIR honest {dp.mean():+.7f} ({(dp > 0).sum()}/4) | A alone {da.mean():+.7f} | B alone {db.mean():+.7f} | pair - A {(dp - da).mean():+.7f} '
      f'({((dp - da) > 0).sum()}/4) | pair - B {(dp - db).mean():+.7f} ({((dp - db) > 0).sum()}/4) | B - A {(db - da).mean():+.7f} ({((db - da) > 0).sum()}/4)')
