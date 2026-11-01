#!/usr/bin/env python3
"""loop-wasabi W1 report: (1) split-half c_AB of each arm's half-fitted sphere vectors (the two halves share no users,
each with its own SVD + ft start, as splithalf.py), Procrustes-aligned, over items with >= S pre-C4 clicks in both
halves; paired bootstrap over items of c_AB(arm) - c_AB(base). (2) taste-only within-event AUC on the VAL_DAY=4 first
events, Rocchio and mean-history queries, paired bootstrap over events of arm - base."""
import os, sys
os.environ.setdefault('WORLD', 'real')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'docs', 'R5_LOOP', 'diag'))
from r7_common import *  # noqa

B = 1000; rng = np.random.default_rng(0)
W = load_world(); pre = W['cl_t'] < C4; CU, CI = W['cl_u'][pre], W['cl_i'][pre]
perm = np.random.default_rng(0).permutation(NU); hu = np.ones(NU, np.int8); hu[perm[:NU // 2]] = 0
sA = np.bincount(CI[hu[CU] == 0], minlength=NI); sB = np.bincount(CI[hu[CU] == 1], minlength=NI)


def procr(A, Bm):
    U_, _, Wt = np.linalg.svd(Bm.T @ A); return Bm @ (U_ @ Wt)


def cab(VA, VB, idx):
    return np.einsum('id,id->i', VA[idx], procr(VA[idx], VB[idx]))


arms = [a for a in ('base', 'expo_fix', 'expo_ev') if all(os.path.exists(f'{TW_DIR}/w1_V_{a}_h{h}.npy') for h in (0, 1))]
print('=== split-half c_AB (Procrustes, items with >= S pre-C4 clicks in both halves) ===')
for S in (1, 5, 10, 20, 50):
    sh = np.flatnonzero((sA >= S) & (sB >= S))
    cs = {a: cab(np.load(f'{TW_DIR}/w1_V_{a}_h0.npy').astype(np.float64), np.load(f'{TW_DIR}/w1_V_{a}_h1.npy').astype(np.float64), sh) for a in arms}
    line = f'S>={S:3d} n={len(sh):6d} ' + ' '.join(f'{a} {cs[a].mean():.4f}' for a in arms)
    for a in arms[1:]:
        VA0, VB0 = (np.load(f'{TW_DIR}/w1_V_base_h{h}.npy').astype(np.float64) for h in (0, 1))
        VA1, VB1 = (np.load(f'{TW_DIR}/w1_V_{a}_h{h}.npy').astype(np.float64) for h in (0, 1))
        bs = []
        for _ in range(200):
            j = sh[rng.integers(0, len(sh), len(sh))]
            bs.append(cab(VA1, VB1, j).mean() - cab(VA0, VB0, j).mean())
        d = cs[a].mean() - cs['base'].mean(); lo, hi = np.percentile(bs, [2.5, 97.5])
        line += f' | d({a}) {d:+.4f} [{lo:+.4f}, {hi:+.4f}]'
    print(line, flush=True)

print('\n=== taste-only within, VAL_DAY=4 first events (paired bootstrap over events) ===')
E = dict(np.load(EVF)); Yv = W['Y'][E['vev']]; has = Yv.any(1); Y1 = Yv[has]


def pe_within(t):
    s = t[has] + 1e-9 * np.random.default_rng(0).random(t[has].shape); sc = s[Y1][:, None]
    return ((s < sc).sum(1) + 0.5 * ((s == sc).sum(1) - 1)) / 9


full = [a for a in ('base', 'expo_fix', 'expo_learn', 'expo_ev', 'expo_ev_learn') if os.path.exists(f'{TW_DIR}/w1_taste_{a}.npz')]
T = {a: dict(np.load(f'{TW_DIR}/w1_taste_{a}.npz')) for a in full}
ix = rng.integers(0, has.sum(), (B, has.sum()))
for q, nm in (('tR', 'Rocchio'), ('tH', 'mean-history')):
    w0 = pe_within(T['base'][q])
    print(f'{nm:13s} base {w0.mean():.5f}')
    for a in full[1:]:
        w1 = pe_within(T[a][q]); d = w1 - w0; bd = d[ix].mean(1); lo, hi = np.percentile(bd, [2.5, 97.5])
        print(f'{nm:13s} {a:14s} {w1.mean():.5f}  d {d.mean():+.5f} [{lo:+.5f}, {hi:+.5f}]')
