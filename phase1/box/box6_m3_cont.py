#!/usr/bin/env python3
"""box6 M3 (moonshot): exposure-normalised CONTINUOUS L22. Item groups = l22.py's cached NMF-20 groups
(lev2_nmfg_{mode}_s{seed}_g20.npy); user x group ctr table strictly before the mode's cut, EB-shrunk K=300,
weighted truncated SVD (weights sqrt(n/(n+K))), target score = reconstruction lift at (user, item's group);
5 NMF seeds averaged; ranks R in {4,8,16}; modes va/d6/ev; rows in the l22.py row orders.
usage: MODE=va python box/box6_m3_cont.py  -> box/work/m3/box6_m3_cont_R{r}_{mode}.npy
"""
import os, sys, json
import numpy as np
sys.path.insert(0, 'box')
NU, NI, G, K = 54456, 50000, 20, 300
MODE = os.environ.get('MODE', 'va'); OUT = os.environ.get('OUT', 'box/work/m3'); os.makedirs(OUT, exist_ok=True)
RANKS = (4, 8, 16)
T = np.load('data/train.npz')
ets, ev, it, us, yy = T['e_ts'], T['r_ev'], T['r_item'], T['r_user'], T['r_click'].astype(np.float64)
rts = ets[ev]
P = np.load('adx/pool_rg/pool_r6_rg.npz', allow_pickle=True)
if MODE == 'va':
    CUT = 1737676800; ridx = P['va_rowidx']; tu, ti = us[ridx], it[ridx]
elif MODE == 'd6':
    CUT = 1737849600; ridx = np.load('box5_d6_rows.npy').astype(np.int64); tu, ti = us[ridx], it[ridx]
else:
    CUT = 1737936000; E = np.load('data/eval.npz', allow_pickle=True)
    ix = {r: i for i, r in enumerate(E['r_rowid'].astype(str))}
    perm = np.array([ix[r] for r in P['ev_rowid'].astype(str)])
    tu, ti = E['r_user'][perm], E['r_item'][perm]
pre = rts < CUT
print(MODE, 'pre rows', int(pre.sum()), 'max pre ts', int(rts[pre].max()), 'target rows', len(tu), flush=True)
scores = {r: [] for r in RANKS}
for seed in range(5):
    g = np.load(f'data/r8/d6/lev2_nmfg_{MODE}_s{seed}_g20.npy')
    key = us[pre].astype(np.int64) * G + g[it[pre]]
    n = np.bincount(key, minlength=NU * G).reshape(NU, G).astype(np.float64)
    c = np.bincount(key, weights=yy[pre], minlength=NU * G).reshape(NU, G)
    pg = c.sum(0) / np.maximum(n.sum(0), 1)
    rate = (c + K * pg) / (n + K)
    lift = np.log(rate / np.maximum(pg, 1e-9))
    w = np.sqrt(n / (n + K))
    X = lift * w
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    tg = g[ti]
    for r in RANKS:
        recon = (U[:, :r] * s[:r]) @ Vt[:r]
        scores[r].append(recon[tu, tg])
    print('seed', seed, 'done', flush=True)
for r in RANKS:
    col = np.mean(scores[r], 0).astype(np.float32)
    np.save(f'{OUT}/box6_m3_cont_R{r}_{MODE}.npy', col)
    print(f'R{r}: saved {MODE} shape {col.shape} mean {col.mean():.5f} sd {col.std():.5f} finite {np.isfinite(col).mean():.4f}', flush=True)
print('M3_DONE')
