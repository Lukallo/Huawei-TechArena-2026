# R138b: 3-seed IS average for WANY 0 vs WANY 1 (seeds 0-2, same draws pairwise), SWAP on the stand-in, honest g + bootstrap.
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
D = 'work_c5/r101/'; Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
T = np.load('data/train.npz'); fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2**32) % 4
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
b0 = zb + 0.02 * np.load('work_c5/r102_bb_val_tau0.npy').astype(float); std = lambda v: (v - v.mean()) / v.std()
c1 = std(np.log(np.mean([np.load(f'{D}r101_raw_c3.5_r137k96s{s}_p.npy').astype(float) for s in range(3)], 0)))
c0 = std(np.log(np.mean([np.load(f'{D}r101_raw_c3.5_wany0' + ('' if s == 0 else f'_s{s}') + '_p.npy').astype(float) for s in range(3)], 0)))
GS = (0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.12)
def honest(c):
    r = []
    for f in range(4):
        tr = fold != f; g = max((AUC(y[tr], b0[tr] + g_ * c[tr]), g_) for g_ in GS)[1]; r.append(AUC(y[fold == f], b0[fold == f] + g * c[fold == f]))
    return np.array(r)
d = honest(c0) - honest(c1); print(f'3-seed W0 vs W1: standalone {AUC(y, c0):.5f} vs {AUC(y, c1):.5f}; SWAP honest {d.mean():+.7f} folds {np.round(d * 1e6).astype(int)} ({(d > 0).sum()}/4)')
ne = N // 10; rng = np.random.default_rng(0); sA = b0 + 0.08 * c0; sB = b0 + 0.08 * c1; bs = []
for _ in range(400):
    e = rng.integers(0, ne, ne); ix = (e[:, None] * 10 + np.arange(10)).ravel(); bs.append(AUC(y[ix], sA[ix]) - AUC(y[ix], sB[ix]))
bs = np.array(bs); print(f'fixed g 0.08 full {AUC(y, sA) - AUC(y, sB):+.7f}; bootstrap P(>0) {(bs > 0).mean():.2f} p10 {np.percentile(bs, 10):+.7f}')
