# R146 per-user beta (from R138, S3 replication of wolf's W_ANY): F24 with the has-click likelihood part weighted WANY, SWAP for f24 on the stand-in
# (combo9 probit-rank + 0.02 R102 + g f24_x, g refit per training folds over a grid), paired vs WANY 1 with the same IS draws.
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
D = 'work_c5/r101/'; Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
T = np.load('data/train.npz'); fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2**32) % 4
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
b0 = zb + 0.02 * np.load('work_c5/r102_bb_val_tau0.npy').astype(float)
cols = {'1': np.load(D + 'r101_f24_b14_va.npy'), **{a: np.load(D + f'r101_f24_b14_{a}_va.npy') for a in ('bua0.25', 'bua0.3', 'bua0.4', 'bua0.3_ev', 'bua0.3_warm', 'bua0.3_clk', 'wany0_bua0.3')}}
cols = {k: v.astype(float) for k, v in cols.items()}; GS = (0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.12)
def honest(c):
    out = []
    for f in range(4):
        tr = fold != f; g = max((AUC(y[tr], b0[tr] + g_ * c[tr]), g_) for g_ in GS)[1]; out.append((AUC(y[fold == f], b0[fold == f] + g * c[fold == f]), g))
    return np.array([o[0] for o in out]), [o[1] for o in out]
a1, g1 = honest(cols['1']); print(f'W 1   honest folds {np.round(a1, 6)} g {g1}')
ev = np.arange(N) // 10; ne = N // 10; rng = np.random.default_rng(0)
for k in ('bua0.25', 'bua0.3', 'bua0.4', 'bua0.3_ev', 'bua0.3_warm', 'bua0.3_clk', 'wany0_bua0.3'):
    a, g = honest(cols[k]); d = a - a1
    print(f'{k:13s} corr vs W1 {np.corrcoef(cols[k], cols["1"])[0, 1]:.4f} | standalone {AUC(y, cols[k]):.5f} | SWAP honest {d.mean():+.7f} folds {np.round(d * 1e6).astype(int)} ({(d > 0).sum()}/4) g {g}')
    sA = b0 + 0.07 * cols[k]; sB = b0 + 0.07 * cols['1']; bs = []
    for _ in range(300):
        e = rng.integers(0, ne, ne); ix = (e[:, None] * 10 + np.arange(10)).ravel(); bs.append(AUC(y[ix], sA[ix]) - AUC(y[ix], sB[ix]))
    bs = np.array(bs); print(f'      fixed g 0.07 full {AUC(y, sA) - AUC(y, sB):+.7f}; bootstrap P(>0) {(bs > 0).mean():.2f} p10 {np.percentile(bs, 10):+.7f}')
