import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
T = np.load('data/train.npz'); fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2**32) % 4
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
f24 = np.load('work_c5/r101/r101_f24_b14_va.npy').astype(float); base = zb + 0.07 * f24
bf = np.array([AUC(y[fold == f], base[fold == f]) for f in range(4)])
for tag in ('itempp', 'c4.5_itempp'):
    x = np.load(f'work_c5/r101/r101_f24_b14_{tag}_va.npy').astype(float)
    sw = np.array([AUC(y[fold == f], zb[fold == f] + 0.07 * x[fold == f]) - bf[f] for f in range(4)])
    both = []
    for f in range(4):
        tr = fold != f; g = max((AUC(y[tr], base[tr] + g_ * (x - f24)[tr]), g_) for g_ in (0.02, 0.05, 0.07, 0.1, 0.15))[1]
        both.append(AUC(y[fold == f], base[fold == f] + g * (x - f24)[fold == f]) - bf[f])
    both = np.array(both)
    print(f'{tag:12s} SWAP {sw.mean():+.6f} folds {np.round(sw * 1e5).astype(int)} ({(sw > 0).sum()}/4) | BOTH (x - f24 added) {both.mean():+.6f} folds {np.round(both * 1e5).astype(int)} ({(both > 0).sum()}/4) | corr with f24 {np.corrcoef(x, f24)[0, 1]:.4f}')
