# increment of the delay-tempered F24 over base + 0.07 f24 (offset form; g cross-fitted; also the swap: base + 0.07 tau-col)
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
T = np.load('data/train.npz'); ev = T['r_ev'][ri]; fold = (ev.astype(np.int64) * 2654435761 % 2**32) % 4
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
f24 = np.load('work_c5/r101/r101_f24_b14_va.npy').astype(float)
base = zb + 0.07 * f24; bf = np.array([AUC(y[fold == f], base[fold == f]) for f in range(4)])
for tag in ('tau48', 'tau24', 'tau96', 'c4.5_tau48'):
    x = np.load(f'work_c5/r101/r101_f24_b14_{tag}_va.npy').astype(float)
    sw = np.array([AUC(y[fold == f], zb[fold == f] + 0.07 * x[fold == f]) - bf[f] for f in range(4)])
    inc = []
    for f in range(4):
        tr = fold != f; g = max((AUC(y[tr], base[tr] + g_ * (x - f24)[tr]), g_) for g_ in (0.02, 0.05, 0.07, 0.1, 0.15))[1]
        inc.append(AUC(y[fold == f], base[fold == f] + g * (x - f24)[fold == f]) - bf[f])
    inc = np.array(inc)
    print(f'{tag:12s} SWAP (0.07 x tau-col instead of 0.07 f24): {sw.mean():+.6f} folds {np.round(sw * 1e5).astype(int)} ({(sw > 0).sum()}/4) | '
          f'ADD (tau-col - f24): {inc.mean():+.6f} folds {np.round(inc * 1e5).astype(int)} ({(inc > 0).sum()}/4)')
