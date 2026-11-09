# R146b: per-user beta F24 swap, grid + controls: (i) after the R142 H1 term h*M on the base, (ii) between/within split of the gain
# (WITHIN = demeaned part of the new column swapped in; MEAN = event-mean part), (iii) user-evidence terciles.
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
D = 'work_c5/r101/'; Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
T = np.load('data/train.npz'); fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2**32) % 4
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
r102 = np.load('work_c5/r102_bb_val_tau0.npy').astype(float); m = np.repeat(zb.reshape(-1, 10).mean(1), 10); M = m - m.mean()
b0 = zb + 0.02 * r102; bH = b0 + 0.09 * M
em = lambda x: np.repeat(x.reshape(-1, 10).mean(1), 10)
f1 = np.load(D + 'r101_f24_b14_va.npy').astype(float); GS = (0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.11, 0.12, 0.14)
def honest(base, c):
    r = []
    for f in range(4):
        tr = fold != f; g = max((AUC(y[tr], base[tr] + g_ * c[tr]), g_) for g_ in GS)[1]; r.append(AUC(y[fold == f], base[fold == f] + g * c[fold == f]))
    return np.array(r)
ref0, refH = honest(b0, f1), honest(bH, f1)
for a in ('0.1', '0.2', '0.3', '0.45', '0.6'):
    c = np.load(D + f'r101_f24_b14_bua{a}_va.npy').astype(float)
    d0 = honest(b0, c) - ref0; dH = honest(bH, c) - refH
    cw = f1 - em(f1) + em(c); cm = em(f1) + (c - em(c))          # mean-only swap / within-only swap (keeping the other part of f1)
    dM = honest(b0, cw) - ref0; dW = honest(b0, cm) - ref0
    print(f'BUA {a:4s} SWAP {d0.mean():+.7f} ({(d0 > 0).sum()}/4) | after H1 h*M {dH.mean():+.7f} {np.round(dH * 1e6).astype(int)} ({(dH > 0).sum()}/4) | event-mean part only {dM.mean():+.7f} | within part only {dW.mean():+.7f}')
