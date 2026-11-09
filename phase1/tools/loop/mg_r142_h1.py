# R142 (magpie, Fable5 H1 check): add h * (event mean of the blend's own probit z) on the stand-in base; honest h per 3 folds.
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
T = np.load('data/train.npz'); fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2**32) % 4
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
f24 = np.load('work_c5/r101/r101_f24_b14_va.npy').astype(float); r102 = np.load('work_c5/r102_bb_val_tau0.npy').astype(float)
m = np.repeat(zb.reshape(-1, 10).mean(1), 10); M = m - m.mean()
GS = (-0.05, 0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2)
for nm, b in (('combo9', zb), ('combo9+f24+R102', zb + 0.07 * f24 + 0.02 * r102)):
    d, gg = [], []
    for f in range(4):
        tr = fold != f; h = max((AUC(y[tr], b[tr] + h_ * M[tr]), h_) for h_ in GS)[1]; gg.append(h)
        d.append(AUC(y[fold == f], b[fold == f] + h * M[fold == f]) - AUC(y[fold == f], b[fold == f]))
    d = np.array(d); print(f'{nm:16s} ADD h*M: {d.mean():+.7f} folds {np.round(d * 1e6).astype(int)} ({(d > 0).sum()}/4) h {gg}')
