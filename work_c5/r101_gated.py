# R101 history-gated F24: cuI on empty-history users, shr20 on 1-4, f24 elsewhere. Increment over base + 0.07 f24 (offset form)
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
T = np.load('data/train.npz'); ev = T['r_ev'][ri]; hl = np.diff(T['h_off'])[ev]; fold = (ev.astype(np.int64) * 2654435761 % 2**32) % 4
b = np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel(); zb = norm.ppf((rankdata(b) - 0.5) / N)
L = lambda a: np.load(f'work_c5/r101/r101_{a}_b14_va.npy').astype(float)
f24, cuI, shr = L('f24'), L('cuI'), L('shr20')
gated = np.where(hl == 0, cuI, np.where(hl <= 4, shr, f24)); np.save('work_c5/r101/r101_gated_b14_va.npy', gated.astype(np.float32))
for nm, base in (('combo9', zb), ('combo9 + 0.07 f24', zb + 0.07 * f24)):
    bf = np.array([AUC(y[fold == f], base[fold == f]) for f in range(4)])
    for tag, x, rep in (('gated (as replacement of f24)', gated, True), ('gated - f24 (increment)', gated - f24, False)):
        if nm == 'combo9' and not rep: continue
        bb = zb if rep and nm != 'combo9' else base
        if rep and nm != 'combo9': bf2 = np.array([AUC(y[fold == f], zb[fold == f]) for f in range(4)])
        else: bf2 = bf
        d = np.array([AUC(y[fold == f], bb[fold == f] + 0.07 * x[fold == f]) - bf2[f] for f in range(4)])
        print(f'{nm:20s} {tag:32s} g 0.07: {d.mean():+.6f} folds {np.round(d * 1e5).astype(int)} ({(d > 0).sum()}/4)')
f_only = np.array([AUC(y[fold == f], zb[fold == f] + 0.07 * f24[fold == f]) - AUC(y[fold == f], zb[fold == f]) for f in range(4)])
print(f'reference f24 alone at g 0.07 over combo9: {f_only.mean():+.6f} folds {np.round(f_only * 1e5).astype(int)}')
