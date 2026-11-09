# R147 grid (magpie): WANY x BUA f24 variants, SWAP for f24 on the stand-in; select g AND arm on folds {0,1}, confirm on {2,3}.
import numpy as np, os
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
D = 'work_c5/r101/'; Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
T = np.load('data/train.npz'); fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2**32) % 4
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
b0 = zb + 0.02 * np.load('work_c5/r102_bb_val_tau0.npy').astype(float); f1 = np.load(D + 'r101_f24_b14_va.npy').astype(float)
GS = (0.06, 0.07, 0.08, 0.09, 0.1, 0.11, 0.12); S = np.isin(fold, (0, 1)); Cf = ~S
def pick(c): return max((AUC(y[S], b0[S] + g * c[S]), g) for g in GS)
ref_s, gr = pick(f1); ref_c = AUC(y[Cf], b0[Cf] + gr * f1[Cf])
rows = []
for w in ('1', '0.5', '0'):
    for a in ('0.3', '0.4', '0.5'):
        nm = 'r101_f24_b14' + ('' if w == '1' else f'_wany{w}') + f'_bua{a}_va.npy'
        if not os.path.exists(D + nm): continue
        c = np.load(D + nm).astype(float); s_, g = pick(c); cc = AUC(y[Cf], b0[Cf] + g * c[Cf]); rows.append((s_ - ref_s, cc - ref_c, w, a, g))
for r in sorted(rows, reverse=True): print(f'WANY {r[2]:3s} BUA {r[3]}: select {r[0]:+.7f} | confirm {r[1]:+.7f} | g {r[4]}')
