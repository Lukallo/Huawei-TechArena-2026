# R106 (magpie): per-event Jensen gap J_e = E_s[P_any] - P_any(u_bar) and log posterior variance of P_any (f24 samples, c 3.5);
# report corr with f24's event mean and R102 first (skip if >= 0.85); then event-level offset ADD over combo9 + 0.07 f24 + 0.02 R102,
# raw and residualised on both. Bar +0.000015, 4/4.
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
T = np.load('data/train.npz'); fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2**32) % 4
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
f24 = np.load('work_c5/r101/r101_f24_b14_va.npy').astype(float); r102 = np.load('work_c5/r102_bb_val_tau0.npy').astype(float)
base = zb + 0.07 * f24 + 0.02 * r102; fm = f24.reshape(-1, 10).mean(1); rm = r102[::10]
S = np.load('work_c5/r101/r106_evstats.npz'); J = S['pbar'] - S['plug']; LV = np.log(S['var'] + 1e-8)
std = lambda v: (v - v.mean()) / (v.std() + 1e-12)
def gate(x, gs=(-0.03, -0.02, -0.01, -0.005, 0.005, 0.01, 0.02, 0.03)):
    bf = np.array([AUC(y[fold == f], base[fold == f]) for f in range(4)]); d = []
    for f in range(4):
        tr = fold != f; g = max((AUC(y[tr], base[tr] + g_ * x[tr]), g_) for g_ in gs)[1]; d.append(AUC(y[fold == f], base[fold == f] + g * x[fold == f]) - bf[f])
    return np.array(d)
hc = y.reshape(-1, 10).max(1)
for nm, v in (('Jensen gap J_e', J), ('log Var_e(P_any)', LV)):
    c1, c2 = np.corrcoef(v, fm)[0, 1], np.corrcoef(v, rm)[0, 1]
    X = np.c_[np.ones(len(v)), fm, rm]; res = v - X @ np.linalg.lstsq(X, v, rcond=None)[0]
    print(f'{nm:18s} corr with f24 event mean {c1:+.3f}, with R102 {c2:+.3f}; event has-click AUC {AUC(hc, v):.4f} (resid {AUC(hc, res):.4f})')
    for tag, x in (('raw', v), ('resid on f24 mean + R102', res)):
        d = gate(np.repeat(std(x), 10)); print(f'   {tag:26s} ADD {d.mean():+.6f} folds {np.round(d * 1e5).astype(int)} ({(d > 0).sum()}/4)')
