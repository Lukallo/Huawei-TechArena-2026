# which event statistic of the blend carries the between-event re-balance best: mean / max / lse / sd / top2 gap (stand-in)
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); y = Z['y_va'].astype(int); N = len(y); ri = Z['va_rowidx']
T = np.load('data/train.npz'); fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2**32) % 4
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
f24 = np.load('work_c5/r101/r101_f24_b14_va.npy').astype(float); r102 = np.load('work_c5/r102_bb_val_tau0.npy').astype(float)
hc = y.reshape(-1, 10).max(1); E = zb.reshape(-1, 10); Es = np.sort(E, 1)
stats = {'mean': E.mean(1), 'max': E.max(1), 'lse': np.log(np.exp(E).sum(1)), 'sd': E.std(1), 'top2gap': Es[:, -1] - Es[:, -2], 'min': E.min(1)}
def cv(base, col, label, grid=(-0.2, -0.1, -0.05, -0.02, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3)):
    bf = np.array([AUC(y[fold == f], base[fold == f]) for f in range(4)]); d = []; gs = []
    for f in range(4):
        tr = fold != f; g = max((AUC(y[tr], base[tr] + g_ * col[tr]), g_) for g_ in grid)[1]; gs.append(g); d.append(AUC(y[fold == f], (base + g * col)[fold == f]) - bf[f])
    d = np.array(d); print(f'{label:44s} {d.mean():+.6f} folds {np.round(d*1e5).astype(int)} ({(d>0).sum()}/4) g {gs}')
for base, bn in ((zb, 'combo9 alone'), (zb + 0.07 * f24 + 0.02 * r102, 'combo9 + f24 + R102')):
    print(f'--- base {bn}')
    for k, v in stats.items():
        x = np.repeat((v - v.mean()) / v.std(), 10); cv(base, x, f'{k:8s} (event has-click AUC {AUC(hc, v):.4f})')
