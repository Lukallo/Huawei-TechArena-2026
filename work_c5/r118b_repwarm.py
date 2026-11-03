# R118b (magpie): row-level offset 'candidate repeats a WARM-UP click' (earliest-visible-click source in the event's own history),
# within-event demeaned so between-event order can't move, plus the in-window-repeat flag as a control. Screen over combo9 + 0.07 f24
# + 0.02 R102 (stand-in), cross-fit g.
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
T0 = 1737331200
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
T = np.load('data/train.npz'); fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2**32) % 4
ev = T['r_ev'][ri].reshape(-1, 10)[:, 0]; vi = T['r_item'][ri].astype(np.int64).reshape(-1, 10)
hoff, hitem, hts = T['h_off'], T['h_item'].astype(np.int64), T['h_ts']
rw = np.zeros((len(ev), 10)); rt = np.zeros((len(ev), 10))
for k, e in enumerate(ev):
    hi = hitem[hoff[e]:hoff[e + 1]]; ht = hts[hoff[e]:hoff[e + 1]]
    if not len(hi): continue
    for j in range(10):
        m = hi == vi[k, j]
        if m.any():
            if ht[m].max() < T0: rw[k, j] = 1
            else: rt[k, j] = 1
print(f'val rows: warm-up repeats {rw.mean():.4f} (CTR {y.reshape(-1, 10)[rw > 0].mean():.4f}), in-window repeats {rt.mean():.4f} (CTR {y.reshape(-1, 10)[rt > 0].mean():.4f})')
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
f24 = np.load('work_c5/r101/r101_f24_b14_va.npy').astype(float); r102 = np.load('work_c5/r102_bb_val_tau0.npy').astype(float)
base = zb + 0.07 * f24 + 0.02 * r102
def gate(x, gs=(-0.1, -0.05, -0.03, -0.01, 0.01, 0.03, 0.05, 0.1, 0.2)):
    bf = np.array([AUC(y[fold == f], base[fold == f]) for f in range(4)]); d = []; gg = []
    for f in range(4):
        tr = fold != f; g = max((AUC(y[tr], base[tr] + g_ * x[tr]), g_) for g_ in gs)[1]; gg.append(g); d.append(AUC(y[fold == f], base[fold == f] + g * x[fold == f]) - bf[f])
    return np.array(d), gg
for nm, f in (('warm-up repeat', rw), ('in-window repeat', rt), ('warm minus in-window', rw - rt)):
    x = (f - f.mean(1, keepdims=True)).ravel()
    d, gg = gate(x); print(f'{nm:22s} demeaned ADD {d.mean():+.6f} folds {np.round(d * 1e5).astype(int)} ({(d > 0).sum()}/4) g {gg}')
