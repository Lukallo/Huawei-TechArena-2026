# R114 (magpie, from osprey's R113 scan): event-level SLATE-MATCH offset = mean over the slate of cos(user, item) in the signed-ALS
# (sALS16, clicks/skips < C4) frame, plus max and spread; the same value on the event's 10 rows. Partial corr with event has-click
# after residualising on f24 / R102 event means; offset ADD over combo9 + 0.07 f24 + 0.02 R102 (stand-in), cross-fit g.
import sys, numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
sys.path.insert(0, 'tools/loop')
from mg_c4_twin3_common import unit, user_sum
C4, NI, NU = 1737331200 + 4 * 86400, 50000, 54456
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
T = np.load('data/train.npz'); fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2**32) % 4
e_ts, eu = T['e_ts'], T['e_user'].astype(np.int64); o = np.argsort(T['r_ev'], kind='stable')
C = T['r_item'][o].reshape(-1, 10).astype(np.int64); Y = T['r_click'][o].reshape(-1, 10).astype(bool); pre = np.flatnonzero(e_ts < C4)
hu = np.repeat(eu, np.diff(T['h_off'])); ok = T['h_ts'] < C4
key = np.unique(np.r_[hu[ok] * NI + T['h_item'][ok], np.repeat(eu[pre], 10)[Y[pre].ravel()] * NI + C[pre][Y[pre]]])
vu, vi = T['r_user'][ri].astype(np.int64), T['r_item'][ri].astype(np.int64)
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
f24 = np.load('work_c5/r101/r101_f24_b14_va.npy').astype(float); r102 = np.load('work_c5/r102_bb_val_tau0.npy').astype(float)
base = zb + 0.07 * f24 + 0.02 * r102; hc = y.reshape(-1, 10).max(1); fm, rm = f24.reshape(-1, 10).mean(1), r102[::10]
def gate(x, gs=(-0.03, -0.02, -0.01, -0.005, 0.005, 0.01, 0.02, 0.03, 0.05)):
    bf = np.array([AUC(y[fold == f], base[fold == f]) for f in range(4)]); d = []
    for f in range(4):
        tr = fold != f; g = max((AUC(y[tr], base[tr] + g_ * x[tr]), g_) for g_ in gs)[1]; d.append(AUC(y[fold == f], base[fold == f] + g * x[fold == f]) - bf[f])
    return np.array(d)
for nm, path in (('sALS16', 'work_c5/real_sals16.npy'), ('sphfit K24', 'data/sphfit_c1737676800_k24_lw.npy')):
    V = unit(np.load(path).astype(np.float64)); U = unit(user_sum(key // NI, key % NI, V))
    c = (U[vu] * V[vi]).sum(1).reshape(-1, 10)
    for tag, ev in (('mean cos', c.mean(1)), ('max cos', c.max(1)), ('sd cos', c.std(1))):
        X = np.c_[np.ones(len(ev)), fm, rm]; res = ev - X @ np.linalg.lstsq(X, ev, rcond=None)[0]
        pc = np.corrcoef(res, hc - X @ np.linalg.lstsq(X, hc.astype(float), rcond=None)[0])[0, 1]
        x = np.repeat((ev - ev.mean()) / ev.std(), 10); d = gate(x)
        print(f'{nm:10s} {tag:8s} partial corr w/ has-click {pc:+.3f} | ADD {d.mean():+.6f} folds {np.round(d * 1e5).astype(int)} ({(d > 0).sum()}/4)')
