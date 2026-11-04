# CYCLE_FABLE5 pre-check 3: within-event SPREAD temperature by evidence (user pre-C4 clicks; slate item showings), stand-in
# base = combo9 + 0.07 f24 + 0.02 R102; arm = base + t_b * (zb - event mean), t_b per bucket picked on 3 folds, scored on the 4th.
import numpy as np, itertools, time
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
t0 = time.time()
T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY; NU, NI = 54456, 50000
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
T = np.load('data/train.npz'); T = {k: T[k] for k in T.files}
fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2**32) % 4
e_ts, eu = T['e_ts'], T['e_user'].astype(np.int64); o = np.argsort(T['r_ev'], kind='stable')
C = T['r_item'][o].reshape(-1, 10).astype(np.int64); Y = T['r_click'][o].reshape(-1, 10).astype(bool)
pre = np.flatnonzero(e_ts < C4); vev = T['r_ev'][ri][::10]; vu = eu[vev]
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
f24 = np.load('work_c5/r101/r101_f24_b14_va.npy').astype(float); r102 = np.load('work_c5/r102_bb_val_tau0.npy').astype(float)
base = zb + 0.07 * f24 + 0.02 * r102; zw = zb - np.repeat(zb.reshape(-1, 10).mean(1), 10)
# user evidence: pre-C4 clicks (in-window labels) + warm-up history clicks (dedup user-item-ts)
hu = np.repeat(eu, np.diff(T['h_off'])); hm = T['h_ts'] < C4
k = np.unique((hu[hm] * NI + T['h_item'][hm].astype(np.int64)) * (1 << 22) + (T['h_ts'][hm] - T0 + 30 * DAY) // 60); ncl = np.bincount(k // (NI * (1 << 22)), minlength=NU)
ub = np.digitize(ncl[vu], [1, 5, 15])            # 0: 0 clicks, 1: 1-4, 2: 5-14, 3: 15+
print('user click buckets (val events):', np.bincount(ub))
# slate item evidence: mean log showings < C4 of the 10 items, terciles
ni = np.bincount(C[pre].ravel(), minlength=NI).astype(float); vi = T['r_item'][ri].astype(np.int64).reshape(-1, 10)
sl = np.log1p(ni[vi]).mean(1); sb = np.digitize(sl, np.percentile(sl, [33.3, 66.7]))
bf = np.array([AUC(y[fold == f], base[fold == f]) for f in range(4)])
def run(bk, nb, label, grid=(-0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15)):
    B = np.repeat(bk, 10); d = []; picks = []
    for f in range(4):
        tr = fold != f; ts = []
        for b in range(nb):
            m = tr & (B == b); best = max((AUC(y[tr], base[tr] + np.where(B[tr] == b, g_, 0.0) * zw[tr]), g_) for g_ in grid)[1]; ts.append(best)
        t = np.array(ts)[B]; picks.append(ts); d.append(AUC(y[fold == f], (base + t * zw)[fold == f]) - bf[f])
    d = np.array(d); print(f'{label:48s} {d.mean():+.6f} folds {np.round(d*1e5).astype(int)} ({(d>0).sum()}/4) t per bucket (fold 0) {picks[0]}')
run(ub, 4, 'spread x user-click bucket (0/1-4/5-14/15+)')
run(sb, 3, 'spread x slate mean log-showings tercile')
# global spread temperature as a control (should be ~0 if the blend's within spread is already at optimum)
d = []
for f in range(4):
    tr = fold != f; g = max((AUC(y[tr], base[tr] + g_ * zw[tr]), g_) for g_ in (-0.1, -0.05, -0.02, 0.02, 0.05, 0.1))[1]; d.append(AUC(y[fold == f], (base + g * zw)[fold == f]) - bf[f])
d = np.array(d); print(f'{"global spread temperature (control)":48s} {d.mean():+.6f} folds {np.round(d*1e5).astype(int)} ({(d>0).sum()}/4)')
print(f'[{time.time()-t0:.0f}s] done')
