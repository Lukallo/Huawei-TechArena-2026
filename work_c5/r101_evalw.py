# R101 eval-delay reweighting (Marsellus 22:01): weight each val event by f_eval(delay bin) / f_val(delay bin), bins at the eval
# delay quantiles 8 / 15.4 / 31.5 / 68.8 / 120.9 h (+ >= 120.9), clipped [0.3, 3]; report ESS_w/N; weighted swap gain of each
# c4.5 tau column (combo9 + 0.07 col vs combo9 + 0.07 f24) with fold SE; adopt tau_w only if ESS_w/N >= 0.6, tau_w in [24, 96] h
# and it beats tau 48 by >= 0.5 SE.
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, rankdata
Z = np.load('C:/Users/luka/magpie_pool/pool_r6_rg.npz'); ri = Z['va_rowidx']; y = Z['y_va'].astype(int); N = len(y)
T = np.load('data/train.npz'); E = np.load('data/eval.npz'); C4, C7 = 1737331200 + 4 * 86400, 1737331200 + 7 * 86400
def last_before(cut):
    m = T['e_ts'] < cut; l = np.full(54456, -1, np.int64); np.maximum.at(l, T['e_user'][m].astype(np.int64), T['e_ts'][m]); return l
ev = T['r_ev'][ri][::10]; uv = T['e_user'][ev].astype(np.int64); lv = last_before(C4)
dv = np.where(lv[uv] >= 0, (T['e_ts'][ev] - lv[uv]) / 3600., 1e4)
le = last_before(C7); ue = E['e_user'].astype(np.int64); de = np.where(le[ue] >= 0, (E['e_ts'] - le[ue]) / 3600., 1e4)
edges = [8, 15.4, 31.5, 68.8, 120.9]; bv = np.digitize(dv, edges); be = np.digitize(de, edges)
fv = np.bincount(bv, minlength=6) / len(bv); fe = np.bincount(be, minlength=6) / len(be)
w_ev = np.clip(fe[bv] / fv[bv], 0.3, 3.0); ess = w_ev.sum() ** 2 / (w_ev ** 2).sum() / len(w_ev)
print('delay bins (h):', ['<8', '8-15', '15-31', '31-69', '69-121', '>=121'])
print('val  share', np.round(fv, 3)); print('eval share', np.round(fe, 3)); print('weights   ', np.round(np.clip(fe / fv, 0.3, 3), 3), f'| ESS_w/N {ess:.3f}')
w = np.repeat(w_ev, 10); fold = (T['r_ev'][ri].astype(np.int64) * 2654435761 % 2**32) % 4
zb = norm.ppf((rankdata(np.load('audit_dl/combo9/x/combo9_va.npy').astype(float).ravel()) - 0.5) / N)
f24 = np.load('work_c5/r101/r101_f24_b14_va.npy').astype(float); ref = zb + 0.07 * f24
res = {}
for t in (24, 48, 96, 240):
    x = np.load(f'work_c5/r101/r101_f24_b14_c4.5_tau{t}_va.npy').astype(float); new = zb + 0.07 * x
    for nm, sw in (('unweighted', None), ('eval-weighted', w)):
        d = np.array([AUC(y[fold == f], new[fold == f], sample_weight=None if sw is None else sw[fold == f]) -
                      AUC(y[fold == f], ref[fold == f], sample_weight=None if sw is None else sw[fold == f]) for f in range(4)])
        res[(t, nm)] = d
        print(f'tau {t:3d} {nm:13s} swap {d.mean():+.6f} (fold SE {d.std(ddof=1) / 2:.6f}) folds {np.round(d * 1e5).astype(int)}')
for nm in ('unweighted', 'eval-weighted'):
    best = max((res[(t, nm)].mean(), t) for t in (24, 48, 96, 240))[1]
    diff = res[(best, nm)] - res[(48, nm)]; se = diff.std(ddof=1) / 2
    print(f'{nm}: best tau {best}; vs tau 48 {diff.mean():+.6f} (SE {se:.6f})')
