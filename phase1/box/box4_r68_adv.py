#!/usr/bin/env python3
"""box4 R68: ADVERSARIAL VALIDATION twin vs real at event level (Marsellus 14:56). Run in box4's twin worktree (../box4_r23).
Each side = a pipeline-format dir (train.npz) + its OWN K14 lsphfit at C4 (same recipe on both). Events with e_ts < C4 (both sides
share e_user / e_ts by construction, so time / user identity features are excluded; the generator controls slates, clicks, histories).
Per event features (each side computed from its own data only):
  slate     n_rep (candidates in the event's own history), cand popularity pct (impressions < C4 on that side) mean/min/max/sd,
            cand CTR mean, cand age (hours since the item's first impression on that side) mean, pairwise cos mean/max (own sphfit),
            n distinct k-means-20 clusters
  outcome   n clicks, no-click, first clicked slot index, clicked cand's popularity / cos-to-user / CTR rank within the slate,
            clicked repeat flag, clicked item CTR and age
  user      history length, log gap to the user's previous event, user CTR (< C4), history coherence (mean pairwise cos of the
            history items), history mean popularity pct, history span (days), cand cos-to-user mean/max/sd (user = mean history vec)
LightGBM 4-fold (stratified), label real = 1 / twin = 0: AUC, top features by gain, per-feature twin vs real quantiles, and the
AUC with each top feature group dropped.
  REAL=data TWIN=work_c4/twin4osp python box/box4_r68_adv.py
"""
import os
import time

import lightgbm as lgb
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
unit = lambda X: X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-12)
C4, NI = 1737676800, 50000


def feats(d, vf):
    T = np.load(f'{d}/train.npz'); V = unit(np.load(vf).astype(np.float64))
    o = np.argsort(T['r_ev'], kind='stable'); C = T['r_item'][o].reshape(-1, 10).astype(np.int64)
    Y = T['r_click'][o].reshape(-1, 10).astype(bool); eu = T['e_user'].astype(np.int64); ets = T['e_ts'].astype(np.int64)
    ho, hi, hts = T['h_off'], T['h_item'].astype(np.int64), T['h_ts']
    pre = np.flatnonzero(ets < C4); Cp, Yp = C[pre], Y[pre]
    imp = np.bincount(Cp.ravel(), minlength=NI).astype(float); clk = np.bincount(Cp[Yp], minlength=NI).astype(float)
    ctr = (clk + 1) / (imp + 16); pop = np.argsort(np.argsort(imp)) / NI
    first = np.full(NI, np.inf); np.minimum.at(first, Cp.ravel(), np.repeat(ets[pre], 10).astype(float))
    age = (np.repeat(ets[pre], 10).reshape(-1, 10) - first[Cp]) / 3600.0
    lab = KMeans(20, n_init=2, random_state=0).fit(V[np.argsort(-imp)[:8000]]).predict(V)
    F = {}
    hl = np.diff(ho)[pre]; hev = np.repeat(np.arange(len(ets)), np.diff(ho))
    hk = np.unique(hev.astype(np.int64) * NI + hi); rep = np.isin(pre[:, None] * NI + Cp, hk)
    F['n_rep'] = rep.sum(1); pc = pop[Cp]
    F['pop_mean'], F['pop_min'], F['pop_max'], F['pop_sd'] = pc.mean(1), pc.min(1), pc.max(1), pc.std(1)
    F['ctr_mean'] = ctr[Cp].mean(1); F['age_mean'] = np.log1p(np.maximum(age, 0)).mean(1)
    Vc = V[Cp]; G = np.einsum('nkd,njd->nkj', Vc, Vc); iu = np.triu_indices(10, 1)
    F['pair_cos_mean'] = G[:, iu[0], iu[1]].mean(1); F['pair_cos_max'] = G[:, iu[0], iu[1]].max(1)
    L = lab[Cp]; F['n_clusters'] = np.array([len(np.unique(r)) for r in L])
    nc = Yp.sum(1); F['n_click'] = nc; F['no_click'] = (nc == 0).astype(float)
    fs = np.where(nc > 0, Yp.argmax(1), -1); F['click_slot'] = fs
    # user vector = mean of the event's own history items (history is before the event by construction)
    Hs = np.zeros((len(ets), 8)); np.add.at(Hs, hev, V[hi]); nh = np.diff(ho).astype(float)
    hsq = (Hs ** 2).sum(1); F['hist_coh'] = np.where(nh[pre] > 1, (hsq[pre] - nh[pre]) / np.maximum(nh[pre] * (nh[pre] - 1), 1), np.nan)
    U = unit(Hs[pre]); cu = np.einsum('nd,nkd->nk', U, Vc); cu[nh[pre] == 0] = np.nan
    F['cu_mean'], F['cu_max'], F['cu_sd'] = np.nanmean(cu, 1), np.nanmax(np.nan_to_num(cu, nan=-9), 1), np.nanstd(cu, 1)
    F['cu_max'][nh[pre] == 0] = np.nan
    def rank_in(x):  # rank (0 = highest) of the first clicked candidate within its slate; nan when no click
        r = (-x).argsort(1).argsort(1); out = np.full(len(x), np.nan); m = fs >= 0; out[m] = r[m, fs[m]]; return out
    F['clk_pop_rank'] = rank_in(pc); F['clk_cu_rank'] = rank_in(np.nan_to_num(cu, nan=0)); F['clk_ctr_rank'] = rank_in(ctr[Cp])
    m = fs >= 0; ci = np.where(m, Cp[np.arange(len(pre)), np.maximum(fs, 0)], 0)
    F['clk_rep'] = np.where(m, rep[np.arange(len(pre)), np.maximum(fs, 0)], np.nan)
    F['clk_ctr'] = np.where(m, ctr[ci], np.nan); F['clk_age'] = np.where(m, np.log1p(np.maximum(age[np.arange(len(pre)), np.maximum(fs, 0)], 0)), np.nan)
    F['hist_len'] = hl
    hp = np.zeros(len(ets)); np.add.at(hp, hev, pop[hi]); F['hist_pop_mean'] = np.where(nh[pre] > 0, hp[pre] / np.maximum(nh[pre], 1), np.nan)
    tmin = np.full(len(ets), np.inf); tmax = np.full(len(ets), -np.inf); np.minimum.at(tmin, hev, hts.astype(float)); np.maximum.at(tmax, hev, hts.astype(float))
    F['hist_span_d'] = np.where(nh[pre] > 1, (tmax[pre] - tmin[pre]) / 86400, np.nan)
    ou = np.lexsort((ets[pre], eu[pre])); gap = np.full(len(pre), np.nan); s_u = eu[pre][ou]; s_t = ets[pre][ou].astype(float)
    same = np.r_[False, s_u[1:] == s_u[:-1]]; g = np.r_[np.nan, np.diff(s_t)]; gap[ou] = np.where(same, np.log1p(g / 3600), np.nan); F['gap_prev_h'] = gap
    ue = np.bincount(eu[pre], minlength=eu.max() + 1).astype(float); uc = np.bincount(eu[pre], weights=nc > 0, minlength=eu.max() + 1)
    F['user_ctr'] = (uc / np.maximum(ue, 1))[eu[pre]]
    names = list(F); X = np.column_stack([np.asarray(F[k], np.float64) for k in names]).astype(np.float32)
    log(f'{d}: events < C4 {len(pre):,}, has-click {(nc > 0).mean():.4f}, n_rep mean {F["n_rep"].mean():.3f}, sphfit {vf}')
    return X, names


Xr, names = feats(os.environ.get('REAL', 'data'), os.environ['REAL_V'])
Xt, _ = feats(os.environ['TWIN'], os.environ['TWIN_V'])
X = np.vstack([Xr, Xt]); y = np.r_[np.ones(len(Xr)), np.zeros(len(Xt))]
P = dict(objective='binary', learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
         bagging_freq=1, verbose=-1, num_threads=int(os.environ.get('NT', 32)), seed=0)


def cv(cols):
    p = np.zeros(len(y)); gain = np.zeros(len(cols))
    for tr, te in StratifiedKFold(4, shuffle=True, random_state=0).split(X, y):
        m = lgb.train(P, lgb.Dataset(X[tr][:, cols], y[tr]), 300); p[te] = m.predict(X[te][:, cols]); gain += m.feature_importance('gain')
    return roc_auc_score(y, p), gain


allc = list(range(len(names))); auc, gain = cv(allc)
log(f'ADV AUC (real vs twin, all {len(names)} features, 4-fold): {auc:.4f}')
top = np.argsort(-gain)[:12]
print('\nfeature            gain%   real q10 / q50 / q90 / mean          twin q10 / q50 / q90 / mean        single-feature AUC')
for j in top:
    a, b = Xr[:, j], Xt[:, j]; fa, fb = a[np.isfinite(a)], b[np.isfinite(b)]
    m_ = np.isfinite(X[:, j]); sa = roc_auc_score(y[m_], X[m_, j]); sa = max(sa, 1 - sa)
    q = lambda v: ' / '.join(f'{x:.3f}' for x in (*np.quantile(v, [.1, .5, .9]), v.mean()))
    print(f'{names[j]:18s} {100 * gain[j] / gain.sum():5.1f}   {q(fa):34s}  {q(fb):34s}  {sa:.4f}')
print('\nAUC with each of the top 6 features dropped:')
for j in top[:6]:
    a2, _ = cv([c for c in allc if c != j]); print(f'  - {names[j]:18s} {a2:.4f} (d {a2 - auc:+.4f})')
log('R68 done')
