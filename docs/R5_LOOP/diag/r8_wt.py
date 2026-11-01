# Discoverer round 8, angle 1/4: TARGETS=all makes the GBDT's training rows unlike the target rows (extra in-session
# events of heavy users: h_since_last_h adv-AUC 0.75-0.81, h_len 16-17 vs 13.2). Light test on a 30% user subsample of
# the pt2tsn24 cache (no exposure columns), backbone init = logit(postU_pclick), one bag config, early stop on val:
# uniform weights vs down-weighted non-first rows vs importance weights matching the target's (h_len x delay x
# h_since_last) mix. Same subsample for every arm.
import numpy as np, time, lightgbm as lgb, os
from sklearn.metrics import roc_auc_score as AUC
t0 = time.time(); T0, DAY = 1737331200, 86400
T = np.load('data/train.npz'); r_ev = T['r_ev']; ets = T['e_ts']; eu = T['e_user']
pre = 'data/spec/pt2tsn24_'
cols = open(pre + 'cols.txt').read().split('\n'); J = {c: i for i, c in enumerate(cols)}
Rtr = np.load(pre + 'Rtr.npy'); ytr = np.load(pre + 'ytr.npy'); Xm = np.load(pre + 'Xtr.npy', mmap_mode='r')
ev = r_ev[Rtr]; u = eu[ev].astype(np.int64)
FRAC = float(os.environ.get('FRAC', 0.3))
sel = np.flatnonzero((u * 2654435761 % 1000003) % 1000 < FRAC * 1000)
X = np.asarray(Xm[sel]); y = ytr[sel]; ev = ev[sel]; u = u[sel]
cut = np.round((ets[ev] - X[:, J['hrs_since_cut']] * 3600 - T0) / DAY).astype(np.int64)
# first event per (user, cutoff)
key = u.astype(np.int64) * 10 + cut; o = np.lexsort((ets[ev], key)); first = np.zeros(len(key), bool)
ko = key[o]; st = np.r_[True, ko[1:] != ko[:-1]]; fe = ev[o][st]; kf = ko[st]
first = ev == fe[np.searchsorted(kf, key)]
print(f'train rows {len(y):,} ({FRAC:.0%} users); first-event rows {first.mean():.3f}; ctr first {y[first].mean():.4f} other {y[~first].mean():.4f}  [{time.time()-t0:.0f}s]', flush=True)
Xva = np.load(pre + 'Xva.npy'); yva = np.load(pre + 'yva.npy')
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
itr = lg(X[:, J['postU_pclick']]); iva = lg(Xva[:, J['postU_pclick']])
def cell(Z):
    hl = np.digitize(Z[:, J['h_len']], [1, 5, 10, 20]); dl = np.digitize(Z[:, J['hrs_since_cut']], [12, 24, 48])
    hs = np.digitize(Z[:, J['h_since_last_h']], [1, 6, 24, 72, 9999]); return (hl * 4 + dl) * 6 + hs
ctr_, cva = cell(X), cell(Xva)
ptr = np.bincount(ctr_, minlength=180) / len(ctr_); pva = np.bincount(cva, minlength=180) / len(cva)
w_imp = (pva / np.maximum(ptr, 1e-9))[ctr_]; w_imp = np.clip(w_imp, 0, 10)
print('importance weights: ESS frac %.3f, max %.2f' % (w_imp.sum() ** 2 / (w_imp ** 2).sum() / len(w_imp), w_imp.max()), flush=True)
hlva = Xva[:, J['h_len']]; dva = Xva[:, J['hrs_since_cut']]
P = dict(objective='binary', learning_rate=0.05, num_leaves=31, min_data_in_leaf=300, feature_fraction=0.4,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, metric='auc', verbose=-1, num_threads=4, seed=0)
ds = lgb.Dataset(X, y, init_score=itr, free_raw_data=False, params={'feature_pre_filter': False}); ds.construct()
dv = lgb.Dataset(Xva, yva, reference=ds, init_score=iva); dv.construct()
arms = {'uniform': None, 'nonfirst x0.5': np.where(first, 1, 0.5), 'nonfirst x0.2': np.where(first, 1, 0.2),
        'first only': first.astype(float), 'importance (h_len x delay x since_last)': w_imp}
res = {}
for nm, w in arms.items():
    ds.set_weight(w)
    b = lgb.train(P, ds, 2500, valid_sets=[dv], callbacks=[lgb.early_stopping(100, verbose=False)])
    p = b.predict(Xva, num_iteration=b.best_iteration, raw_score=True) + iva; res[nm] = p
    s = f'  {nm:42s} val AUC {AUC(yva, p):.5f} at {b.best_iteration}'
    for lab, m in (('hl1-4', (hlva >= 1) & (hlva < 5)), ('hl20', hlva >= 20), ('d48+', dva >= 48)):
        s += f'  {lab} {AUC(yva[m], p[m]):.4f}'
    print(s + f'  [{time.time()-t0:.0f}s]', flush=True)
# paired event bootstrap of each arm vs uniform
nE = len(yva) // 10; rng = np.random.default_rng(0); base = res['uniform']
for nm in list(arms)[1:]:
    d = []
    for _ in range(100):
        e = rng.integers(0, nE, nE); r = (e[:, None] * 10 + np.arange(10)).ravel()
        d.append(AUC(yva[r], res[nm][r]) - AUC(yva[r], base[r]))
    print(f'  {nm:42s} vs uniform {AUC(yva, res[nm]) - AUC(yva, base):+.5f} [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]', flush=True)
print('done', time.time() - t0)
