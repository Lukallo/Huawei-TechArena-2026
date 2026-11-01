# Discoverer round 14, ideas 1/2/4/5 in one light frame (r8_wt.py frame: 30% users of the pt2tsn24 cache, backbone
# init logit(postU_pclick), one config, early stop on val). VAL_DAY=4, training cutoffs days 1-3.
#  cut123  : base (all cutoffs, TARGETS=all)
#  cut12   : drop the most recent cutoff (value of "more recent targets", idea 2)
#  cut3    : most recent cutoff only
#  w3x3    : cutoff 3 rows weighted x3
#  pseudo  : + the val rows themselves with soft labels from the full-data LGB (transductive self-training, idea 5)
#  xendcg  : rank_xendcg over random 500-event query groups (cross-event listwise objective, idea 4)
import numpy as np, time, lightgbm as lgb, os
from sklearn.metrics import roc_auc_score as AUC
t0 = time.time(); T0, DAY = 1737331200, 86400
T = np.load('data/train.npz'); r_ev = T['r_ev']; ets = T['e_ts']; eu = T['e_user']
pre = 'data/spec/pt2tsn24_'
cols = open(pre + 'cols.txt').read().split('\n'); J = {c: i for i, c in enumerate(cols)}
Rtr = np.load(pre + 'Rtr.npy'); ytr = np.load(pre + 'ytr.npy'); Xm = np.load(pre + 'Xtr.npy', mmap_mode='r')
ev = r_ev[Rtr]; u = eu[ev].astype(np.int64)
sel = np.flatnonzero((u * 2654435761 % 1000003) % 1000 < 300)
X = np.asarray(Xm[sel]); y = ytr[sel]; ev = ev[sel]
cut = np.round((ets[ev] - X[:, J['hrs_since_cut']] * 3600 - T0) / DAY).astype(np.int64)
print('rows by cutoff', np.bincount(cut), flush=True)
Xva = np.load(pre + 'Xva.npy'); yva = np.load(pre + 'yva.npy'); pfull = np.load(pre + 'pva_lgb.npy')
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
itr = lg(X[:, J['postU_pclick']]); iva = lg(Xva[:, J['postU_pclick']])
P = dict(objective='binary', learning_rate=0.05, num_leaves=31, min_data_in_leaf=300, feature_fraction=0.4,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, metric='auc', verbose=-1, num_threads=4, seed=0)
dv = lambda: lgb.Dataset(Xva, yva, init_score=iva)
res = {}
def run(nm, m=None, w=None, extra=None, params=P, group=None):
    Xa, ya, ia, wa = (X, y, itr, w) if m is None else (X[m], y[m], itr[m], None if w is None else w[m])
    if extra is not None:
        Xa = np.r_[Xa, extra[0]]; ya = np.r_[ya, extra[1]]; ia = np.r_[ia, extra[2]]
        wa = np.r_[np.ones(len(ya) - len(extra[1])) if wa is None else wa, extra[3]]
    ds = lgb.Dataset(Xa, ya, init_score=ia, weight=wa, group=group, params={'feature_pre_filter': False})
    vd = lgb.Dataset(Xva, yva, init_score=iva, reference=ds, group=None if group is None else np.full(len(yva) // 10, 10))
    b = lgb.train(params, ds, 2500, valid_sets=[vd], callbacks=[lgb.early_stopping(100, verbose=False)],
                  feval=None)
    p = b.predict(Xva, num_iteration=b.best_iteration, raw_score=True) + (iva if group is None else 0)
    res[nm] = p; print(f'  {nm:10s} val AUC {AUC(yva, p):.5f} at {b.best_iteration}  rows {len(ya):,} [{time.time()-t0:.0f}s]', flush=True)
run('cut123')
run('cut12', cut <= 2)
run('cut3', cut == 3)
run('w3x3', w=np.where(cut == 3, 3.0, 1.0))
# pseudo: val rows with soft labels from the full-data model (xentropy accepts [0,1] labels)
Px = dict(P, objective='cross_entropy')
run('pseudo', extra=(Xva, pfull.astype(np.float32), iva, np.ones(len(yva))), params=Px)
run('xent_ctl', params=Px)
# cross-event listwise: rows sorted by event already (events of 10 consecutive?)
evs = ev; assert (np.diff(evs.reshape(-1, 10), axis=1) == 0).all() if len(evs) % 10 == 0 else True
o = np.argsort(np.random.default_rng(0).permutation(len(np.unique(evs)))[np.searchsorted(np.unique(evs), evs)], kind='stable')
X, y, itr, ev = X[o], y[o], itr[o], ev[o]
ne = len(y) // 10; G = np.full(ne // 500, 5000); G[-1] += len(y) - G.sum()
Pr = dict(P, objective='rank_xendcg', metric='auc')
run('xendcg', group=G, params=Pr)
nE = len(yva) // 10; rng = np.random.default_rng(0); base = res['cut123']
for nm in res:
    if nm == 'cut123': continue
    ref = res['xent_ctl'] if nm == 'pseudo' else base
    d = []
    for _ in range(100):
        e = rng.integers(0, nE, nE); r = (e[:, None] * 10 + np.arange(10)).ravel()
        d.append(AUC(yva[r], res[nm][r]) - AUC(yva[r], ref[r]))
    print(f'  {nm:10s} vs {"xent_ctl" if nm=="pseudo" else "cut123"} {AUC(yva, res[nm]) - AUC(yva, ref):+.5f} [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]', flush=True)
print('done', time.time() - t0)
