# Discoverer round 9 (audit): GBDT hyperparameters other than the round count, under the backbone init, on the
# r8 frame (pt2tsn24 cache, 30% user subsample, min_data scaled x0.3, full VAL_DAY=4 rows). Each arm is a one-knob
# change from bag config A (31 leaves, lr 0.03, ff 0.4, min_data 1000, l2 10); val AUC at the curve's best round.
import os, sys, time
import numpy as np, lightgbm as lgb
t0 = time.time()
T = np.load('data/train.npz'); pre = 'data/spec/pt2tsn24_'
cols = open(pre + 'cols.txt').read().split('\n'); J = {c: i for i, c in enumerate(cols)}
Rtr = np.load(pre + 'Rtr.npy'); ytr = np.load(pre + 'ytr.npy'); Xm = np.load(pre + 'Xtr.npy', mmap_mode='r')
u = T['e_user'][T['r_ev'][Rtr]].astype(np.int64); FR = 0.3
sel = np.flatnonzero((u * 2654435761 % 1000003) % 1000 < FR * 1000); X = np.asarray(Xm[sel]); y = ytr[sel]
Xva = np.load(pre + 'Xva.npy'); yva = np.load(pre + 'yva.npy')
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
b_tr = lg(X[:, J['postU_pclick']]); b_va = lg(Xva[:, J['postU_pclick']])
BASE = dict(num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4, learning_rate=0.03, lambda_l2=10)
ARMS = {
    'base': {}, 'leaves7': dict(num_leaves=7), 'leaves15': dict(num_leaves=15), 'leaves127': dict(num_leaves=127, min_data_in_leaf=200),
    'md3000': dict(min_data_in_leaf=3000), 'md200': dict(min_data_in_leaf=200), 'ff0.2': dict(feature_fraction=0.2),
    'ff0.7': dict(feature_fraction=0.7), 'l2_100': dict(lambda_l2=100), 'l2_0': dict(lambda_l2=0), 'lr0.01': dict(learning_rate=0.01),
    'init0.8': dict(_scale=0.8), 'init1.2': dict(_scale=1.2), 'init0.6': dict(_scale=0.6), 'noinit': dict(_scale=0.0),
    'xtrees': dict(extra_trees=True), 'bag1.0': dict(bagging_fraction=1.0, bagging_freq=0), 'seed2': dict(seed=2),
    'path_smooth': dict(path_smooth=50), 'maxbin63': dict(max_bin=63),
}
run = sys.argv[1].split(',') if len(sys.argv) > 1 else list(ARMS)
dsc = {}
for nm in run:
    a = dict(ARMS[nm]); s = a.pop('_scale', 1.0); mb = a.get('max_bin', 255)
    key = (s, mb)
    if key not in dsc:
        dsc.clear()
        ds = lgb.Dataset(X, y, init_score=s * b_tr if s else None, params={'feature_pre_filter': False, 'max_bin': mb}, free_raw_data=False)
        dv = lgb.Dataset(Xva, yva, reference=ds, init_score=s * b_va if s else None)
        dsc[key] = (ds, dv)
    ds, dv = dsc[key]
    P = dict(objective='binary', bagging_fraction=0.8, bagging_freq=1, metric='auc', verbose=-1, num_threads=4, seed=1, **BASE)
    P.update(a); P['min_data_in_leaf'] = int(P['min_data_in_leaf'] * FR); ev = {}
    nmax = 3000 if (P['learning_rate'] < 0.02 or not s) else 1200
    lgb.train(P, ds, nmax, valid_sets=[dv], callbacks=[lgb.record_evaluation(ev), lgb.early_stopping(200, verbose=False)])
    c = np.array(ev['valid_0']['auc']); b = c.argmax()
    print(f'{nm:12s} best {b+1:5d} AUC {c[b]:.5f}  (@0.5x {c[max(b//2,0)]:.5f} @2x {c[min(2*b+1, len(c)-1)]:.5f}) [{time.time()-t0:.0f}s]', flush=True)
print('done')
