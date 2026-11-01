# Discoverer round 8: full val-AUC curve of the two production bag configs (no early stopping) on a 30% user subsample
# of pt2tsn24 (min_data scaled), to see what the fixed 1500 / 1200 rounds cost against the curve's optimum.
import numpy as np, time, lightgbm as lgb
t0 = time.time()
T = np.load('data/train.npz'); pre = 'data/spec/pt2tsn24_'
cols = open(pre + 'cols.txt').read().split('\n'); J = {c: i for i, c in enumerate(cols)}
Rtr = np.load(pre + 'Rtr.npy'); ytr = np.load(pre + 'ytr.npy'); Xm = np.load(pre + 'Xtr.npy', mmap_mode='r')
u = T['e_user'][T['r_ev'][Rtr]].astype(np.int64); FR = 0.3
sel = np.flatnonzero((u * 2654435761 % 1000003) % 1000 < FR * 1000); X = np.asarray(Xm[sel]); y = ytr[sel]
Xva = np.load(pre + 'Xva.npy'); yva = np.load(pre + 'yva.npy')
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
ds = lgb.Dataset(X, y, init_score=lg(X[:, J['postU_pclick']]), params={'feature_pre_filter': False}, free_raw_data=False)
dv = lgb.Dataset(Xva, yva, reference=ds, init_score=lg(Xva[:, J['postU_pclick']]))
for cf, n in ((dict(num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4, learning_rate=0.03), 1500),
              (dict(num_leaves=63, min_data_in_leaf=500, feature_fraction=0.5, learning_rate=0.02), 1200)):
    P = dict(objective='binary', bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, metric='auc', verbose=-1, num_threads=4, seed=1, **cf)
    P['min_data_in_leaf'] = int(P['min_data_in_leaf'] * FR); ev = {}
    lgb.train(P, ds, n, valid_sets=[dv], callbacks=[lgb.record_evaluation(ev)])
    c = np.array(ev['valid_0']['auc']); b = c.argmax()
    print(f'{cf} (min_data x{FR}): best {b+1} AUC {c[b]:.5f}; at ' + ' '.join(f'{k}:{c[k-1]:.5f}' for k in (100, 200, 300, 500, 800, 1000, n)) + f' [{time.time()-t0:.0f}s]', flush=True)
print('done')
