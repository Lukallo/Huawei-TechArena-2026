# Discoverer round 8: does the final bag stop too early? fit_bag uses fixed rounds (1500 / 1200) tuned at VAL_DAY=4
# (3.16M rows) and scales them by only 1.1 for final (6.59M rows, 2.1x). Light proxy: the production config 0
# (31 leaves, min_data 1000 scaled, ff 0.4, lr 0.03) on a 15% and a 30% user subsample of pt2tsn24 (2x data), with the
# val AUC curve recorded; where is the optimum, and what does stopping at 1.1x the smaller sample's optimum cost?
import numpy as np, time, lightgbm as lgb
from sklearn.metrics import roc_auc_score as AUC
t0 = time.time()
T = np.load('data/train.npz'); r_ev = T['r_ev']; eu = T['e_user']
pre = 'data/spec/pt2tsn24_'
cols = open(pre + 'cols.txt').read().split('\n'); J = {c: i for i, c in enumerate(cols)}
Rtr = np.load(pre + 'Rtr.npy'); ytr = np.load(pre + 'ytr.npy'); Xm = np.load(pre + 'Xtr.npy', mmap_mode='r')
u = eu[r_ev[Rtr]].astype(np.int64); hsh = (u * 2654435761 % 1000003) % 1000
Xva = np.load(pre + 'Xva.npy'); yva = np.load(pre + 'yva.npy')
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
iva = lg(Xva[:, J['postU_pclick']])
curves = {}
for frac in (0.15, 0.30):
    sel = np.flatnonzero(hsh < frac * 1000); X = np.asarray(Xm[sel]); y = ytr[sel]
    P = dict(objective='binary', learning_rate=0.03, num_leaves=31, min_data_in_leaf=int(1000 * frac), feature_fraction=0.4,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, metric='auc', verbose=-1, num_threads=4, seed=1)
    ds = lgb.Dataset(X, y, init_score=lg(X[:, J['postU_pclick']]), params={'feature_pre_filter': False})
    dv = lgb.Dataset(Xva, yva, reference=ds, init_score=iva); ev = {}
    lgb.train(P, ds, 4000, valid_sets=[dv], callbacks=[lgb.record_evaluation(ev), lgb.early_stopping(400, verbose=False)])
    c = np.array(ev['valid_0']['auc']); curves[frac] = c; b = c.argmax()
    print(f'frac {frac}: rows {len(y):,}  best iter {b+1}  AUC {c[b]:.5f};  AUC at 0.5x/0.75x/1.25x/1.5x best: ' +
          ' '.join(f'{c[min(int(b*k), len(c)-1)]:.5f}' for k in (0.5, 0.75, 1.25, 1.5)) + f'  [{time.time()-t0:.0f}s]', flush=True)
    del X, ds, dv
b1 = curves[0.15].argmax() + 1; c2 = curves[0.30]; b2 = c2.argmax() + 1
print(f'2x data: optimum {b1} -> {b2} rounds (x{b2/b1:.2f}); stopping the 2x model at 1.1x the 1x optimum ({int(1.1*b1)}) costs '
      f'{c2[min(int(1.1*b1), len(c2)) - 1] - c2.max():+.5f}')
print('done', time.time() - t0)
