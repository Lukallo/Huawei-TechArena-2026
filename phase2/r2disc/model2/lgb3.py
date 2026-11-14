# Nonlinearity check: LightGBM listwise (rank_xendcg) vs clogit on held-out real slates. Temperature fitted on a 20 % user holdout of train.
import sys, hashlib, numpy as np, pandas as pd, lightgbm as lgb
from core2 import *
A = BASE + ITEM_NEW + INTER
RAWX = ['lnN', 'lndist', 'lgap', 'sbar_c', 'lnpool', 'since', 'nshow_raw', 'hlast', 'nclk_raw']
for Td in sys.argv[1:]:
    tr = pd.read_pickle(f'tr_T{Td}.pkl'); tr = tr[tr.lag == 0]; he = pd.read_pickle(f'he_T{Td}.pkl')
    hold = tr.user.map(lambda u: int(hashlib.md5(('h' + u).encode()).hexdigest(), 16) % 5 == 0).values
    a, b = tr[~hold], tr[hold]
    LEAK = {'g_ws', 'g_fe', 'never_x_fe', 'lgshow', 'fe_x_pool'}
    for name, feats in [('base-g', [f for f in BASE if f not in LEAK]), ('A-g', [f for f in A if f not in LEAK]), ('A+raw-g', [f for f in A + RAWX if f not in LEAK])]:
        m = clogit(tr[feats].values.astype(float), tr.y.values.astype(float), tr.eid.values) if all(f in tr for f in feats) else None
        ll0, top0 = ll_top1(utility(he[feats].values.astype(float), m), he.y.values, he.eid.values)
        for leaves, mcs in [(7, 100), (15, 50)]:
            best = None
            ga = a.groupby('eid', sort=False).size().values; gb = b.groupby('eid', sort=False).size().values
            ds = lgb.Dataset(a[feats].values, a.y.values, group=ga)
            for nt in [100, 300]:
                g = lgb.train(dict(objective='rank_xendcg', learning_rate=0.05, num_leaves=leaves, min_data_in_leaf=mcs, feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=1,
                                   lambda_l2=10, verbose=-1, num_threads=4, seed=1), ds, nt)
                sb = g.predict(b[feats].values)
                tb = max([0.3, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6], key=lambda t: ll_top1(sb * t, b.y.values, b.eid.values)[0].mean())
                llb = ll_top1(sb * tb, b.y.values, b.eid.values)[0].mean()
                ll, top = ll_top1(g.predict(he[feats].values) * tb, he.y.values, he.eid.values)
                # blend with clogit trained on a only
                print(f'T={Td} {name:6s} leaves={leaves} trees={nt} temp={tb}: holdout ll {llb:.4f} | TEST lgb ll {ll.mean():.4f} top1 {top.mean()*100:.2f}  vs clogit(all train) ll {ll0.mean():.4f} top1 {top0.mean()*100:.2f}', flush=True)
