# Calibration of the choice-model p on items that were on the slate ONLY because WE (round-1 lane A) offered them
# (rival frequency f_pool == 0 and item == our round-1 offer): the closest analogue of an off-slate pick.
import pandas as pd, numpy as np, sys
from score import decide
j = pd.read_pickle('../../labels_r1/joined.pkl').drop_duplicates('rowid').set_index('rowid')
for T in sys.argv[1:]:
    te = pd.read_pickle(f'te_T{T}.pkl'); meta = pd.read_pickle(f'meta_T{T}.pkl')
    for a in [0.7, 1.0, 1.5]:
        d = decide(te, meta['e_new'], alpha=a, ret_all=True)
        d['ours'] = d.rowid.map(j.ours_sf); d['io'] = d.item == d.ours
        for name, m in [('we-added (f=0, ours, past click)', d.io & (d.f_pool == 0) & (d.nclk > 0)),
                        ('we-added (f=0, ours, never clicked)', d.io & (d.f_pool == 0) & (d.nclk == 0)),
                        ('rival-offered past click f>.5', (d.f_pool > 0.5) & (d.nclk > 0) & ~d.io)]:
            x = d[m & (d.on_slate == 1)]
            x = x.assign(b=pd.qcut(x.p, 5, duplicates='drop'))
            g = x.groupby('b', observed=True).agg(p=('p', 'mean'), won=('y', 'mean'), n=('y', 'size'))
            print(T, a, name, 'n', len(x), 'mean p %.3f won %.3f' % (x.p.mean(), x.y.mean()), ' | ', ' '.join('%.2f/%.2f(%d)' % tuple(r) for r in g.values))
