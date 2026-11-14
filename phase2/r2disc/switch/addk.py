import sys, numpy as np, pandas as pd
pd.set_option('display.width', 250)
for T in sys.argv[1:]:
    d = pd.read_pickle(f'base/d_T{T}.pkl'); d = d[d.warm]
    rk = d.drop_duplicates('rowid').set_index('rowid'); k = rk.groupby('user').ts.rank(method='first').clip(upper=6)
    x = d[(d.on_slate == 1) & d.io & (d.f_pool == 0) & (d.cat == 'past')].copy(); x['k'] = x.rowid.map(k)
    # j = how many earlier test rows of this user had the same item added by us
    x['j'] = x.groupby(['user', 'item']).ts.rank(method='first').clip(upper=6)
    for by in ['k', 'j']:
        g = x.groupby(by).agg(n=('y', 'size'), p=('p', 'mean'), won=('y', 'mean')); g['c'] = g.won / g.p
        print(f'T{T} items ADDED by us (past click, rivals never offered), by {by}:'); print(g.round(3).T.to_string())
