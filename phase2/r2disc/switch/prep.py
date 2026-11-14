# builds per-candidate table with p, category, ours flag for T; saves d_T.pkl (small columns)
import sys, numpy as np, pandas as pd
from score import decide, shipped
B='./'
j = pd.read_pickle('../../labels_r1/joined.pkl').drop_duplicates('rowid').set_index('rowid')
for T in sys.argv[1:]:
    te = pd.read_pickle(B+f'te_T{T}.pkl'); meta = pd.read_pickle(B+f'meta_T{T}.pkl')
    d = decide(te, meta['e_new'], ret_all=True)
    d['io'] = d.item.values == d.rowid.map(j.ours_sf).values
    nshow_never = d.never.values == 1
    d['cat'] = np.where(d.nclk > 0, 'past', np.where(nshow_never, 'never', 'shown'))
    d['warm'] = d.groupby('rowid').nclk.transform('max').values > 0
    d['nmax'] = d.groupby('rowid').nclk.transform('max').values
    keep = ['rowid','user','ts','item','y','on_slate','nclk','last_clk','sbar','hit','cons','f_pool','p','v','io','cat','warm','nmax','half','lnonclk','margin0','is_top','relmax','share','c5','is_last','lage']
    d[keep].to_pickle(f'd_T{T}.pkl')
    print(T, len(d), d.rowid.nunique(), 'warm rows', d[d.warm].rowid.nunique(), 'cold rows', d[~d.warm].rowid.nunique())
    print(d.groupby('cat').agg(n=('y','size'), on=('on_slate','mean'), f=('f_pool','mean'), p=('p','mean')))
