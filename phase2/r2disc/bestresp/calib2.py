# winner's-curse check: model picks (argmax) that are NOT rival-offered (f_pool<=0.5) but coincide with our round-1 offer
# (so they are on the real slate only because we added them) -> exact outcome for an "added" argmax pick.
import pandas as pd, numpy as np, sys
from score import decide, shipped, compare
j = pd.read_pickle('../../labels_r1/joined.pkl').drop_duplicates('rowid').set_index('rowid')
for T in sys.argv[1:]:
    te = pd.read_pickle(f'te_T{T}.pkl'); meta = pd.read_pickle(f'meta_T{T}.pkl')
    sh = shipped(decide(te, meta['e_new'], ret_all=True))
    sh['ours'] = sh.index.map(j.ours_sf); sh['io'] = sh.item == sh.ours
    for a in [0.7, 1.0]:
        for dl in [0.0, 0.1]:
            pk = decide(te, meta['e_new'], alpha=a, cand='past', delta=dl)
            pk['ours'] = pk.index.map(j.ours_sf); pk['io'] = pk.item == pk.ours
            for nm, x in [('model', pk), ('shipped', sh)]:
                add = x[(x.f_pool <= 0.5) & x.io]; off = x[x.on_slate == 0]
                print(T, a, dl, nm, 'added-by-us picks n %d p %.3f won %.3f' % (len(add), add.p.mean(), add.y.mean()),
                      '| truly off-slate n %d mean p %.3f' % (len(off), off.p.mean()) if nm == 'model' else '')
