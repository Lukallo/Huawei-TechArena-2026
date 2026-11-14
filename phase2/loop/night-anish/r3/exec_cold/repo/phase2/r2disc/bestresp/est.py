# Calibrated estimate: on-slate picks exact; off-slate picks valued c * p where c = won/p on the model's argmax picks that
# were on the real slate ONLY because our round-1 offer coincided (rival freq <= .5) -- the measured "added item" value.
import pandas as pd, numpy as np, sys
from score import decide, shipped
rng = np.random.default_rng(11)
j = pd.read_pickle('../../labels_r1/joined.pkl').drop_duplicates('rowid').set_index('rowid')
out = []
for T in sys.argv[1:]:
    te = pd.read_pickle(f'te_T{T}.pkl'); meta = pd.read_pickle(f'meta_T{T}.pkl')
    sh = shipped(decide(te, meta['e_new'], ret_all=True))
    pols = {'shipped': sh}
    for a in [1.0]:
        for c in ['past', 'all']:
            for dl in [0.0, 0.1, 0.15, 0.2, 0.3]:
                pols[f'model a{a} {c} d{dl}'] = decide(te, meta['e_new'], alpha=a, cand=c, delta=dl)
    for k, x in pols.items():
        x = x.copy(); x['io'] = x.item == x.index.map(j.ours_sf)
        add = x[(x.f_pool <= 0.5) & x.io & (x.nclk > 0)]
        cfac = add.y.sum() / add.p.sum()
        x['est'] = np.where(x.on_slate == 1, x.y, cfac * x.p)
        pols[k] = x.assign(cfac=cfac)
    b = pols['shipped']
    for k, x in pols.items():
        jj = x[['user', 'est', 'y', 'on_slate', 'item', 'half', 'cfac']].join(b[['est', 'y', 'on_slate', 'item']], rsuffix='_b')
        jj['de'] = jj.est - jj.est_b; jj['dl'] = jj.y - jj.y_b
        both = (jj.on_slate == 1) & (jj.on_slate_b == 1) & (jj.item != jj.item_b); jj['dh'] = np.where(both, jj.dl, 0); jj['nb'] = both
        g = jj.groupby('user')[['de', 'dl', 'dh', 'nb']].sum(); g['n'] = jj.groupby('user').size(); g = g.values
        bs = np.array([(lambda s: (s[0] / s[4], s[1] / s[4], s[2] / max(s[3], 1)))(g[rng.integers(0, len(g), len(g))].sum(0)) for _ in range(300)])
        se = bs.std(0) * 100
        out.append(dict(T=T, pol=k, cfac=jj.cfac.iloc[0], onslate=jj.on_slate.mean() * 100, os_score=jj.y.sum() / jj.on_slate.sum() * 100,
                        LB=jj.y.mean() * 100, dLB=jj.dl.mean() * 100, seLB=se[1], EST=jj.est.mean() * 100, dEST=jj.de.mean() * 100, seEST=se[0],
                        dEST_h0=jj.de[jj.half == 0].mean() * 100, dEST_h1=jj.de[jj.half == 1].mean() * 100,
                        h2h_n=int(both.sum()), h2h_d=jj.dl[both].mean() * 100, se_h2h=se[2]))
pd.set_option('display.width', 250)
print(pd.DataFrame(out).round(2).to_string())
