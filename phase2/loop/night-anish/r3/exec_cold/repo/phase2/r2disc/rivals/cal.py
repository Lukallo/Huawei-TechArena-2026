# fit simulator calibration (alpha = temperature on v, kappa = scale of unseen-item utility) on real slates, half 0; check half 1
import sys, numpy as np, pandas as pd
from sim import prep, J
for T in sys.argv[1:]:
    te, e_new = prep(T)
    on = te[te.on_slate == 1]
    nu = (J.slate.map(len).reindex(on.rowid.unique()) - on.groupby('rowid').size())
    clicked_known = on.groupby('rowid').y.sum()
    print('T', T, 'unseen items per slate', nu.mean().round(3), 'share of clicks on unseen', 1 - clicked_known.mean().round(3), 'e_new', round(e_new, 4))
    res = []
    for a in [0.8, 1.0, 1.2, 1.4, 1.6]:
        for k in [0.2, 0.3, 0.4, 0.5, 0.7, 1.0]:
            ex = np.exp(a * on.v.values); Z = pd.Series(ex).groupby(on.rowid.values).transform('sum').values + on.rowid.map(nu).values * k * e_new ** a
            p = ex / Z
            d = on.assign(p=p)
            g = d.groupby('rowid').agg(pk=('p', 'sum'), yk=('y', 'sum'), h=('half', 'first'))
            pc = d[d.y == 1].set_index('rowid').p.reindex(g.index)
            ll = np.where(g.yk == 1, np.log(pc.fillna(1)), np.log((1 - g.pk).clip(1e-9) / nu.reindex(g.index).clip(lower=1)))
            mc = d[d.is_mc]
            res.append(dict(a=a, k=k, ll_h0=ll[g.h == 0].mean(), ll_h1=ll[g.h == 1].mean(), unseen_sim=1 - g.pk.mean(), mc_sim=mc.p.mean(), mc_act=mc.y.mean(),
                            top_dec=d[d.p > d.p.quantile(.9)].p.mean(), top_dec_act=d[d.p > d.p.quantile(.9)].y.mean()))
    print(pd.DataFrame(res).round(4).sort_values('ll_h0', ascending=False).head(8).to_string())
