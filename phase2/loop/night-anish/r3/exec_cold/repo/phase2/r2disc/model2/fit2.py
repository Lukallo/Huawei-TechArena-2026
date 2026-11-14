# Fit model variants; held-out LL / top-1 on real slates; policy metrics (same method as bestresp/est.py).
import sys, time, numpy as np, pandas as pd
from core2 import *
sys.path.insert(0, '../bestresp')
from score import decide, shipped
pd.set_option('display.width', 280); pd.set_option('display.max_columns', 40)
J = pd.read_pickle('../../labels_r1/joined.pkl').drop_duplicates('rowid').set_index('rowid')
rng = np.random.default_rng(11)

A = BASE + ITEM_NEW + INTER
VARIANTS = {   # name: (features, l2, training lags)
    'base': (BASE, 1.0, (0,)),
    'item+inter': (A, 1.0, (0,)),
    'base+seen': (BASE + SEEN, 1.0, (0,)),
    'A+seen': (A + SEEN, 1.0, (0,)),
    'A+seen l2=10': (A + SEEN, 10.0, (0,)),
    'base lag01': (BASE, 1.0, (0, 1)),
    'base+seen+stale lag01': (BASE + SEEN + STALE, 1.0, (0, 1)),
    'base+seen+stale lag012': (BASE + SEEN + STALE, 1.0, (0, 1, 2)),
    'A+seen+stale lag0': (A + SEEN + STALE, 1.0, (0,)),
    'A+seen+stale lag01': (A + SEEN + STALE, 1.0, (0, 1)),
    'A+seen+stale lag012': (A + SEEN + STALE, 1.0, (0, 1, 2)),
    'A+seen+stale lag0123': (A + SEEN + STALE, 1.0, (0, 1, 2, 3)),
}


def fit_variant(tr, feats, l2, bag=0):
    X = tr[feats].values.astype(float); y = tr.y.values.astype(float); e = tr.eid.values
    return clogit(X, y, e, l2=l2)


def policy(te, v, e_new, delta=0.10, cand='all'):
    d = te.assign(v=v)
    x = decide(d, e_new, alpha=1.0, cand=cand, delta=delta).copy()
    return x


def with_est(x):
    x = x.copy(); x['io'] = x.item == x.index.map(J.ours_sf)
    add = x[(x.f_pool <= 0.5) & x.io & (x.nclk > 0)]
    cfac = add.y.sum() / add.p.sum()
    x['est'] = np.where(x.on_slate == 1, x.y, cfac * x.p); x['cfac'] = cfac; x['n_add'] = len(add)
    return x


def cmp(x, b, B=300):
    jj = x[['user', 'est', 'y', 'on_slate', 'item', 'half', 'cfac']].join(b[['est', 'y', 'on_slate', 'item']], rsuffix='_b', how='inner')
    jj['de'] = jj.est - jj.est_b; jj['dl'] = jj.y - jj.y_b
    both = (jj.on_slate == 1) & (jj.on_slate_b == 1) & (jj.item != jj.item_b); jj['dh'] = np.where(both, jj.dl, 0); jj['nb'] = both
    g = jj.groupby('user')[['de', 'dl', 'dh', 'nb']].sum(); g['n'] = jj.groupby('user').size(); g = g.values
    bs = np.array([(lambda s: (s[0] / s[4], s[1] / s[4], s[2] / max(s[3], 1)))(g[rng.integers(0, len(g), len(g))].sum(0)) for _ in range(B)])
    se = bs.std(0) * 100
    h = lambda m: jj.dl[both & m].mean() * 100 if (both & m).sum() else np.nan
    return dict(differ=(jj.item != jj.item_b).mean() * 100, dLB=jj.dl.mean() * 100, seLB=se[1], dEST=jj.de.mean() * 100, seEST=se[0],
                dEST_h0=jj.de[jj.half == 0].mean() * 100, dEST_h1=jj.de[jj.half == 1].mean() * 100,
                h2h_n=int(both.sum()), h2h_d=jj.dl[both].mean() * 100 if both.sum() else np.nan, se_h2h=se[2],
                h2h_h0=h(jj.half == 0), h2h_h1=h(jj.half == 1))


if __name__ == '__main__':
    for Td in sys.argv[1:]:
        tr = pd.read_pickle(f'tr_T{Td}.pkl'); te = pd.read_pickle(f'te_T{Td}.pkl'); he = pd.read_pickle(f'he_T{Td}.pkl')
        hy = he.y.values; heid = he.eid.values; hhalf = he.groupby('eid', sort=False).half.first().values
        res = []; V = {}; LL = {}
        tr_all = tr
        for name, (feats, l2, lags) in VARIANTS.items():
            tr = tr_all[tr_all.lag.isin(lags)]
            t0 = time.time(); m = fit_variant(tr, feats, l2); ft = time.time() - t0
            vtr = utility(tr[feats].values.astype(float), m); e_new = float(np.exp(vtr[(tr.never.values == 1) & (tr.lag.values == 0)]).mean())
            lltr, _ = ll_top1(vtr, tr.y.values, tr.eid.values)
            ll, top = ll_top1(utility(he[feats].values.astype(float), m), hy, heid); LL[name] = ll
            V[name] = (utility(te[feats].values.astype(float), m), e_new)
            res.append(dict(T=Td, variant=name, k=len(feats), ntr=tr.eid.nunique(), fit_s=ft, ll_train=lltr.mean(), ll_test=ll.mean(), ll_h0=ll[hhalf == 0].mean(), ll_h1=ll[hhalf == 1].mean(),
                            top1=top.mean() * 100, top1_h0=top[hhalf == 0].mean() * 100, top1_h1=top[hhalf == 1].mean() * 100))
        df = pd.DataFrame(res)
        # user-bootstrap SE of LL difference vs base
        hu = he.groupby('eid', sort=False).user.first().values
        for name in VARIANTS:
            d = pd.Series(LL[name] - LL['base']).groupby(hu).agg(['sum', 'size']).values
            bs = [(lambda s: s[0] / s[1])(d[rng.integers(0, len(d), len(d))].sum(0)) for _ in range(300)]
            df.loc[df.variant == name, 'dll_se'] = np.std(bs)
        print(df.round(4).to_string())
        # policy
        allb = decide(te.assign(v=V['base'][0]), V['base'][1], ret_all=True)
        pref = allb.set_index(['rowid', 'item']).p
        sh = with_est(shipped(allb))
        m4 = with_est(policy(te, *V['base']))
        cb = m4.cfac.iloc[0]
        def ref(x):
            x = x.copy(); x['est'] = np.where(x.on_slate == 1, x.y, cb * pref.reindex(list(zip(x.index, x.item))).values); return x
        out = []
        for name in VARIANTS:
            for dl in [0.05, 0.10, 0.15, 0.20]:
                x = with_est(policy(te, *V[name], delta=dl))
                r = dict(T=Td, variant=name, delta=dl, cfac=x.cfac.iloc[0], onsl=x.on_slate.mean() * 100, os_sc=x.y.sum() / x.on_slate.sum() * 100, LB=x.y.mean() * 100, EST=x.est.mean() * 100)
                c = cmp(x, sh); r.update(dLB_S=c['dLB'], dEST_S=c['dEST'], se_S=c['seEST'], S_h0=c['dEST_h0'], S_h1=c['dEST_h1'], h2hS_n=c['h2h_n'], h2hS=c['h2h_d'], h2hS_se=c['se_h2h'])
                c = cmp(x, m4); r.update(diffM=c['differ'], dLB_M=c['dLB'], seLB_M=c['seLB'], dEST_M=c['dEST'], se_M=c['seEST'], M_h0=c['dEST_h0'], M_h1=c['dEST_h1'], h2hM_n=c['h2h_n'], h2hM=c['h2h_d'], h2hM_se=c['se_h2h'])
                c = cmp(ref(x), ref(m4)); r.update(dREF_M=c['dEST'], seREF=c['seEST'], REF_h0=c['dEST_h0'], REF_h1=c['dEST_h1'])
                out.append(r)
        o = pd.DataFrame(out).round(2)
        print(o.to_string())
        o.to_pickle(f'pol_T{Td}.pkl'); df.to_pickle(f'll_T{Td}.pkl')
