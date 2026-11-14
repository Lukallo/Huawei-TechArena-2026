# Sensitivity to rivals copying the "most-clicked" rule in round 2: assume the shipped item A is on the rival slate
# with probability pi. Decision uses pi_dec; value is evaluated (model-based, cfac-calibrated) under scenario pi_true.
import pandas as pd, numpy as np, sys
from score import shipped
j = pd.read_pickle('../../labels_r1/joined.pkl').drop_duplicates('rowid').set_index('rowid')

def probs(d, e_new, fA):
    f = np.maximum(d.f_pool.values, fA); ex = np.exp(d.v.values); r = d.rowid.values
    tot = pd.Series(f * ex).groupby(r).transform('sum').values; fs = pd.Series(f).groupby(r).transform('sum').values
    resid = np.maximum(0, d.sbar.values - 1 - (fs - f)) * e_new
    return ex / (ex + tot - f * ex + resid)

for T in sys.argv[1:]:
    te = pd.read_pickle(f'te_T{T}.pkl'); e_new = pd.read_pickle(f'meta_T{T}.pkl')['e_new']
    sh = shipped(te); key = set(zip(sh.index, sh.item))
    te = te[te.rowid.isin(sh.index)].copy(); te['isA'] = [(r, i) in key for r, i in zip(te.rowid, te.item)]
    P = {pi: probs(te, e_new, np.where(te.isA, pi, 0.0)) for pi in [0.0, 0.5, 1.0]}
    for pi_dec in [0.0, 0.5, 1.0]:
        # value of offering o under pi: o==A -> p_A computed with A present (same either way); o!=A -> mix
        sc = np.where(te.isA, P[0.0], (1 - pi_dec) * P[0.0] + pi_dec * P[1.0])
        d = te.assign(sc=sc)
        pA = d[d.isA].set_index('rowid').sc
        best = d.loc[d.sc.groupby(d.rowid).idxmax()].set_index('rowid')
        sw = (best.sc - pA.loc[best.index]) >= 0.1
        pick = np.where(sw, best.item, sh.loc[best.index].item)
        x = te.set_index(['rowid', 'item'])
        idx = list(zip(best.index, pick))
        on = x.loc[idx, 'on_slate'].values; y = x.loc[idx, 'y'].values
        io = np.array([it == j.ours_sf.get(r) for r, it in idx])
        res = []
        for pi_true in [0.0, 1.0]:
            pv = np.where(x.loc[idx, 'isA'].values, P[0.0][0] if False else x.loc[idx].index.map(lambda k: 0).values * 0 + pd.Series(P[0.0], index=x.index).loc[idx].values,
                          (1 - pi_true) * pd.Series(P[0.0], index=x.index).loc[idx].values + pi_true * pd.Series(P[1.0], index=x.index).loc[idx].values)
            res.append(pv.mean() * 100)
        print(f'T={T} pi_dec={pi_dec}: switched {sw.mean()*100:.1f}%  model value if rivals as round 1 (pi=0): {res[0]:.2f}  if rivals all offer A (pi=1): {res[1]:.2f}  | emul LB {y.mean()*100:.2f} onslate {on.mean()*100:.1f}')
    pAv = pd.Series(P[0.0], index=te.set_index(['rowid', 'item']).index).loc[list(zip(sh.index, sh.item))].values
    print(f'T={T} shipped model value: {pAv.mean()*100:.2f} (same under both scenarios)')
