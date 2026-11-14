# per-row pair table: A = shipped pick, B = model argmax (all candidates). saves pair_T.pkl
import sys, numpy as np, pandas as pd
pd.set_option('display.width', 250)
def pairs(T):
    d = pd.read_pickle(f'd_T{T}.pkl'); d = d[d.warm].reset_index(drop=True)
    s = (d.nclk + d.last_clk / 1e10).where(d.nclk > 0, -1)
    A = d.loc[s.groupby(d.rowid).idxmax()].set_index('rowid')
    B = d.loc[d.p.groupby(d.rowid).idxmax()].set_index('rowid')
    # second best by p (for alternation) 
    cols = ['item', 'y', 'on_slate', 'p', 'f_pool', 'cat', 'nclk', 'io', 'hit', 'cons', 'lnonclk']
    P = A[['user', 'ts', 'half', 'nmax', 'sbar', 'margin0'] + cols].join(B[cols], rsuffix='_b')
    P['gain'] = P.p_b - P.p; P['diff'] = P.item != P.item_b
    P['tt'] = np.where(P.cat_b == 'past', np.where(P.f_pool_b > .5, 'past_hi', 'past_lo'), np.where(P.cat_b == 'never', 'never', np.where(P.f_pool_b > .5, 'shown_hi', 'shown_lo')))
    nv = d[d.nclk > 0].groupby('rowid').size(); P['nvalid'] = nv.reindex(P.index).values
    return P
if __name__ == '__main__':
    for T in sys.argv[1:]:
        P = pairs(T); P.to_pickle(f'pair_T{T}.pkl')
        D = P[P['diff']]
        print(f'T{T} rows {len(P)} argmax differs {len(D)/len(P)*100:.1f}%')
        D = D.assign(gb=pd.cut(D.gain, [0, .05, .1, .2, .3, .5, 1.0]))
        def agg(x):
            bo = x.on_slate_b == 1; ao = x.on_slate == 1; both = bo & ao
            return pd.Series(dict(n=len(x), pct=len(x) / len(P) * 100, B_on=bo.mean() * 100, A_on=ao.mean() * 100,
                 pB_on=x.p_b[bo].mean(), yB_on=x.y_b[bo].mean(), cB=x.y_b[bo].sum() / max(x.p_b[bo].sum(), 1e-9),
                 pA_on=x.p[ao].mean(), yA_on=x.y[ao].mean(), cA=x.y[ao].sum() / max(x.p[ao].sum(), 1e-9),
                 n_both=both.sum(), h2h=(x.y_b[both].mean() - x.y[both].mean()) * 100, pred_gain_both=x.gain[both].mean() * 100,
                 pB_off=x.p_b[~bo].mean(), dLB=(x.y_b - x.y).sum() / len(P) * 100))
        print(D.groupby('tt').apply(agg).round(3).to_string())
        print(D.groupby('gb', observed=True).apply(agg).round(3).to_string())
        print(D.groupby(['tt', 'gb'], observed=True).apply(agg).round(3).to_string())
