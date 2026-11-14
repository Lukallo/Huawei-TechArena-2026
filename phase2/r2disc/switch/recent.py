# frozen state: shipped pick A (most clicked) vs R (most recently clicked valid item), by hours since R's click at the row time
import sys, numpy as np, pandas as pd
pd.set_option('display.width', 250)
for T in sys.argv[1:]:
    d = pd.read_pickle(f'base/d_T{T}.pkl'); d = d[d.warm & (d.nclk > 0)].reset_index(drop=True)
    s = d.nclk + d.last_clk / 1e10
    A = d.loc[s.groupby(d.rowid).idxmax()].set_index('rowid'); R = d.loc[d.last_clk.groupby(d.rowid).idxmax()].set_index('rowid')
    J = A[['user', 'ts', 'item', 'y', 'on_slate', 'nclk', 'p']].join(R[['item', 'y', 'on_slate', 'nclk', 'last_clk', 'p']], rsuffix='_r')
    J['h'] = (J.ts - J.last_clk) / 3600; J['hb'] = pd.cut(J.h, [0, 2, 6, 12, 24, 48, 96, 1e5]); J['dif'] = J.item != J.item_r
    def agg(x):
        D = x[x.dif]; both = (D.on_slate == 1) & (D.on_slate_r == 1); ao = x.on_slate == 1
        return pd.Series(dict(n=len(x), A_os=x.y[ao].mean() * 100, cA=x.y[ao].sum() / x.p[ao].sum(), differ=x.dif.mean() * 100, R_on=(D.on_slate_r == 1).mean() * 100, n_both=both.sum(), A_both=D.y[both].mean() * 100, R_both=D.y_r[both].mean() * 100,
                              R_os_all=D.y_r[D.on_slate_r == 1].mean() * 100, cR=D.y_r[D.on_slate_r == 1].sum() / max(D.p_r[D.on_slate_r == 1].sum(), 1e-9)))
    print(f'T{T}'); print(J.groupby('hb', observed=True).apply(agg).round(2).to_string())
    J2 = J[J.dif & (J.nclk_r * 2 >= J.nclk)]
    print('  R has >= half of A clicks:'); print(J2.groupby('hb', observed=True).apply(agg).round(2).to_string())
