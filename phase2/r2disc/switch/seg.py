import sys, numpy as np, pandas as pd
pd.set_option('display.width', 250)
for T in sys.argv[1:]:
    P = pd.read_pickle(f'pair_T{T}.pkl'); D = P[P['diff'] & (P.tt == 'past_lo')]
    print(f'--- T{T} past_lo targets: n {len(D)}')
    def agg(x):
        bo = x.on_slate_b == 1; ao = x.on_slate == 1
        return pd.Series(dict(n=len(x), nBon=bo.sum(), pB=x.p_b.mean(), cB=x.y_b[bo].sum() / max(x.p_b[bo].sum(), 1e-9), yB_on=x.y_b[bo].mean(),
                              pA=x.p.mean(), cA=x.y[ao].sum() / max(x.p[ao].sum(), 1e-9), yA_on=x.y[ao].mean(), A_on=ao.mean()))
    D = D.assign(nmaxb=D.nmax.clip(upper=5), nb=D.nclk_b.clip(upper=4), fA=pd.cut(D.f_pool, [-1, 0, .5, .9, 1]), ratio=pd.cut(D.nclk_b / D.nmax, [0, .34, .5, .99, 1]),
                 nv=D.nvalid.clip(upper=6), lnon_b=pd.cut(np.expm1(D.lnonclk_b).round(), [-1, 0, 2, 5, 1000]), lnon_a=pd.cut(np.expm1(D.lnonclk).round(), [-1, 0, 2, 5, 10, 1000]))
    for k in ['nmaxb', 'ratio', 'fA', 'nv', 'lnon_b', 'lnon_a']:
        print(D.groupby(k, observed=True).apply(agg).round(3).to_string())
