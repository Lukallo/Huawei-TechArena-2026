# frozen-state decay: does the shipped pick A (and the model argmax B) lose value as the round progresses?
import sys, numpy as np, pandas as pd
pd.set_option('display.width', 250); R0 = 1736380800
for T in sys.argv[1:]:
    P = pd.read_pickle(f'pair_T{T}.pkl'); P['day'] = ((P.ts - (R0 + float(T) * 86400)) // 86400).astype(int)
    P['k'] = P.groupby('user').ts.rank(method='first').astype(int).clip(upper=7)
    for by in ['day', 'k']:
        def agg(x):
            ao = x.on_slate == 1; D = x[x['diff']]; bo = D.on_slate_b == 1; both = bo & (D.on_slate == 1)
            return pd.Series(dict(n=len(x), A_on=ao.mean() * 100, A_os=x.y[ao].mean() * 100, pA=x.p[ao].mean() * 100, cA=x.y[ao].sum() / x.p[ao].sum(),
                                  nB_on=bo.sum(), B_os=D.y_b[bo].mean() * 100, pB=D.p_b[bo].mean() * 100, cB=D.y_b[bo].sum() / max(D.p_b[bo].sum(), 1e-9), h2h_n=both.sum(), h2h=(D.y_b[both].mean() - D.y[both].mean()) * 100))
        print(f'T{T} by {by} (clicked-row index within test window, frozen state)'); print(P.groupby(by).apply(agg).round(2).to_string())
