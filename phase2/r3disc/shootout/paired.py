import pickle, numpy as np, pandas as pd
from tab import cl
S = pickle.load(open('scores.pkl', 'rb'))
pols = ['A(1,14)', 'A(1,20)', 'A(1,30)', 'B(0.1,0.1)', 'B(0.05,0.1)', 'C_h2h', 'D_cons0.7', 'E_tiedecay95', 'Ag(1,14)>0.02', 'Bg(.1,.1)>0.5']
out = []
for bed, s in S.items():
    W, O, u = s['W'], s['O'], s['users']
    for p in pols:
        df = W[p + '#diff'] == 1; both = df & (O[p] == 1) & (O['M2'] == 1)
        d = (W[p] - W['M2']) * ((O[p] == 1) & (O['M2'] == 1))   # paired: off-slate rows zeroed
        g, se = cl(d, u)
        out.append(dict(bed=bed, pol=p, diff=100 * df.mean(), on_alt=100 * O[p][df].mean() if df.sum() else np.nan,
                        on_m2=100 * O['M2'][df].mean() if df.sum() else np.nan, n_both=int(both.sum()),
                        alt_win=100 * W[p][both].mean() if both.sum() else np.nan, m2_win=100 * W['M2'][both].mean() if both.sum() else np.nan,
                        paired=g, pse=se))
T = pd.DataFrame(out).round(2); pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
print(T.to_string()); T.to_pickle('paired.pkl')
