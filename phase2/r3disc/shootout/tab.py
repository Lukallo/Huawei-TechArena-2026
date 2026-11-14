import pickle, numpy as np, pandas as pd, sys
S = pickle.load(open('scores.pkl', 'rb'))
def cl(d, users):
    df = pd.DataFrame(dict(u=users, d=d)).groupby('u').d.agg(['sum', 'count'])
    n = df['count'].sum(); m = df['sum'].sum() / n
    se = np.sqrt(((df['sum'] - m * df['count']) ** 2).sum() * len(df) / (len(df) - 1)) / n
    return 100 * m, 100 * se
rows = []
for bed, s in S.items():
    W, O, u, h = s['W'], s['O'], s['users'], s['half']
    for pn in W:
        if pn.endswith('#diff'): continue
        d = W[pn] - W['M2']; g, se = cl(d, u)
        rows.append(dict(bed=bed, pol=pn, n=len(d), m2=100 * W['M2'].mean(), gain=g, se=se,
                         h0=100 * d[h == 0].mean(), h1=100 * d[h == 1].mean(), on=100 * O[pn].mean(),
                         diff=100 * W[pn + '#diff'].mean(),
                         on_diff=100 * O[pn][W[pn + '#diff'] == 1].mean() if W[pn + '#diff'].sum() else np.nan))
T = pd.DataFrame(rows); T.to_pickle('tab.pkl')
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
if __name__ == '__main__':
    g = T.pivot(index='pol', columns='bed', values='gain').round(2)
    print(g.to_string())
    h0 = T[T.bed.str.startswith('b2')].groupby('pol').h0.mean().round(2); h1 = T[T.bed.str.startswith('b2')].groupby('pol').h1.mean().round(2)
    b3 = T[T.bed.str.startswith('b3')].groupby('pol').gain.mean().round(2)
    print(pd.DataFrame(dict(b2_h0_avg=h0, b2_h1_avg=h1, b3_avg=b3)).sort_values('b2_h0_avg').to_string())
