# Select on T=2: cells (pairs of binned features) where switching r3 -> alt (ru / mr) gains; confirm on T=3, T=4.
import pandas as pd, numpy as np, itertools
O = 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r2/luffy/'
D = {Td: pd.read_pickle(O + f'cf_T{Td}.pkl') for Td in [2.0, 3.0, 4.0]}
B = dict(marg=[0, 1, 2, 4, 99], ratio=[-.01, .34, .5, .67, 1], c1=[1, 2, 3, 5, 999], nd=[0, 2, 3, 5, 999], share=[0, .3, .5, .7, 1],
         k_since=[-1, 0, 1, 999], skips_fav=[-1, 0, 1, 2, 999], fav_l5=[-1, 1, 2, 3, 5], ru_l5=[-1, 0, 1, 2, 5], mr_l5=[-1, 1, 2, 5],
         ru_more_recent=[-1, 0, 1], solo_fav=[-.01, 0, .99, 1], age_fav=[-1, 1, 2, 3, 999], ctr_fav=[0, .3, .5, .7, 1.01],
         trend=[-99, -.5, 0, .5, 99], ent=[-1, .5, 1, 1.5, 9], r1c_fav=[-1, 1, 3, 999], day=[-1, 2, 3, 4])
for d in D.values():
    d['marg'] = d.c1 - d.c2; d['ratio'] = d.c2 / d.c1; d['trend'] = np.log(d.g_l / d.g_e)
    for k, b in B.items(): d['b_' + k] = pd.cut(d[k], b, labels=False)
    d['w3'] = (d.r3 == d.click).astype(int)
    for a in ['ru', 'mr']: d['g_' + a] = (d[a] == d.click).astype(int) - d.w3
res = []
for a in ['ru', 'mr']:
    for f1, f2 in itertools.combinations(B, 2):
        gs = {Td: d.groupby(['b_' + f1, 'b_' + f2])['g_' + a].agg(['sum', 'size']) for Td, d in D.items()}
        for key, row in gs[2.0].iterrows():
            if row['size'] >= 40 and row['sum'] > 0:
                c3 = gs[3.0].loc[key] if key in gs[3.0].index else pd.Series({'sum': 0, 'size': 0})
                c4 = gs[4.0].loc[key] if key in gs[4.0].index else pd.Series({'sum': 0, 'size': 0})
                res.append((a, f1, key[0], f2, key[1], int(row['size']), int(row['sum']), int(c3['size']), int(c3['sum']), int(c4['size']), int(c4['sum'])))
r = pd.DataFrame(res, columns='alt f1 b1 f2 b2 n2 g2 n3 g3 n4 g4'.split()).sort_values('g2', ascending=False)
ncells = sum(len(D[2.0].groupby(['b_' + f1, 'b_' + f2])) for f1, f2 in itertools.combinations(B, 2)) * 2
print('cells tested (T=2, both alts):', ncells, ' cells n>=40 with gain>0 on T=2:', len(r))
print(r.head(30).to_string(index=False))
print('confirm totals over all T=2-positive cells: g3 sum', r.g3.sum(), 'g4 sum', r.g4.sum(), '  cells with g3>0:', (r.g3 > 0).sum(), 'g4>0:', (r.g4 > 0).sum())
r.to_csv(O + 'grid.csv', index=False)
