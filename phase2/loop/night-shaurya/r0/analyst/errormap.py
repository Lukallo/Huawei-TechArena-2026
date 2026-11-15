"""Warm-row error map for missdecay on the round-2 labels -> errormap.csv (+ printed markdown tables)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'C:/ta/night-shaurya/phase2/loop/night-shaurya/r0/analyst')
import score_warm as sw

D = sw.data(); w = D['warm'].copy(); H, V = D['hist'], D['valid']
NCL = len(D['rows'])  # all clicked x_pred rows (the 0-100 scale)
f = []
for u, t, ref, ci, sl in zip(w.user_id, w.timestamp, w.ref, w.ci, w.slate):
    h = H[u]
    cand = {it: d for it, d in h.stats.items() if d[0] > 0 and V(it, t)}
    sc = sorted(((c - 0.1 * (s - c)) / (1 + 0.1 * si) if c - 0.1 * (s - c) > 0 else c - 0.1 * (s - c)
                 for it, (c, s, si, lt, lj) in cand.items()), reverse=True)
    tie = len(sc) > 1 and abs(sc[0] - sc[1]) < 1e-12
    last = max(d[3] for d in h.stats.values() if d[0] > 0)
    nclk_valid = sum(d[0] for d in cand.values())
    f.append((len(cand), nclk_valid, tie, (t - last) / sw.DAY, ref in sl, ci in cand, ci == ref,
              sum(1 for it in cand if it in sl)))
w[['ncand', 'nclk', 'tie', 'age_d', 'pick_on', 'oracle', 'hit', 'cand_on']] = pd.DataFrame(f, index=w.index)


def b(x, edges, labels):
    return pd.cut(x, edges, labels=labels, right=False).astype(str)


w['seg_ncand'] = b(w.ncand, [1, 2, 3, 6, 1e9], ['1', '2', '3-5', '6+'])
w['seg_nclk'] = b(w.nclk, [1, 2, 3, 6, 1e9], ['1', '2', '3-5', '6+'])
w['seg_top'] = np.where(w.ncand == 1, 'single candidate', np.where(w.tie, 'tied top score', 'clear favourite'))
w['seg_age'] = b(w.age_d, [0, 1, 3, 7, 1e9], ['<1d', '1-3d', '3-7d', '7d+'])
w['seg_on'] = np.where(w.pick_on, 'pick on slate', 'pick off slate')
w['seg_win'] = np.where(w.hit, 'winner = our pick', np.where(w.oracle, 'winner = other past click', 'winner not a valid past click'))
w['seg_ncon'] = b(w.cand_on, [0, 1, 2, 3, 1e9], ['0', '1', '2', '3+'])
w['seg_ncand_x_top'] = w.seg_ncand + ' / ' + w.seg_top
w['seg_day'] = np.where(w.day <= 3, 'days 1-3', 'days 4-5')

out = []
names = {'seg_ncand': 'valid past-click items', 'seg_nclk': 'clicks on valid items', 'seg_top': 'top score',
         'seg_age': 'time since last click', 'seg_on': 'missdecay pick on realised slate',
         'seg_win': 'who won', 'seg_ncon': 'valid past clicks on realised slate', 'seg_ncand_x_top': 'items x top score',
         'seg_day': 'round-2 day'}
for col, nm in names.items():
    for k, g in w.groupby(col):
        out.append(dict(dimension=nm, segment=k, rows=len(g), share=len(g) / NCL * 100, hit=g.hit.mean() * 100,
                        oracle=g.oracle.mean() * 100, pts_lost=len(g) / NCL * (g.oracle.mean() - g.hit.mean()) * 100))
E = pd.DataFrame(out).sort_values('pts_lost', ascending=False).round(2)
E.to_csv('C:/ta/night-shaurya/phase2/loop/night-shaurya/r0/analyst/errormap.csv', index=False)
tot = dict(rows=len(w), share=len(w) / NCL * 100, hit=w.hit.mean() * 100, oracle=w.oracle.mean() * 100,
           pts_lost=len(w) / NCL * (w.oracle.mean() - w.hit.mean()) * 100)
print('ALL WARM', {k: round(v, 2) for k, v in tot.items()}, 'clicked rows', NCL)
print(E.to_string(index=False))
for col in ['seg_ncand', 'seg_top', 'seg_age', 'seg_on', 'seg_win', 'seg_ncon', 'seg_ncand_x_top', 'seg_day']:
    print('\n' + names[col]); print(E[E.dimension == names[col]].sort_values('segment').to_string(index=False))
