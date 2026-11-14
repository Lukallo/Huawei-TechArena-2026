"""Probe 3c: why the most-clicked item loses. Mode win rate by its own exposure record; winner-vs-mode comparison when another past click wins."""
import pickle
from cand import *
from rules import *
d = load(); FB = d['FB']
RS = pickle.load(open(f'{HERE}/rs_r2.pkl', 'rb'))
gshow1 = collections.Counter()
for u, ts, items, cc in FB:
    if ts >= R1_0:
        for i in items: gshow1[i] += 1
always = {i for i, n in gshow1.items() if n > 50000}
print('items shown on > 50,000 of the 75,000 round-1 rows (a rival offered them to everybody):', len(always))
rows = []
for r in RS:
    if r['seg'] != 'warm': continue
    F = r['F']; c = r['cands']; km = c.index(r['mode'])
    past = F[:, fi['n']] > 0
    alt = F[:, fi['n']] - 0.2 * F[:, fi['miss']] - 1e-4 * F[:, fi['age_last']]; alt = np.where(past, alt, -1e9); ka = int(np.argmax(alt))
    w = r['win']; kw = c.index(w) if w in c else -1
    rows.append(dict(mode_always=r['mode'] in always, mode_miss=F[km, fi['miss']], mode_n=F[km, fi['n']], mode_since=F[km, fi['since']], mode_win=w == r['mode'],
                     alt_diff=ka != km, alt_on=c[ka] in r['slate'], alt_win=c[ka] == w, npast=past.sum(),
                     w_past=kw >= 0 and F[kw, fi['n']] > 0 and kw != km,
                     w_n=F[kw, fi['n']] if kw >= 0 else np.nan, w_miss=F[kw, fi['miss']] if kw >= 0 else np.nan, w_since=F[kw, fi['since']] if kw >= 0 else np.nan,
                     w_nlast=F[kw, fi['n_last']] if kw >= 0 else np.nan, w_age=F[kw, fi['age_last']] if kw >= 0 else np.nan, mode_age=F[km, fi['age_last']],
                     mode_nlast=F[km, fi['n_last']], w_h2h=(F[kw, fi['h2h_w']] - F[kw, fi['h2h_l']]) if kw >= 0 else np.nan,
                     w_alw=w in always, day=int(r['day'])))
X = pd.DataFrame(rows)
print(f'warm clicked rows {len(X)}; mode is an always-shown round-1 item on {X.mode_always.mean() * 100:.1f} %')
g = X.groupby('mode_always').agg(n=('mode_win', 'size'), mode_win=('mode_win', 'mean'), alt_differs=('alt_diff', 'mean'), alt_win=('alt_win', 'mean'))
print((g.assign(mode_win=g.mode_win * 100, alt_win=g.alt_win * 100, alt_differs=g.alt_differs * 100)).round(1).to_string())
print('\nmode win rate by the mode item\'s own record (misses = exposures without a click on it):')
X['mm'] = pd.cut(X.mode_miss, [-1, 0, 1, 2, 4, 8, 12, 100]); X['mn'] = X.mode_n.clip(upper=6)
print((X.pivot_table(index='mn', columns='mm', values='mode_win', aggfunc='mean', observed=True) * 100).round(0).to_string())
print(X.pivot_table(index='mn', columns='mm', values='mode_win', aggfunc='size', observed=True).to_string())
print('\nmode win rate by exposures since its last click:'); X['ms'] = X.mode_since.clip(upper=8)
print((X.groupby('ms').mode_win.agg(['size', 'mean'])).round(3).T.to_string())
W = X[X.w_past]
print(f'\nrows where ANOTHER past click wins: {len(W)} ({len(W) / len(X) * 100:.1f} % of warm). Winner vs the most-clicked item:')
for nm, a in [('winner has fewer misses', W.w_miss < W.mode_miss), ('winner has higher n/shows', W.w_n / (W.w_n + W.w_miss) > W.mode_n / (W.mode_n + W.mode_miss)),
              ('winner clicked more recently', W.w_age < W.mode_age), ('winner fewer exposures since its last click', W.w_since < W.mode_since),
              ('winner same click count as mode (tie)', W.w_n == W.mode_n), ('winner has more round-1 clicks than mode', W.w_nlast > W.mode_nlast),
              ('winner has h2h record > 0 vs mode', W.w_h2h > 0), ('winner h2h < 0', W.w_h2h < 0), ('mode is an always-shown item', W.mode_always),
              ('winner is an always-shown item', W.w_alw), ('n - 0.2*miss picks exactly this winner', W.alt_win)]:
    print(f'{nm:>48}: {a.mean() * 100:5.1f} %')
print('\nn - 0.2*miss vs mode, by number of distinct valid past clicks (LB, off-slate = loss):')
X['np_'] = X.npast.clip(upper=8)
g = X.groupby('np_').agg(n=('mode_win', 'size'), mode=('mode_win', 'mean'), alt=('alt_win', 'mean'), differs=('alt_diff', 'mean')); g['gain'] = (g.alt - g['mode']) * 100
print((g.assign(mode=g['mode'] * 100, alt=g.alt * 100, differs=g.differs * 100)).round(1).T.to_string())
g = X.groupby('day').agg(n=('mode_win', 'size'), mode=('mode_win', 'mean'), alt=('alt_win', 'mean')); g['gain'] = (g.alt - g['mode']) * 100
print('by day:'); print((g.assign(mode=g['mode'] * 100, alt=g.alt * 100)).round(1).T.to_string())
