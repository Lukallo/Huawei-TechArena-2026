"""Vector 7: schema / data drift between round-1 and round-2 inputs; catalogue carry-over; what round-3 feedback should be."""
import json, collections, numpy as np, pandas as pd
from common import *
HU = 'C:/Users/luka/Documents/Huawei'
D = load()
c1 = json.load(open(f'{HU}/phase-2-round-1-input/round_config.json')); c2 = json.load(open(f'{HU}/phase-2-round-2-input/round_config.json'))


def flat(o, p=''):
    if isinstance(o, dict):
        for k, v in o.items(): yield from flat(v, p + '/' + k)
    elif isinstance(o, list):
        for k, v in enumerate(o): yield from flat(v, p + f'[{k}]')
    else: yield p, o


f1 = dict(flat(c1)); f2 = dict(flat(c2))
print('round_config keys identical:', set(f1) == set(f2), '; differing values (excl sha):', [(k, f1[k], f2.get(k)) for k in f1 if f1[k] != f2.get(k) and 'sha' not in k])
for r in (1, 2):
    inp = f'{HU}/phase-2-round-{r}-input'
    for f in ['x_pred', 'catalog', 'feedback_long']:
        a = pd.read_csv(f'{inp}/{f}.csv', nrows=5); b = pd.read_parquet(f'{inp}/{f}.parquet')
        print(r, f, 'csv cols', list(a.columns), 'pq cols', list(b.columns), 'pq dtypes', [str(x) for x in b.dtypes], 'pq rows', len(b))
    keys = collections.Counter()
    for l in open(f'{inp}/feedback.jsonl', encoding='utf-8'): keys[tuple(sorted(json.loads(l).keys()))] += 1
    print(r, 'jsonl key sets', dict(keys))
for r in (1, 2):
    d = D[r]; xp = d['xp']; FB = d['FB']; W = d['W']; cat = d['cat']
    print(f'\n== round {r} window {W}')
    print('x_pred rows', len(xp), 'users', xp.user_id.nunique(), 'rows/user', xp.groupby('user_id').size().describe()[['min', '50%', 'max']].to_dict(), 'dup user-ts', xp.duplicated(['user_id', 'timestamp']).sum(), 'dup rowid', xp.rowid.duplicated().sum())
    print('  t in window', ((xp.timestamp >= W[0]) & (xp.timestamp < W[1])).mean(), 'rows by day', xp.day.value_counts().sort_index().tolist(), 'sorted by t', xp.timestamp.is_monotonic_increasing, 'rowid sorted', xp.rowid.is_monotonic_increasing)
    g = xp.sort_values('timestamp').groupby('user_id').timestamp
    gap = g.diff().dropna()
    print('  within-user gap between rows (h): q10/50/90', (gap.quantile([.1, .5, .9]) / 3600).round(1).tolist(), 'min gap s', gap.min(), 'user span days q10/50/90', ((g.max() - g.min()) / DAY).quantile([.1, .5, .9]).round(2).tolist(), 'user first-row day dist', ((g.min() - W[0]) // DAY).value_counts().sort_index().tolist())
    print('  labels matched', xp.has.mean(), 'clicked share', xp.clk.mean(), 'slate size mean', xp[xp.has]['items'].map(len).mean())
    fu = collections.Counter(e[0] for e in FB); ts = np.array([e[1] for e in FB])
    print('  feedback events', len(FB), 'users', len(fu), 'ts range', ts.min(), ts.max(), 'by period pre/r1/r2', [(int(((ts >= a) & (ts < b)).sum())) for a, b in [(0, R1_0), (R1_0, R2_0), (R2_0, R3_0)]])
    ek = collections.Counter((e[0], e[1]) for e in FB)
    print('  dup (user,ts) in feedback', sum(v > 1 for v in ek.values()), 'clicked not in displayed', sum(1 for e in FB if e[3] and e[3] not in e[2]), 'dup items inside a slate', sum(1 for e in FB if len(set(e[2])) != len(e[2])), 'empty slates', sum(1 for e in FB if not e[2]))
    xu = set(xp.user_id)
    print('  x_pred users with no feedback', len(xu - set(fu)), 'rows share', xp.user_id.map(lambda u: u not in fu).mean(), 'feedback users not in x_pred', len(set(fu) - xu))
    fi = set(i for e in FB for i in e[2]); ci = set(cat.itemID)
    print('  catalogue', len(cat), 'dup itemID', cat.itemID.duplicated().sum(), 'vf==W0', (cat.valid_from == W[0]).mean().round(4), 'vt==W1', (cat.valid_to == W[1]).mean().round(4), 'vf<W0', (cat.valid_from < W[0]).sum(), 'vt>W1', (cat.valid_to > W[1]).sum(), 'vf>=vt', (cat.valid_from >= cat.valid_to).sum(), 'null', cat.isna().sum().sum())
    print('  feedback items', len(fi), 'of which in catalogue', len(fi & ci), '; clicked events whose item is in catalogue', np.mean([e[3] in ci for e in FB if e[3]]).round(4))
    vt = ((cat.valid_to - W[0]) / DAY)
    print('  valid_to day hist [0-1,1-2,2-3,3-4,4-5,=5]', np.histogram(vt, bins=[0, 1, 2, 3, 4, 4.999, 5.01])[0].tolist(), 'valid_from hist [=0,0-1,..4-5]', np.histogram((cat.valid_from - W[0]) / DAY, bins=[-.01, .001, 1, 2, 3, 4, 5])[0].tolist())
    print('  itemID lengths', dict(collections.Counter(len(i) for i in cat.itemID)), 'user id lengths', dict(collections.Counter(len(u) for u in xp.user_id)), 'rowid ex', xp.rowid.iloc[0])
x1, x2 = D[1]['xp'], D[2]['xp']; u1, u2 = set(x1.user_id), set(x2.user_id)
print('\nx_pred users in both rounds', len(u1 & u2), 'r2 only', len(u2 - u1))
f2 = set(e[0] for e in D[2]['FB'])
ev1 = collections.Counter(e[0] for e in D[2]['FB'] if e[1] >= R1_0); pre = collections.Counter(e[0] for e in D[2]['FB'] if e[1] < R1_0)
seg = x2.drop_duplicates('user_id').user_id.map(lambda u: 'new' if u not in f2 else ('r1+pre' if ev1[u] and pre[u] else ('r1 only' if ev1[u] else 'pre only')))
print('r2 x_pred users by history:', seg.value_counts().to_dict())
f1u = set(e[0] for e in D[1]['FB'])
print('r1 x_pred users by history:', x1.drop_duplicates('user_id').user_id.map(lambda u: 'new' if u not in f1u else 'pre').value_counts().to_dict())
l1 = pd.read_csv(f'{HU}/phase-2-round-1-labels.csv', usecols=['event_id']); fl2 = pd.read_csv(f'{HU}/phase-2-round-2-input/feedback_long.csv', usecols=['event_id'])
print('round-1 labels events', l1.event_id.nunique(), 'rows', len(l1), '| round-2 feedback_long events', fl2.event_id.nunique(), 'rows', len(fl2), 'same event set', set(l1.event_id) == set(fl2.event_id))
l2 = pd.read_csv(f'{HU}/phase-2-round-2-labels.csv')
print('round-2 labels events', l2.event_id.nunique(), 'rows', len(l2), '-> expected round-3 feedback.jsonl rows', l2.event_id.nunique(), 'feedback_long rows', len(l2), 'ts max', l2.timestamp.max())
c1, c2 = D[1]['cat'], D[2]['cat']; W1 = D[1]['W']
alive = c1[c1.valid_to == W1[1]]; s2 = set(c2.itemID)
print('\ncatalogue r1', len(c1), 'alive at r1 end', len(alive), 'carried to r2', alive.itemID.isin(s2).sum(), '; expired in r1 but in r2', c1[c1.valid_to < W1[1]].itemID.isin(s2).sum(), '; r2 items not in r1', (~c2.itemID.isin(set(c1.itemID))).sum())
ck = collections.Counter(e[3] for e in D[2]['FB'] if e[3] and e[1] >= R1_0)
top = [i for i, _ in ck.most_common(200)]; al = set(alive.itemID)
for k in (5, 20, 50, 200):
    t = [i for i in top[:k] if i in al]
    print(f'  top-{k} round-1-clicked: alive at end {len(t)}, of those in r2 catalogue {sum(i in s2 for i in t)}')
car = c2[c2.itemID.isin(al)]
print('  carried items: r2 valid_from==W0', (car.valid_from == D[2]['W'][0]).mean(), 'r2 valid_to==W1 share', (car.valid_to == D[2]['W'][1]).mean().round(3), 'vs r1 items overall vt==W1', (c1.valid_to == W1[1]).mean().round(3))
top5 = top[:5]
print('  top-5 r1-clicked items: r1 valid_to day, r2 valid_to day:', [(sh(i), ck[i], round((D[1]['CV'][i][1] - W1[0]) / DAY, 2) if i in D[1]['CV'] else None, round((D[2]['CV'][i][1] - R2_0) / DAY, 2) if i in D[2]['CV'] else None) for i in top5])
