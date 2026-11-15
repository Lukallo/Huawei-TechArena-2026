import pandas as pd, numpy as np, glob
fs = sorted(glob.glob('C:/ta/data/r3in/feedback_long.part*.parquet'))
d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
d = d.sort_values(['user_id', 'timestamp', 'event_id']).reset_index(drop=True)
print('rows', len(d), 'users', d.user_id.nunique())

# for each impression: was this item clicked by the user at an earlier event? gap since last click of it
last = {}
rec = []  # (user, gap_h, clicked)
fresh = {}  # user -> [shown, clicks] on fresh items
ut = d[['user_id', 'timestamp', 'itemID', 'clicked']].to_numpy()
i = 0; n = len(ut)
while i < n:
    u, t = ut[i, 0], ut[i, 1]
    j = i
    while j < n and ut[j, 0] == u and ut[j, 1] == t:
        j += 1
    clicks_here = []
    for r in range(i, j):
        it, c = ut[r, 2], ut[r, 3]
        key = (u, it)
        if key in last:
            rec.append((u, (t - last[key]) / 3600.0, c))
        else:
            f = fresh.setdefault(u, [0, 0]); f[0] += 1; f[1] += c
        if c: clicks_here.append(key)
    for k in clicks_here:
        last[k] = t
    i = j

r = pd.DataFrame(rec, columns=['u', 'gap', 'c'])
print('re-exposures of past clicks', len(r), 'reclick rate %.4f' % r.c.mean())
bins = [0, 3, 6, 12, 24, 48, 1e9]
r['b'] = pd.cut(r.gap, bins, right=False)
p = r.groupby('b', observed=True).c.transform('mean')
r['p'] = p
g = r.groupby('u').agg(n=('c', 'size'), k=('c', 'sum'), E=('p', 'sum'), V=('p', lambda x: (x * (1 - x)).sum()))
print('users with >=1 re-exposure', len(g), ' >=2:', (g.n >= 2).sum(), ' >=3:', (g.n >= 3).sum())
# overdispersion: sum (k-E)^2 / sum V ; 1.0 = homogeneous given gap
od = ((g.k - g.E) ** 2).sum() / g.V.sum()
# null by permuting outcomes within gap bucket across users
rng = np.random.default_rng(0); null = []
for _ in range(200):
    rr = r.copy()
    rr['c'] = rr.groupby('b', observed=True).c.transform(lambda x: rng.permutation(x.values))
    gg = rr.groupby('u').agg(k=('c', 'sum'))
    null.append(((gg.k - g.E) ** 2).sum() / g.V.sum())
null = np.array(null)
print('overdispersion %.3f  null %.3f +- %.3f  z %.1f' % (od, null.mean(), null.std(), (od - null.mean()) / null.std()))

# split-half: among users with >=2 re-exposures, does a re-click on the first predict a re-click on later ones?
r['idx'] = r.groupby('u').cumcount()
m = r[r.u.isin(g.index[g.n >= 2])]
first = m[m.idx == 0].set_index('u').c
later = m[m.idx > 0].copy(); later['first'] = later.u.map(first)
later['res'] = later.c - later.p
t = later.groupby('first').agg(n=('c', 'size'), rate=('c', 'mean'), exp=('p', 'mean'))
print('later re-exposures by first-outcome:\n', t)

# does a user's fresh-item CTR predict re-click (residual on gap)?
fr = pd.DataFrame(fresh, index=['fs', 'fc']).T
fr['fctr'] = fr.fc / fr.fs
r['fctr'] = r.u.map(fr.fctr)
r['q'] = pd.qcut(r.fctr.rank(method='first'), 4, labels=False)
print('reclick by user fresh-CTR quartile (obs vs gap-expected):\n',
      r.groupby('q').agg(n=('c', 'size'), obs=('c', 'mean'), exp=('p', 'mean'), fctr=('fctr', 'mean')))
