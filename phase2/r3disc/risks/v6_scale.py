"""Vector 6: which definition reproduces the official scores (r1 27.17, r2 48.53)? and expiry rate of popular items."""
import collections, numpy as np, pandas as pd
from common import *
D = load()
for r, off in ((1, 27.17), (2, 48.53)):
    xp = D[r]['xp']; c = xp[xp.clk].copy()
    c['w'] = (c.ours == c.clicked).astype(float); c['n'] = c['items'].map(len)
    xp = xp.assign(w=(xp.ours == xp.clicked).astype(float))
    print(f'round {r} official {off}')
    print('  micro over clicked slates', round(100 * c.w.mean(), 2), '| macro over users (users with >=1 click)', round(100 * c.groupby('user_id').w.mean().mean(), 2),
          '| macro over days', round(100 * c.groupby('day').w.mean().mean(), 2), '| wins / all rows', round(100 * xp.w.mean(), 2),
          '| macro users, all 5000 (0 if no click)', round(100 * c.groupby('user_id').w.mean().reindex(xp.user_id.unique()).fillna(0).mean(), 2))
    print('  excluding size-1 slates', round(100 * c[c.n > 1].w.mean(), 2), '| only slates with >=3 items', round(100 * c[c.n >= 3].w.mean(), 2),
          '| ours on slate (clicked rows)', round(100 * np.mean([o in s for o, s in zip(c.ours, c['items'])]), 2),
          '| ours on slate (all rows)', round(100 * np.mean([o in s for o, s in zip(xp.ours, xp['items'])]), 2))
    # known users only / dedup
    hu = set(e[0] for e in D[r]['FB'])
    print('  known users only', round(100 * c[c.user_id.isin(hu)].w.mean(), 2), '| new only', round(100 * c[~c.user_id.isin(hu)].w.mean(), 2),
          '| first half of round (day<=1)', round(100 * c[c.day <= 1].w.mean(), 2), '| days 2-4', round(100 * c[c.day >= 2].w.mean(), 2),
          '| hash halves', [round(100 * c[c.half == h].w.mean(), 2) for h in (0, 1)])
    # weight by 1/slate-size? share-of-credit variants
    print('  P(click on ours | ours shown) over ALL rows incl. no-click', round(100 * xp.w.mean(), 2), '| clicked rows', len(c), 'rows', len(xp))
    for lo, hi in [(0, 1), (0, 2), (0, 3), (1, 5), (2, 5), (3, 5), (4, 5)]:
        s = c[(c.day >= lo) & (c.day < hi)]; print(f'    days [{lo},{hi}) {100*s.w.mean():.2f}', end='')
    print()
# expiry rate of carried-over items by round-1 popularity
c1, c2 = D[1]['cat'], D[2]['cat']
ck = collections.Counter(e[3] for e in D[2]['FB'] if e[3] and e[1] >= R1_0)
sw = collections.Counter(i for e in D[2]['FB'] if e[1] >= R1_0 for i in e[2])
car = c2[c2.valid_from == R2_0].copy(); car['exp'] = car.valid_to < R3_0; car['ck'] = car.itemID.map(lambda i: ck.get(i, 0)); car['sw'] = car.itemID.map(lambda i: sw.get(i, 0))
print('\nround 2: carried items', len(car), 'expire mid-round', car.exp.mean().round(4))
for lo, hi in [(0, 1), (1, 5), (5, 20), (20, 100), (100, 1e9)]:
    s = car[(car.ck >= lo) & (car.ck < hi)]; print(f'  round-1 clicks [{lo},{hi}): n {len(s)} expire {100*s.exp.mean():.1f}%')
top = car.sort_values('ck', ascending=False).head(30)
print('  top-30 by round-1 clicks: expired in round 2:', int(top.exp.sum()), 'of 30; top-10:', int(top.head(10).exp.sum()), '; expiry days of those:', ((top[top.exp].valid_to - R2_0) / DAY).round(2).tolist())
# same for round 1 using pre-round clicks
ckp = collections.Counter(e[3] for e in D[1]['FB'] if e[3])
car1 = c1[c1.valid_from == R1_0].copy(); car1['exp'] = car1.valid_to < R2_0; car1['ck'] = car1.itemID.map(lambda i: ckp.get(i, 0))
print('round 1: items valid from start', len(car1), 'expire mid-round', car1.exp.mean().round(4), '; top-30 by pre-round clicks expired:', int(car1.sort_values('ck', ascending=False).head(30).exp.sum()))
# round 2 items by round-2 clicks: which are alive at end (candidates for round 3) and base rate of expiry to assume
print('assumed round-3 mid-round expiry base rate per carried item:', car.exp.mean().round(3), '(r2) /', car1.exp.mean().round(3), '(r1)')
