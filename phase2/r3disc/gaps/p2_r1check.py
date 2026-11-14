"""Probe 2c: second test of the new-user rule one round earlier: users new in ROUND 1, rule built from pre-round feedback only."""
from cand import *
d = load(); FB = d['FB']; cat1 = d['cat1']; cat = d['cat']
CV1 = dict(zip(cat1.itemID, zip(cat1.valid_from, cat1.valid_to))); CV2 = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
pre = [e for e in FB if e[1] < R1_0]; r1 = [e for e in FB if e[1] >= R1_0]
pclk = collections.Counter(e[3] for e in pre if isinstance(e[3], str)); pshow = collections.Counter(i for e in pre for i in e[2])
pre_users = {e[0] for e in pre}
print('pre-round: distinct clicked items', len(pclk), 'top-5 click counts', [n for _, n in pclk.most_common(5)], 'max shows', max(pshow.values()))
new = [e for e in r1 if e[0] not in pre_users and isinstance(e[3], str)]
print('round-1 clicked slates of users new in round 1:', len(new), 'mean slate', np.mean([len(e[2]) for e in new]))
ok = lambda i, t: i in CV1 and CV1[i][0] <= t < CV1[i][1]
def top(counter, t, k=0):
    n = 0
    for i, _ in counter.most_common(300):
        if ok(i, t):
            if n == k: return i
            n += 1
for k in range(3):
    on = w = 0
    for u, ts, items, c in new:
        p = top(pclk, ts, k); on += p in items; w += p == c
    print(f'rule: #{k + 1} pre-round-clicked item valid at row -> on-slate {on / len(new) * 100:.1f} %, win|on {w / max(on, 1) * 100:.1f} %, LB {w / len(new) * 100:.2f}')
wins = collections.Counter(e[3] for e in new); pres = collections.Counter(i for e in new for i in e[2])
rk = {i: k for k, (i, _) in enumerate(pclk.most_common())}
print('round-1 new-user winners: (pre-round click rank, pre clicks, presence, wins, win|present %, in r2 catalogue, r2 valid_to day)')
for i, n in wins.most_common(6):
    print('  ', rk.get(i, -1), pclk[i], pres[i], n, round(n / pres[i] * 100, 1), i in CV2, round((CV2[i][1] - W0) / DAY, 2) if i in CV2 else None,
          'r1 valid', round((CV1[i][0] - R1_0) / DAY, 2), round((CV1[i][1] - R1_0) / DAY, 2))
print('items present on > 90 % of new-user round-1 slates:', sum(1 for i in pres if pres[i] > 0.9 * len(new)))
# how stable is the hit list across rounds: top-10 round-1 clicked items -> still in the round-2 catalogue? valid through?
g1 = collections.Counter(e[3] for e in r1 if isinstance(e[3], str))
print('top-10 round-1 clicked items: in round-2 catalogue / valid to end of round 2:',
      [(k, i in CV2, (round((CV2[i][1] - W0) / DAY, 2) if i in CV2 else None)) for k, (i, _) in enumerate(g1.most_common(10))])
print('catalogue: round-1 items', len(CV1), 'round-2 items', len(CV2), 'in both', len(set(CV1) & set(CV2)),
      'r2 items arriving mid-round', sum(v[0] > W0 for v in CV2.values()), 'expiring mid-round', sum(v[1] < W1 for v in CV2.values()))
