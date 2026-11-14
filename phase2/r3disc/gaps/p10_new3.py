"""Probe 10: new users in depth (cold appeal vs in-round loyalty), the round-3 hit list, and rules for known users without a valid past click."""
import pickle
from cand import *
from rules import fi
d = load(); R = d['R']; FB = d['FB']; cat = d['cat']
CV = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
known = {e[0] for e in FB}
g1 = collections.Counter(e[3] for e in FB if e[1] >= R1_0 and isinstance(e[3], str)); lab = {i: f'r1rank{k}' for k, (i, _) in enumerate(g1.most_common(100))}
NEW = R[~R.user_id.isin(known)].sort_values(['user_id', 'timestamp'])
print(f'new users: {NEW.user_id.nunique()} users, {len(NEW)} rows ({len(NEW) / len(R) * 100:.1f} % of rows), click rate {NEW.clicked.notna().mean() * 100:.1f} % (known users {R[R.user_id.isin(known)].clicked.notna().mean() * 100:.1f} %)')
# (a) cold appeal: rows before the user's first in-round click, vs after; loyalty to the first clicked item
cold = collections.defaultdict(lambda: [0, 0]); after_same = collections.defaultdict(lambda: [0, 0]); after_other = collections.defaultdict(lambda: [0, 0])
first = {}; cnt = collections.Counter(); rep = [0, 0]; prevc = {}
for r in NEW.itertuples():
    u = r.user_id; hc = isinstance(r.clicked, str)
    if hc:
        for i in r.items:
            if u not in first: cold[i][0] += 1; cold[i][1] += i == r.clicked
            elif first[u] == i: after_same[i][0] += 1; after_same[i][1] += i == r.clicked
            else: after_other[i][0] += 1; after_other[i][1] += i == r.clicked
        if u in prevc: rep[0] += 1; rep[1] += r.clicked == prevc[u]
        first.setdefault(u, r.clicked); prevc[u] = r.clicked
print('new users, clicked slates. win|present %: [before first in-round click] / [after, item = user\'s first click] / [after, item != first click]')
for i in sorted(cold, key=lambda i: -cold[i][0]):
    f = lambda a: f'{a[1] / max(a[0], 1) * 100:5.1f} (n={a[0]})'
    print(f'  {lab.get(i, "?"):>9}: {f(cold[i])} / {f(after_same[i])} / {f(after_other[i])}   first-click share {sum(1 for u in first if first[u] == i) / len(first) * 100:.1f} %')
print(f'repeat-of-previous-click rate among later clicked slates: {rep[1] / rep[0] * 100:.1f} %')
# (b) hit list for round 3: clicks in round 2 by users new in round 2; and overall
n2 = collections.Counter(NEW.clicked.dropna()); a2 = collections.Counter(R.clicked.dropna())
print('round-2 clicks by users NEW in round 2 (top 6): label, clicks, valid-to day in round-2 catalogue (5.0 = alive at round end)')
print('  ', [(lab.get(i, '?'), n, round((CV[i][1] - W0) / DAY, 2)) for i, n in n2.most_common(6)])
print('round-2 clicks, all users (top 6):', [(lab.get(i, '?'), n, round((CV[i][1] - W0) / DAY, 2)) for i, n in a2.most_common(6)])
# (c) known users without valid past click
RS = pickle.load(open(f'{HERE}/rs_r2.pkl', 'rb'))
order = [i for i, _ in g1.most_common(400)]
gshow = collections.Counter(i for e in FB if e[1] >= R1_0 for i in e[2])
ushown = collections.defaultdict(collections.Counter)
for u, ts, items, c in FB:
    for i in items: ushown[u][i] += 1
def top_filter(r, maxshow, k=0, minrate=0.0):
    n = 0
    for i in order:
        if CV.get(i) and CV[i][0] <= r['t'] < CV[i][1] and ushown[r['user']][i] <= maxshow and g1[i] / gshow[i] >= minrate:
            if n == k: return i
            n += 1
rules = {'ours (submitted)': lambda r: r['ours'],
         'top r1 hit never shown to this user': lambda r: top_filter(r, 0),
         '2nd r1 hit never shown to this user': lambda r: top_filter(r, 0, 1),
         'top r1 hit shown <= 2x to user': lambda r: top_filter(r, 2),
         'top r1 hit shown <= 5x to user': lambda r: top_filter(r, 5),
         'top r1 hit with CTR>=10%, never shown': lambda r: top_filter(r, 0, 0, 0.10),
         'top r1 hit with CTR>=10%, shown <= 5x': lambda r: top_filter(r, 5, 0, 0.10)}
mask = np.array([r['seg'] == 'nopast' for r in RS]); half = np.array([r['half'] for r in RS]); B = Boot(np.array([r['user'] for r in RS]))
base = evaluate(RS, rules['ours (submitted)'], mask=mask)
print(f'\nknown users without a valid past click: {mask.sum()} clicked slates')
for nm, p in rules.items():
    e = evaluate(RS, p, mask=mask); dpt, dse = B.diff(e['wv'], base['wv'], mask)
    print(f'{nm:>40} on {e["on"]:5.1f}% win|on {e["win_on"]:5.1f} LB {e["lb"]:5.2f} d vs ours {dpt:+6.2f} ({dse:.2f}) halves {e["wv"][mask & (half == 0)].mean() * 100:5.1f}/{e["wv"][mask & (half == 1)].mean() * 100:5.1f}')
ns = [r for k, r in enumerate(RS) if mask[k]]
sh = [np.mean([ushown[r['user']][i] > 0 for i in r['slate']]) for r in ns]
print(f'share of their slate entries already shown to the user before: {np.mean(sh) * 100:.1f} %; winner already shown before: {np.mean([ushown[r["user"]][r["win"]] > 0 for r in ns]) * 100:.1f} %')
ws = [ushown[r['user']][r['win']] for r in ns]; ls = [ushown[r['user']][i] for r in ns for i in r['slate'] if i != r['win']]
print(f'prior shows of winner: mean {np.mean(ws):.2f}, share with >=5 shows {np.mean(np.array(ws) >= 5) * 100:.1f} %; losers: mean {np.mean(ls):.2f}, >=5 shows {np.mean(np.array(ls) >= 5) * 100:.1f} %')
tab = collections.defaultdict(lambda: [0, 0])
for r in ns:
    for i in r['slate']:
        b = min(ushown[r['user']][i], 15); b = 0 if b == 0 else (1 if b <= 2 else (2 if b <= 6 else 3)); tab[b][0] += 1; tab[b][1] += i == r['win']
print('win|present by prior shows of the item to this user (0, 1-2, 3-6, 7+):', [(tab[b][0], round(tab[b][1] / max(tab[b][0], 1) * 100, 1)) for b in range(4)])
