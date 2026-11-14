"""Probe 2b: a-priori rules for NEW users and KNOWN users without a valid past click, exact on realised round-2 slates.
All rule inputs: feedback (pre-round + round 1), catalogue validity, row time."""
import pickle
from cand import *
from rules import fi
d = load(); R = d['R']; FB = d['FB']; cat = d['cat']; cat1 = d['cat1']
CV = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
RS = pickle.load(open(f'{HERE}/rs_r2.pkl', 'rb'))
# ---- item statistics from feedback
pre_users = {e[0] for e in FB if e[1] < R1_0}
gclk1 = collections.Counter(); gshow1 = collections.Counter()             # round-1 pooled events, all users
nclk1 = collections.Counter(); nshow1 = collections.Counter(); nclkshow = collections.Counter()   # users NEW in round 1 (no pre-round events)
fclk = collections.Counter(); fshow = collections.Counter()              # first round-1 event of each new user
c0clk = collections.Counter(); c0show = collections.Counter()            # events where the user has no prior click at all
seenu = set(); hasclk = set()
for u, ts, items, c in FB:
    if ts < R1_0:
        if isinstance(c, str): hasclk.add(u)
        continue
    hc = isinstance(c, str)
    for i in items:
        gshow1[i] += 1
        if u not in pre_users:
            nshow1[i] += 1
            if hc: nclkshow[i] += 1
            if u not in seenu: fshow[i] += 1
        if u not in hasclk: c0show[i] += 1
    if hc:
        gclk1[c] += 1
        if u not in pre_users:
            nclk1[c] += 1
            if u not in seenu: fclk[c] += 1
        if u not in hasclk: c0clk[c] += 1
        hasclk.add(u)
    seenu.add(u)
print('round-1 events', sum(gshow1.values()), 'users new in round 1', len(seenu - pre_users), 'their round-1 clicks', sum(nclk1.values()))
lab = {}
for k, (i, _) in enumerate(gclk1.most_common(40)): lab[i] = f'r1rank{k}'
print('top items by clicks of users new in round 1: ', [(lab.get(i, '?'), n, nshow1[i], f'{n / max(nclkshow[i], 1) * 100:.0f}% win|present on clicked') for i, n in nclk1.most_common(8)])
print('top by first-event clicks of new users: ', [(lab.get(i, '?'), n, fshow[i]) for i, n in fclk.most_common(6)])
ok = lambda i, t: i in CV and CV[i][0] <= t < CV[i][1]
full = lambda i: CV[i][1] >= W1 and CV[i][0] <= W0


def top_valid(counter, t, k=0, cond=lambda i: True):
    n = 0
    for i, _ in counter.most_common(200):
        if ok(i, t) and cond(i):
            if n == k: return i
            n += 1
    return None


def rate_rank(clk, show, minshow, a=5.0, b=20.0):
    c = collections.Counter({i: (clk[i] + a) / (show[i] + b) for i in show if show[i] >= minshow})
    return c


ctr_new = rate_rank(nclk1, nclkshow, 200)       # win|present among new users' clicked slates, >= 200 presences
ctr_all = rate_rank(gclk1, gshow1, 50)          # round-1 CTR, >= 50 shows (what one rival appears to use)
RULES = {
    'ours (submitted)': lambda r: r['ours'],
    'top r1 clicks, valid at row': lambda r: top_valid(gclk1, r['t']),
    '2nd r1 clicks, valid at row': lambda r: top_valid(gclk1, r['t'], 1),
    '3rd r1 clicks, valid at row': lambda r: top_valid(gclk1, r['t'], 2),
    'top r1 clicks, valid whole round': lambda r: top_valid(gclk1, r['t'], 0, full),
    'top clicks of r1-NEW users, valid at row': lambda r: top_valid(nclk1, r['t']),
    'top clicks of r1-NEW users, valid whole round': lambda r: top_valid(nclk1, r['t'], 0, full),
    'top first-event clicks of r1-new users': lambda r: top_valid(fclk, r['t']),
    'top no-prior-click-user clicks': lambda r: top_valid(c0clk, r['t']),
    'top win|present among r1-new (>=200)': lambda r: top_valid(ctr_new, r['t']),
    'top r1 CTR (>=50 shows)': lambda r: top_valid(ctr_all, r['t']),
}


def user_rule(feat, sign=1, glob=None):
    def pick(r):
        F = r['F']
        if not len(F): return None
        s = sign * F[:, fi[feat]] + (1e-6 * np.array([glob[i] for i in r['cands']]) if glob else 0)
        return r['cands'][int(np.argmax(s))]
    return pick


URULES = {
    "user's most-shown valid item": user_rule('shows'),
    "user's most recently shown": user_rule('age_show', -1),
    "user's seen item, fewest shows": user_rule('shows', -1),
    "user's seen item, top r1 clicks": user_rule('gclk'),
    "user's seen item, top r1 CTR": user_rule('gctr'),
    "user's seen item, most blank exposures": user_rule('blank'),
    "user's seen item, most skips": user_rule('skips'),
}
half = np.array([r['half'] for r in RS]); B = Boot(np.array([r['user'] for r in RS]))
for seg, rules in (('new', RULES), ('nopast', {**RULES, **URULES})):
    mask = np.array([r['seg'] == seg for r in RS])
    base = evaluate(RS, RULES['ours (submitted)'], mask=mask)
    print(f'\n=== {seg}: {mask.sum()} clicked slates ({mask.mean() * 100:.2f} % of clicked rows). ours {base["lb"]:.2f}')
    print(f'{"rule":>46} {"on%":>6} {"win|on":>7} {"LB":>6} {"d vs ours":>9} {"se":>5} {"LB h0":>6} {"LB h1":>6}  LB by day 0..4 | total-score gain (LB)')
    for nm, p in rules.items():
        e = evaluate(RS, p, mask=mask); dpt, dse = B.diff(e['wv'], base['wv'], mask)
        days = ' '.join(f'{e["wv"][mask & np.array([int(r["day"]) == k for r in RS])].mean() * 100:5.1f}' for k in range(5))
        print(f'{nm:>46} {e["on"]:6.1f} {e["win_on"]:7.2f} {e["lb"]:6.2f} {dpt:+9.2f} {dse:5.2f} {e["wv"][mask & (half == 0)].mean() * 100:6.2f} {e["wv"][mask & (half == 1)].mean() * 100:6.2f}  {days} | {dpt * mask.mean():+.2f}')
    # oracle by day: best single item per day (not a priori; reference)
    best = 0
    for k in range(5):
        mk_ = mask & np.array([int(r['day']) == k for r in RS]); cnt = collections.Counter(r['win'] for j, r in enumerate(RS) if mk_[j])
        best += cnt.most_common(1)[0][1]
    print(f'{"[reference] best single item per day, hindsight":>46} {"":>6} {"":>7} {best / mask.sum() * 100:6.2f}')
