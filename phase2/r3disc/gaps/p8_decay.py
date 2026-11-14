"""Probe 8: regime-robust variants of the exposure-corrected rule: per-round and time-decayed clicks / misses.
score = sum_clicks w(age) - lam * sum_misses w(age), w = 0.5^(age/hl); and round-split weights.
Run on realised round 2 (history = feedback) and on the emulations T = 1, 2, 3."""
import pickle, sys
from load import *
d = load(); R = d['R']; FB = d['FB']; cat = d['cat']
CV = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
ev2 = [(r.user_id, r.timestamp, r.items, r.clicked if isinstance(r.clicked, str) else None) for r in R.itertuples()]
HLS = (2.0, 4.0, 8.0)

def tables(hist, hist_end, last_start):
    U = collections.defaultdict(dict)
    for u, ts, items, c in hist:
        st = U[u]; age = (hist_end - ts) / DAY; per = 2 if ts >= last_start else (1 if ts >= R1_0 else 0)
        if per == 2 and last_start == R1_0: per = 1
        for it in items:
            s = st.get(it)
            if s is None: s = st[it] = dict(n=[0, 0, 0], m=[0, 0, 0], dn=[0.0] * len(HLS), dm=[0.0] * len(HLS), last=0, since=0)
            if it == c:
                s['n'][per] += 1; s['last'] = ts; s['since'] = 0
                for k, hl in enumerate(HLS): s['dn'][k] += 0.5 ** (age / hl)
            else:
                s['m'][per] += 1; s['since'] += 1
                for k, hl in enumerate(HLS): s['dm'][k] += 0.5 ** (age / hl)
    return U

def run(hist, hist_end, last_start, rows, title):
    U = tables(hist, hist_end, last_start)
    C = rows[rows.clicked.notna()]
    rules = {'mode2': lambda s: sum(s['n'])}
    for lam in (0.1, 0.2, 0.3): rules[f'n - {lam}*miss'] = lambda s, lam=lam: sum(s['n']) - lam * sum(s['m'])
    for k, hl in enumerate(HLS):
        for lam in (0.0, 0.1, 0.2, 0.3): rules[f'decay hl={hl}d: dn - {lam}*dm'] = lambda s, k=k, lam=lam: s['dn'][k] - lam * s['dm'][k]
    for lam in (0.1, 0.2, 0.3):
        rules[f'n - {lam}*miss(pre+r1 only)'] = lambda s, lam=lam: sum(s['n']) - lam * (s['m'][0] + s['m'][1])
        rules[f'n - {lam}*miss(latest round only)'] = lambda s, lam=lam: sum(s['n']) - lam * s['m'][2 if last_start > R1_0 else 1]
    for wl in (2.0, 3.0):
        for lam in (0.1, 0.2): rules[f'latest round x{wl}: n - {lam}*miss'] = lambda s, wl=wl, lam=lam: (s['n'][0] + s['n'][1] + wl * s['n'][2]) - lam * (s['m'][0] + s['m'][1] + wl * s['m'][2])
    for a in (2.0, 4.0, 8.0): rules[f'n/(shows+{a})'] = lambda s, a=a: sum(s['n']) / (sum(s['n']) + sum(s['m']) + a)
    for lam, k in ((0.1, 0.25), (0.2, 0.25), (0.1, 0.1)): rules[f'(n - {lam}*miss)/(1+{k}*since)'] = lambda s, lam=lam, k=k: (sum(s['n']) - lam * sum(s['m'])) / (1 + k * s['since']) if sum(s['n']) - lam * sum(s['m']) > 0 else sum(s['n']) - lam * sum(s['m'])
    names = list(rules); wins = {n: [] for n in names}; ons = {n: [] for n in names}; picks = {n: [] for n in names}; users = []; halves = []
    for r in C.itertuples():
        st = U.get(r.user_id, {}); t = r.timestamp
        past = [i for i, s in st.items() if sum(s['n']) > 0 and i in CV and CV[i][0] <= t < CV[i][1]]
        if not past: continue
        users.append(r.user_id); halves.append(r.half)
        for n in names:
            f = rules[n]; p = max(past, key=lambda i: (f(st[i]), st[i]['last']))
            wins[n].append(p == r.clicked); ons[n].append(p in r.items); picks[n].append(p)
    B = Boot(np.array(users)); N = len(users); one = np.ones(N); hv = np.array(halves)
    base = np.array(wins['mode2'], float); bp = picks['mode2']
    print(f'\n=== {title}: warm clicked rows {N}; mode2 LB {base.mean() * 100:.2f}')
    print(f'{"rule":>40} {"on%":>6} {"win|on":>7} {"LB":>6} {"dLB":>6} {"se":>5} {"h0":>6} {"h1":>6} {"differs%":>8} {"EST":>6}  differing&on: rule vs mode')
    for n in names:
        w = np.array(wins[n], float); o = np.array(ons[n], bool); dif = np.array([a != b for a, b in zip(picks[n], bp)])
        pt, se = B.diff(w, base, one); don = dif & o; doff = dif & ~o
        wr = w[don].mean() if don.sum() else 0
        est = pt + 0.8 * wr * doff.sum() / N * 100       # off-slate picks valued at 0.8 x win rate of the differing on-slate picks
        print(f'{n:>40} {o.mean() * 100:6.1f} {w[o].mean() * 100:7.2f} {w.mean() * 100:6.2f} {pt:+6.2f} {se:5.2f} {(w - base)[hv == 0].mean() * 100:+6.2f} {(w - base)[hv == 1].mean() * 100:+6.2f} '
              f'{dif.mean() * 100:8.1f} {est:+6.2f}   on {don.sum() / max(dif.sum(), 1) * 100:5.1f}%  {wr * 100:5.1f} vs {base[don].mean() * 100 if don.sum() else 0:5.1f}')

which = sys.argv[1] if len(sys.argv) > 1 else 'all'
if which in ('all', 'r2'): run(FB, W0, R1_0, R, 'REALISED round 2 (history = feedback)')
if which != 'r2':
    for T in (1, 2, 3):
        cut = W0 + T * DAY
        run(sorted(FB + [e for e in ev2 if e[1] < cut], key=lambda e: e[1]), cut, W0, R[R.timestamp >= cut], f'EMULATION T = day {T} (history = feedback + round-2 events before T)')
