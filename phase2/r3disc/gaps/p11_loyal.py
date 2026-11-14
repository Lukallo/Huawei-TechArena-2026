"""Probe 11: loyalty-aware warm rules: click counts decayed per later click of the user (gamma^k), last-K-click modes, combined with exposure terms.
Regimes: realised round 2 and emulations T = 1..4. dLB vs mode2 on warm clicked rows (off-slate = loss)."""
import pickle, sys
from load import *
d = load(); R = d['R']; FB = d['FB']; cat = d['cat']
CV = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
ev2 = [(r.user_id, r.timestamp, r.items, r.clicked if isinstance(r.clicked, str) else None) for r in R.itertuples()]
GAM = (0.8, 0.9, 0.95)

def tables(hist):
    ue = collections.defaultdict(list)
    for u, ts, items, c in hist: ue[u].append((ts, items, c))
    U = {}
    for u, ev in ue.items():
        st = {}; clicks = [c for _, _, c in ev if isinstance(c, str)]; nc = len(clicks); k = 0
        for ts, items, c in ev:
            for it in items:
                s = st.get(it)
                if s is None: s = st[it] = dict(n=0, m=0, since=0, last=0, g=[0.0] * len(GAM), lastk={3: 0, 5: 0, 8: 0})
                if it == c:
                    s['n'] += 1; s['since'] = 0; s['last'] = ts; later = nc - 1 - k
                    for j, gm in enumerate(GAM): s['g'][j] += gm ** later
                    for K in s['lastk']:
                        if later < K: s['lastk'][K] += 1
                else: s['m'] += 1; s['since'] += 1
            if isinstance(c, str): k += 1
        U[u] = st
    return U

def rules():
    r = {'mode2': lambda s: s['n'], 'D (n-0.1m)/(1+0.1since)': lambda s: (s['n'] - 0.1 * s['m']) / (1 + 0.1 * s['since']) if s['n'] > 0.1 * s['m'] else s['n'] - 0.1 * s['m']}
    for K in (3, 5, 8): r[f'mode of last {K} clicks (then n)'] = lambda s, K=K: s['lastk'][K] + 1e-3 * s['n']
    for j, gm in enumerate(GAM):
        r[f'g{gm}: decayed clicks'] = lambda s, j=j: s['g'][j]
        r[f'g{gm}: dc - 0.1*miss'] = lambda s, j=j: s['g'][j] - 0.1 * s['m']
        r[f'g{gm}: dc/(1+0.1since)'] = lambda s, j=j: s['g'][j] / (1 + 0.1 * s['since'])
    r['0.5*n + 0.5*g0.9 - 0.1*miss'] = lambda s: 0.5 * s['n'] + 0.5 * s['g'][1] - 0.1 * s['m']
    return r

def run(hist, rows, title, out):
    U = tables(hist); RL = rules(); names = list(RL)
    wins = {n: [] for n in names}; ons = {n: [] for n in names}; pk = {n: [] for n in names}; users = []; hv = []
    for r in rows[rows.clicked.notna()].itertuples():
        st = U.get(r.user_id, {}); t = r.timestamp
        past = [i for i, s in st.items() if s['n'] > 0 and i in CV and CV[i][0] <= t < CV[i][1]]
        if not past: continue
        users.append(r.user_id); hv.append(r.half)
        for n in names:
            f = RL[n]; p = max(past, key=lambda i: (f(st[i]), st[i]['last'])); wins[n].append(p == r.clicked); ons[n].append(p in r.items); pk[n].append(p)
    B = Boot(np.array(users)); N = len(users); base = np.array(wins['mode2'], float); hv = np.array(hv)
    print(f'\n=== {title}: warm clicked rows {N}; mode2 LB {base.mean() * 100:.2f}')
    for n in names:
        w = np.array(wins[n], float); o = np.array(ons[n], bool); dif = np.array([a != b for a, b in zip(pk[n], pk['mode2'])]); don = dif & o
        pt, se = B.diff(w, base, np.ones(N)); out[n].append((pt, se))
        print(f'{n:>34} on {o.mean() * 100:5.1f} LB {w.mean() * 100:6.2f} dLB {pt:+5.2f} ({se:.2f}) halves {(w - base)[hv == 0].mean() * 100:+5.2f}/{(w - base)[hv == 1].mean() * 100:+5.2f} '
              f'differs {dif.mean() * 100:4.1f}% on {don.sum() / max(dif.sum(), 1) * 100:5.1f}%: {w[don].mean() * 100 if don.sum() else 0:4.1f} vs {base[don].mean() * 100 if don.sum() else 0:4.1f}')

out = collections.defaultdict(list)
run(FB, R, 'REALISED round 2 (history = feedback)', out)
for T in (1, 2, 3, 4):
    cut = W0 + T * DAY
    run(sorted(FB + [e for e in ev2 if e[1] < cut], key=lambda e: e[1]), R[R.timestamp >= cut], f'EMULATION T = day {T}', out)
print('\n=== SUMMARY dLB (se): realised | T=1 | T=2 | T=3 | T=4')
for n, v in out.items(): print(f'{n:>34} ' + ' | '.join(f'{a:+5.2f} ({b:.2f})' for a, b in v))
