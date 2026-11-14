"""Vector 1: new-user rule. Which ranking of the previous period transfers best (pre -> round 1, round 1 -> round 2),
fallback order (k-th valid item), and the round-3 candidate list from round-2 labels."""
import collections, numpy as np, pandas as pd
from common import *
D = load()


def rankings(H, prev0, end):
    """H: events sorted (u, ts, items, c). Returns dict name -> ordered item list (top 30)."""
    first = {}; nclk = collections.Counter()
    C = {k: collections.Counter() for k in ['last_round', 'last_day', 'last_2d', 'all_time', 'last_7d', 'new_in_last_round', 'cold_state_last_round',
                                             'first_event_last_round', 'last_day_cold_state']}
    shows = collections.Counter(); cold_show = collections.Counter()
    for u, ts, items, c in H:
        isfirst = u not in first
        first.setdefault(u, ts)
        cold = nclk[u] == 0
        if ts >= prev0:
            for i in items:
                shows[i] += 1
                if cold: cold_show[i] += 1
        if isinstance(c, str):
            C['all_time'][c] += 1
            if ts >= end - 7 * DAY: C['last_7d'][c] += 1
            if ts >= prev0:
                C['last_round'][c] += 1
                if first[u] >= prev0: C['new_in_last_round'][c] += 1
                if cold: C['cold_state_last_round'][c] += 1
                if isfirst: C['first_event_last_round'][c] += 1
            if ts >= end - DAY:
                C['last_day'][c] += 1
                if cold: C['last_day_cold_state'][c] += 1
            if ts >= end - 2 * DAY: C['last_2d'][c] += 1
            nclk[u] += 1
    R = {k: [i for i, _ in v.most_common(30)] for k, v in C.items()}
    # rate-type rankings (need mass exposure)
    lr = C['last_round']
    R['ctr_last_round_shows>=1000'] = sorted([i for i in shows if shows[i] >= 1000], key=lambda i: -lr[i] / shows[i])[:30]
    R['ctr_last_round_shows>=50'] = sorted([i for i in shows if shows[i] >= 50], key=lambda i: -lr[i] / shows[i])[:30]
    R['cold_ctr_shows>=300'] = sorted([i for i in cold_show if cold_show[i] >= 300], key=lambda i: -C['cold_state_last_round'][i] / cold_show[i])[:30]
    return R, C, shows


def evalrank(rows, rank, CV, k=1, drop=()):
    on = []; win = []
    for t, items, c in zip(rows.timestamp, rows['items'], rows.clicked):
        v = [i for i in rank if i not in drop and i in CV and CV[i][0] <= t < CV[i][1]]
        it = v[k - 1] if len(v) >= k else None
        on.append(it in items); win.append(it == c)
    return np.array(on), np.array(win)


for R, prev0 in ((1, PRE0), (2, R1_0)):
    d = D[R]; H = d['FB']; W = d['W']; CV = d['CV']
    hu = set(e[0] for e in H); xp = d['xp']
    rows = xp[xp.clk & ~xp.user_id.isin(hu)]
    allnew = xp[~xp.user_id.isin(hu)]
    print(f'\n===== target round {R}: new users {allnew.user_id.nunique()}, rows {len(allnew)} ({len(allnew)/len(xp):.3f}), clicked slates {len(rows)} ({len(rows)/xp.clk.sum():.4f} of clicked); click rate new {allnew.clk.mean():.3f} vs known {xp[xp.user_id.isin(hu)].clk.mean():.3f}; mean slate {rows["items"].map(len).mean():.2f}')
    RK, C, shows = rankings(H, prev0, W[0])
    # item table on new-user clicked slates
    pres = collections.Counter(i for s in rows['items'] for i in s); wins = collections.Counter(rows.clicked)
    print('items on new-user clicked slates (presence>=3%): item, presence%, win|present%, valid_to day, rank under [last_round,last_day,all_time,new_in_last_round,cold_state,ctr>=1000]')
    for i, p in pres.most_common(12):
        if p < 0.03 * len(rows): continue
        rk = [(RK[k].index(i) + 1 if i in RK[k] else '-') for k in ['last_round', 'last_day', 'all_time', 'new_in_last_round', 'cold_state_last_round', 'ctr_last_round_shows>=1000']]
        print(f'   {sh(i)} pres {100*p/len(rows):5.1f} win|pres {100*wins[i]/p:5.1f} vt_day {(CV[i][1]-W[0])/DAY:4.2f} clicks_last_round {C["last_round"][i]} shows {shows[i]} ranks {rk}')
    print(f'{"ranking":>30} | k=1: on%  win|on   LB (se)  h0/h1 | k=2: on% LB | k=3: on% LB | by day LB k=1 | top-3 valid at start')
    for nm, rank in RK.items():
        res = []
        for k in (1, 2, 3):
            on, win = evalrank(rows, rank, CV, k); res.append((on, win))
        on, win = res[0]
        lb, se = boot_se(rows.user_id.values, win, np.ones(len(rows)))
        h = [100 * win[(rows.half == x).values].mean() for x in (0, 1)]
        byd = [round(100 * win[(rows.day == x).values].mean(), 1) for x in range(5)]
        v0 = [sh(i) for i in rank if i in CV and CV[i][0] <= W[0] < CV[i][1]][:3]
        print(f'{nm:>30} | {100*on.mean():5.1f} {100*win.sum()/max(on.sum(),1):5.1f} {lb:6.2f} ({se:.2f}) {h[0]:.1f}/{h[1]:.1f} | {100*res[1][0].mean():5.1f} {100*res[1][1].mean():5.2f} | {100*res[2][0].mean():5.1f} {100*res[2][1].mean():5.2f} | {byd} | {v0}')
    # scenarios on the last_round ranking
    rank = RK['last_round']
    top_valid = [i for i in rank if i in CV][:4]
    print('scenario: item missing from the catalogue (last_round ranking, k=1 after dropping):')
    for drop in [(), tuple(top_valid[:1]), tuple(top_valid[1:2]), tuple(top_valid[:2])]:
        on, win = evalrank(rows, rank, CV, 1, drop)
        lb, se = boot_se(rows.user_id.values, win, np.ones(len(rows)))
        print(f'   drop {[sh(i) for i in drop]}: on {100*on.mean():5.1f}  win|on {100*win.sum()/max(on.sum(),1):5.1f}  LB {lb:.2f} ({se:.2f})')
    # only whole-round-valid items
    wr = [i for i in rank if i in CV and CV[i][1] >= W[1] and CV[i][0] <= W[0]]
    on, win = evalrank(rows, wr, CV, 1); print(f'   restricted to items valid the whole round: on {100*on.mean():.1f} LB {100*win.mean():.2f}')
    # how many of the top-10 expire in the round, and when
    print('   top-10 last_round: valid_to day', [(sh(i), round((CV[i][1] - W[0]) / DAY, 2) if i in CV else 'not in cat') for i in rank[:10]])
    # share of new-user clicked slates by slate size and win of rule
    on, win = evalrank(rows, rank, CV, 1)
    sz = rows['items'].map(len).values
    print('   k=1 by slate size (n, win%):', [(s, int((sz == s).sum()), round(100 * win[sz == s].mean(), 1)) for s in sorted(set(sz)) if (sz == s).sum() > 50])
    # row index within user
    ridx = allnew.sort_values('timestamp').groupby('user_id').cumcount().reindex(rows.index).values
    print('   k=1 by user row index 0,1-2,3-5,6-9,10-14:', [round(100 * win[(ridx >= a) & (ridx <= b)].mean(), 1) for a, b in [(0, 0), (1, 2), (3, 5), (6, 9), (10, 14)]])

# ---- round 3 candidates: history through the end of round 2
d = D[2]; xp = d['xp']; CV = d['CV']; W = d['W']
H3 = sorted(d['FB'] + [(u, int(t), tuple(s), c if isinstance(c, str) else None) for u, t, s, c in zip(xp.user_id, xp.timestamp, xp['items'], xp.clicked) if isinstance(s, list)], key=lambda e: e[1])
RK, C, shows = rankings(H3, R2_0, R3_0)
print('\n===== round-3 candidates (history = feedback + round-2 labels). alive = valid_to == end of round 2 in the round-2 catalogue')
for nm, rank in RK.items():
    print(f'{nm:>30}:', [(sh(i), C['last_round'][i], 'alive' if i in CV and CV[i][1] >= W[1] else 'EXPIRED') for i in rank[:6]])
print('new users of round 2: their clicks by day (top-4 items share of new-user clicks):')
hu = set(e[0] for e in d['FB']); nw = xp[xp.clk & ~xp.user_id.isin(hu)]
for day in range(5):
    cc = collections.Counter(nw[nw.day == day].clicked); n = sum(cc.values())
    print('   day', day, n, [(sh(i), round(100 * v / n, 1)) for i, v in cc.most_common(4)])
print('ALL users round 2: clicks by day top-4 share:')
ac = xp[xp.clk]
for day in range(5):
    cc = collections.Counter(ac[ac.day == day].clicked); n = sum(cc.values())
    print('   day', day, n, [(sh(i), round(100 * v / n, 1)) for i, v in cc.most_common(4)])
