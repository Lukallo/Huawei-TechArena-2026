"""Round-3 start state, predicted from round-2 input + round-2 labels (= what round-3 feedback should contain).
Assumes every item alive at the end of round 2 is carried over (true for 7,448 / 7,448 items from round 1 to round 2)."""
import collections, json, numpy as np, pandas as pd
from common import *
from warm import *
D = load(); d = D[2]; xp = d['xp']; CV = d['CV']; W = d['W']
H3 = sorted(d['FB'] + [(u, int(t), tuple(s), c if isinstance(c, str) else None) for u, t, s, c in zip(xp.user_id, xp.timestamp, xp['items'], xp.clicked)], key=lambda e: e[1])
st, last_ev, nev = user_state(H3)
alive = set(i for i in CV if CV[i][1] >= W[1])
print('events', len(H3), 'users', len(st), 'events/user max', max(nev.values()), 'q50', np.median(list(nev.values())))
ncl = {u: sum(s[0] for s in su.values()) for u, su in st.items()}
print('clicks per user: max', max(ncl.values()), 'q50/q90/q99', np.percentile(list(ncl.values()), [50, 90, 99]).tolist(), '; users with > 50 clicks (pipeline hist_len = 50):', sum(v > 50 for v in ncl.values()), '; > 40:', sum(v > 40 for v in ncl.values()))
print('distinct displayed items per user q50/q99/max', np.percentile([len(su) for su in st.values()], [50, 99, 100]).tolist())
x2u = set(xp.user_id)
rows = []
for u, su in st.items():
    clicked = [i for i in su if su[i][0] > 0]; val = [i for i in clicked if i in alive]
    r = dict(user=u, in_r2=u in x2u, nclk=ncl[u], seg='warm' if val else 'cold', never=not clicked, last=(R3_0 - last_ev[u]) / DAY)
    if clicked: r['fav_all_alive'] = max(clicked, key=lambda i: sc_m2(su[i])) in alive
    if val:
        for nm, f in RULES.items(): r[nm] = max(val, key=lambda i: f(su[i]))
        s = sorted((su[i][0] for i in val), reverse=True); r['margin'] = s[0] - (s[1] if len(s) > 1 else 0); r['nval'] = len(val)
        r['m2_n'] = su[r['m2']][0]; r['m2_since'] = su[r['m2']][2]
    rows.append(r)
U = pd.DataFrame(rows)
for nm, g in (('all known users', U), ('users in round-2 x_pred', U[U.in_r2]), ('known users NOT in round-2 x_pred', U[~U.in_r2])):
    w = g[g.seg == 'warm']
    print(f'\n[{nm}] n {len(g)}: warm {100*(g.seg=="warm").mean():.1f}%, cold {100*(g.seg=="cold").mean():.1f}% (never clicked {100*g.never.mean():.1f}%, all clicks expired {100*((g.seg=="cold")&~g.never).mean():.1f}%)')
    print(f'   all-time favourite no longer alive: {100*(g.fav_all_alive==False).mean():.1f}% of users')
    print(f'   warm: D != m2 {100*(w.D!=w.m2).mean():.1f}%, R1 != m2 {100*(w.R1!=w.m2).mean():.1f}%, D != R1 {100*(w.D!=w.R1).mean():.1f}%, A != m2 {100*(w.A!=w.m2).mean():.1f}%; top-click margin 0: {100*(w.margin==0).mean():.1f}%, 1: {100*(w.margin==1).mean():.1f}%, >=3: {100*(w.margin>=3).mean():.1f}%; one valid past click only {100*(w.nval==1).mean():.1f}%')
    print(f'   warm: last event age (days before round 3) <1: {100*(w["last"]<1).mean():.1f}%, 1-5: {100*((w["last"]>=1)&(w["last"]<5)).mean():.1f}%, 5-10 (round 1): {100*((w["last"]>=5)&(w["last"]<10)).mean():.1f}%, >=10 (pre-round): {100*(w["last"]>=10).mean():.1f}%')
    for k in ('m2', 'D'):
        vc = w[k].value_counts(normalize=True)
        print(f'   {k} pick concentration: top-5 items', [(sh(i), round(100 * v, 1)) for i, v in vc.head(5).items()], 'distinct picks', w[k].nunique())
# never-clicked users: how many exposures of the top item do they carry (why the new-user rule must not be applied to them)
top = '78e6cd'
tid = next(i for i in alive if i.endswith(top))
nv = U[U.never]
print(f'\nknown users who never clicked: {len(nv)}; shown {top} >= 5 times without a click: {100*np.mean([st[u].get(tid,[0,0])[1]>=5 for u in nv.user]):.1f}%; never shown it: {100*np.mean([tid not in st[u] for u in nv.user]):.1f}%')
print(f'all known users: shown {top} at least once {100*np.mean([tid in su for su in st.values()]):.1f}%, clicked it {100*np.mean([su.get(tid,[0])[0]>0 for su in st.values()]):.1f}%')
# item-level: expiry exposure of the three candidate items for round 3
for suf in ('78e6cd', '3e94ad', '46987b', '77d82a', 'a6caf9'):
    i = next(i for i in CV if i.endswith(suf))
    print(f'  {suf}: alive at end of round 2 {i in alive}; users with D pick = it {int((U.D==i).sum())}, m2 pick {int((U.m2==i).sum())}')
json.dump({'new_user_order_suffix': ['78e6cd', '3e94ad', '46987b', '77d82a', 'a6caf9'], 'expected_feedback_events': len(H3), 'expected_known_users': len(st)}, open(f'{HERE}/expect_r3.json', 'w'))
