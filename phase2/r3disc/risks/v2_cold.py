"""Vector 2: known users without a valid past click (cold), and stale warm users (last event >= 5 days before the round).
Realised round 2, state = round-2 feedback. Exact on-slate; LB = off-slate counted as loss."""
import collections, numpy as np, pandas as pd
from common import *
from warm import *
D = load(); d = D[2]; CV = d['CV']; xp = d['xp'].set_index('rowid'); H = d['FB']
R = pd.read_pickle(f'{HERE}/tab_T0.pkl')
st, last_ev, nev = user_state(H)
gl = collections.Counter(e[3] for e in H if e[3] and e[1] >= R1_0); gs = collections.Counter(i for e in H if e[1] >= R1_0 for i in e[2])
ga = collections.Counter(e[3] for e in H if e[3]); gsa = collections.Counter(i for e in H for i in e[2])
rank = [i for i, _ in gl.most_common(300)]
# co-click: item -> users who clicked it; user -> valid clicks (last round)
iu = collections.defaultdict(set); uc = collections.defaultdict(collections.Counter)
for u, ts, items, c in H:
    if c: iu[c].add(u); uc[u][c] += 1


def valid(i, t): return i in CV and CV[i][0] <= t < CV[i][1]


def ev(df, pick, label):
    on = []; w = []
    for r in df.itertuples():
        it = pick(r); s = xp.at[r.rowid, 'items']
        on.append(it in s); w.append(it == r.win_item)
    on = np.array(on); w = np.array(w)
    lb, se = boot_se(df.user.values, w, np.ones(len(df)))
    print(f'   {label:>58}: on {100*on.mean():5.1f}  win|on {100*w.sum()/max(on.sum(),1):5.1f}  LB {lb:5.2f} ({se:.2f})  h0/h1 {100*w[(df.half==0).values].mean():.1f}/{100*w[(df.half==1).values].mean():.1f}')
    return w


def p_new(r): return next((i for i in rank if valid(i, r.t)), None)
def p_unseen(k):
    def f(r):
        su = st.get(r.user, {})
        return next((i for i in rank if valid(i, r.t) and su.get(i, [0, 0])[1] < k), None)
    return f
def p_coclick(r):
    su = st.get(r.user, {}); mine = [i for i in su if su[i][0] > 0]
    sc = collections.Counter()
    for i in mine:
        for v in iu[i]:
            if v == r.user: continue
            for j, n in uc[v].items():
                if j not in mine and valid(j, r.t): sc[j] += 1
    if not sc: return p_unseen(1)(r)
    return max(sc, key=lambda j: (sc[j], gl[j]))
def p_seen_least_miss(r):
    su = st.get(r.user, {}); c = [i for i in su if valid(i, r.t)]
    return max(c, key=lambda i: (-su[i][1], gl[i])) if c else p_new(r)
def p_ctr_unseen(r):
    su = st.get(r.user, {})
    c = [i for i in rank[:60] if valid(i, r.t) and i not in su]
    return max(c, key=lambda i: (gl[i] + 1) / (gs[i] + 20)) if c else None


cold = R[(R.seg == 'cold')]; cc = cold[cold.clk]
print(f'COLD (known, no valid past click): rows {len(cold)} ({100*len(cold)/len(R):.2f}%), users {cold.user.nunique()}, click rate {100*cold.clk.mean():.1f}%, clicked rows {len(cc)} ({100*len(cc)/R.clk.sum():.2f}% of clicked)')
print(f'  never clicked anything: rows {int(cold.never_clicked.sum())}, clicked {int(cc.never_clicked.sum())}; had clicks, none valid now: rows {int((~cold.never_clicked).sum())}, clicked {int((~cc.never_clicked).sum())}')
print(f'  of the expired-click rows: favourite never in the round catalogue {100*(~cold[~cold.never_clicked].fav_all_incat).mean():.1f}%, expired mid-round {100*cold[~cold.never_clicked].fav_all_incat.mean():.1f}%; cold rows by day', cold.day.value_counts().sort_index().tolist())
print(f'  mean slate size {cc.n_slate.mean():.2f}; size-1 share {100*(cc.n_slate==1).mean():.1f}%')
for nm, g in (('ALL cold', cc), ('never clicked', cc[cc.never_clicked]), ('expired clicks', cc[~cc.never_clicked])):
    print(f' [{nm}] n {len(g)}')
    if len(g) < 30: continue
    ev(g, lambda r: r.ours, 'ours as submitted (lane-A model)')
    ev(g, p_new, 'new-user item (top last-round clicks valid now)')
    ev(g, p_unseen(1), 'top last-round clicks never shown to this user')
    ev(g, p_unseen(3), 'top last-round clicks shown < 3 times to this user')
    ev(g, p_ctr_unseen, 'top smoothed CTR (top-60 by clicks) never shown')
    ev(g, p_coclick, 'co-click substitute (users who clicked my items)')
    ev(g, p_seen_least_miss, 'valid item shown to the user the fewest times')
    pres = collections.Counter(i for rid in g.rowid for i in xp.at[rid, 'items']); wins = collections.Counter(g.win_item)
    print('     most present items: (item, presence%, win|present%, last-round click rank)', [(sh(i), round(100 * p / len(g), 1), round(100 * wins[i] / p, 1), rank.index(i) + 1 if i in rank else '-') for i, p in pres.most_common(6)])
    print('     hindsight best single item:', max(((sh(i), round(100 * wins[i] / len(g), 1)) for i in wins), key=lambda x: x[1]))

# ---- stale warm users
wc = R[(R.seg == 'warm') & R.clk]
stale = wc[wc.stale_d >= 5]
print(f'\nSTALE WARM (last feedback event >= 5 days before the round = pre-round only): clicked rows {len(stale)} ({100*len(stale)/R.clk.sum():.2f}% of clicked), users {stale.user.nunique()}; valid past clicks per row mean {stale.n_valid.mean():.2f}; m2 pick clicks==1 share {100*(stale.m2_n==1).mean():.1f}%')


def tb(key):
    def f(r):
        su = st[r.user]; c = [i for i in su if su[i][0] > 0 and valid(i, r.t)]
        return max(c, key=lambda i: key(su[i], i))
    return f


ev(stale, lambda r: r.m2, 'm2 (clicks, tie most recent)')
ev(stale, lambda r: r.D, 'D')
ev(stale, tb(lambda s, i: (s[0], gl[i])), 'clicks, tie -> global last-round clicks')
ev(stale, tb(lambda s, i: (s[0], (gl[i] + 1) / (gs[i] + 20))), 'clicks, tie -> global last-round smoothed CTR')
ev(stale, tb(lambda s, i: (s[0], (ga[i] + 1) / (gsa[i] + 20))), 'clicks, tie -> global all-time smoothed CTR')
ev(stale, tb(lambda s, i: (s[0], -s[3])), 'clicks, tie -> OLDEST click')
ev(stale, tb(lambda s, i: (s[0] / s[1], s[3])), 'raw clicks/shows, tie recent')
ev(stale, p_new, 'new-user item')
ev(stale, lambda r: r.ours, 'ours as submitted')
for k, g in stale.groupby(stale.n_valid.clip(upper=4)):
    print(f'     valid past clicks {k}: n {len(g)} m2 win {100*g.m2_w.mean():.1f} slate {g.n_slate.mean():.2f}')
# r1-only (new in round 1) users vs r1+pre
pre_u = set(e[0] for e in H if e[1] < R1_0)
for nm, g in (('users new in round 1 (r1 only)', wc[~wc.user.isin(pre_u)]), ('r1 + pre', wc[wc.user.isin(pre_u) & (wc.stale_d < 5)])):
    print(f' {nm}: clicked rows {len(g)} ({100*len(g)/R.clk.sum():.1f}%), m2 {100*g.m2_w.mean():.1f} D {100*g.D_w.mean():.1f} R1 {100*g.R1_w.mean():.1f} differ {100*(g.D!=g.m2).mean():.1f}% slate {g.n_slate.mean():.2f}')
