"""Vectors 3, 4, 5: field model / agreement classes, edge by time within the round and staleness, expiry mid-round."""
import collections, sys, numpy as np, pandas as pd
from common import *
from warm import *
D = load(); d = D[2]; CV = d['CV']


def se_diff(df, a, b):
    m, s = boot_se(df.user.values, df[a].astype(float) - df[b].astype(float), np.ones(len(df)))
    return f'{m:+.2f} ({s:.2f})'


def pct(x): return f'{100*np.mean(x):.1f}' if len(x) else '-'


TABS = {}
for T in (0, 1, 2, 3):
    R, st = table(d, T); TABS[T] = R
    R.to_pickle(f'{HERE}/tab_T{T}.pkl')
    wc = R[(R.seg == 'warm') & R.clk]; w = R[R.seg == 'warm']; allc = R[R.clk]
    print(f'\n================ T={T} ({"realised: state = round-2 feedback" if T==0 else f"emulation: state += round-2 events before day {T}"}) rows {len(R)}, clicked {len(allc)}; warm clicked {len(wc)} ({100*len(wc)/len(allc):.1f}%), cold {100*((R.seg=="cold")&R.clk).sum()/len(allc):.2f}%, new {100*((R.seg=="new")&R.clk).sum()/len(allc):.2f}%')
    print('[V3] rule levels on warm clicked rows (LB, on-slate%):', {k: (round(100 * wc[k + '_w'].mean(), 2), round(100 * wc[k + '_on'].mean(), 1)) for k in RULES}, 'ours', round(100 * wc.ours_w.mean(), 2))
    print('[V3] edge vs a rival playing X on warm clicked rows (LB diff, user-bootstrap SE):  D-m2', se_diff(wc, 'D_w', 'm2_w'), '| R1-m2', se_diff(wc, 'R1_w', 'm2_w'), '| D-R1', se_diff(wc, 'D_w', 'R1_w'), '| A-m2', se_diff(wc, 'A_w', 'm2_w'))
    for a, b in (('D', 'm2'), ('R1', 'm2'), ('D', 'R1')):
        df = wc[wc[a] != wc[b]]; both = df[df[a + '_on'] & df[b + '_on']]
        print(f'     {a} != {b}: {100*len(df)/len(wc):.1f}% of warm clicked rows ({100*(w[a]!=w[b]).mean():.1f}% of all warm rows); {a} on slate {pct(df[a+"_on"])}%, {b} on slate {pct(df[b+"_on"])}%; both on: n {len(both)}, {a} wins {pct(both[a+"_w"])} vs {b} {pct(both[b+"_w"])}; neither wins {pct(~(both[a+"_w"]|both[b+"_w"]))}')
    agree = wc[(wc.D == wc.m2) & (wc.R1 == wc.m2)]
    print(f'     all three agree: {100*len(agree)/len(wc):.1f}% of warm clicked rows, pick wins {pct(agree.m2_w)}%, mean slate {agree.n_slate.mean():.2f}; slate size 1 share {pct(agree.n_slate==1)}%')
    print('     D pick by slate size (n, win%):', [(k, len(g), round(100 * g.D_w.mean(), 1)) for k, g in wc.groupby(wc.n_slate.clip(upper=6))])
    # V4: by day / horizon, staleness
    print('[V4] by day: n, m2 LB, D LB, D-m2, D on%, D!=m2 share')
    for day, g in wc.groupby('day'):
        print(f'     day {day} (horizon {day-T}): n {len(g)} m2 {pct(g.m2_w)} D {pct(g.D_w)} D-m2 {se_diff(g,"D_w","m2_w")} R1-m2 {se_diff(g,"R1_w","m2_w")} D on {pct(g.D_on)} differ {pct(g.D!=g.m2)}')
    print('[V4] by user staleness at the state cut (days since the user\'s last feedback event):')
    for lo, hi in [(0, 0.5), (0.5, 1), (1, 2), (2, 5), (5, 99)]:
        g = wc[(wc.stale_d >= lo) & (wc.stale_d < hi)]
        if len(g) > 100: print(f'     stale [{lo},{hi}) d: n {len(g)} ({100*len(g)/len(wc):.1f}%) m2 {pct(g.m2_w)} D {pct(g.D_w)} D-m2 {se_diff(g,"D_w","m2_w")} R1-m2 {se_diff(g,"R1_w","m2_w")} differ {pct(g.D!=g.m2)}')
    print('[V4] by age of the last click on the m2 pick (days before the cut) x day group: m2 win% / D win% (n)')
    for lo, hi in [(0, 1), (1, 2), (2, 5), (5, 99)]:
        ln = f'     age [{lo},{hi}):'
        for dl, dh in [(T, T + 1), (T + 1, 3), (3, 5)]:
            g = wc[(wc.m2_age >= lo) & (wc.m2_age < hi) & (wc.day >= dl) & (wc.day < dh)]
            if len(g) > 80: ln += f'  days[{dl},{dh}) {pct(g.m2_w)}/{pct(g.D_w)} ({len(g)})'
        print(ln)
    print('[V4] by exposures since last click on the m2 pick: since, n, m2 win, D win')
    print('    ', [(k, len(g), pct(g.m2_w), pct(g.D_w)) for k, g in wc.groupby(wc.m2_since.clip(upper=8))])
    # V5: expiry mid-round
    kn = R[R.seg != 'new']
    hadfav = kn[kn.fav0.notna()]
    ex = hadfav[~hadfav.fav0_valid]
    print(f'[V5] rows of users with a valid favourite at the cut: {len(hadfav)}; favourite expired by the row: {len(ex)} ({100*len(ex)/len(hadfav):.2f}%), users {ex.user.nunique()} of {hadfav.user.nunique()}; by day', (100 * (~hadfav.fav0_valid).groupby(hadfav.day).mean()).round(2).tolist())
    exw = ex[(ex.seg == 'warm') & ex.clk]; exc = ex[(ex.seg == 'cold')]
    print(f'     after expiry: still warm (next-best past click) {100*(ex.seg=="warm").mean():.1f}% of those rows, became cold {100*(ex.seg=="cold").mean():.1f}%')
    if len(exw):
        print(f'     next-best after expiry, clicked rows n {len(exw)} ({100*len(exw)/len(allc):.2f}% of all clicked): m2 on {pct(exw.m2_on)} win {pct(exw.m2_w)}; D on {pct(exw.D_on)} win {pct(exw.D_w)}; ours {pct(exw.ours_w)}')
    # before-expiry rows of the same users
    exu = set(ex.user); be = hadfav[hadfav.user.isin(exu) & hadfav.fav0_valid & hadfav.clk & (hadfav.seg == 'warm')]
    oth = wc[~wc.user.isin(exu)]
    print(f'     same users BEFORE expiry: n {len(be)} m2 win {pct(be.m2_w)} (users without expiry: {pct(oth.m2_w)}); click rate after expiry {pct(ex.clk)} vs before {pct(hadfav[hadfav.user.isin(exu) & hadfav.fav0_valid].clk)}')
    # cost if the pipeline did NOT switch at expiry = lose the next-best wins
    if len(exw): print(f'     cost of NOT switching at expiry (offer scores 0): {100*exw.m2_w.sum()/len(allc):.2f} points of total; cost of expiry itself vs no-expiry users: {100*len(exw)/len(allc)*(oth.m2_w.mean()-exw.m2_w.mean()):.2f}')
    if T == 0:
        # our submitted offers: valid at row? equal to fav0 before/after expiry
        ok = [o in CV and CV[o][0] <= t < CV[o][1] for o, t in zip(R.ours, R.t)]
        print(f'     PIPELINE CHECK (submitted round-2 offers): valid at row time {100*np.mean(ok):.3f}%; on rows after the favourite expired, our offer == expired favourite: {int((ex.ours==ex.fav0).sum())} of {len(ex)}; before expiry ours == favourite {pct(hadfav[hadfav.user.isin(exu)&hadfav.fav0_valid].ours==hadfav[hadfav.user.isin(exu)&hadfav.fav0_valid].fav0)}%')
        # favourite expired BEFORE the round (not in catalogue at all)
        gone = kn[kn.fav_all.notna() & ~kn.fav_all_incat]
        print(f'     users whose all-time favourite is not in the round catalogue: rows {len(gone)} ({100*len(gone)/len(R):.2f}% of rows), of which warm {100*(gone.seg=="warm").mean():.1f}% cold {100*(gone.seg=="cold").mean():.1f}%; warm clicked m2 win {pct(gone[(gone.seg=="warm")&gone.clk].m2_w)} vs other warm {pct(wc[wc.fav_all_incat].m2_w)}')
