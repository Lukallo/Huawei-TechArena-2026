# click rate / win share of an item vs the user's prior exposures to it (real-time state, round-1 pooled events)
import numpy as np, pandas as pd, collections
pd.set_option('display.width', 250)
S = 'C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
ev = pd.read_pickle(S + 'r2policy/ev.pkl'); R0 = 1736380800
rows = []
for u, E in ev.items():
    st = {}  # item -> [nshow, nclk, shows_since_last_click, last_clk_ts, shows_in_round, last_show_ts]
    lastc = None; lastct = 0; k = 0
    for (ts, sl, c, r1, rowid, ours) in E:
        if r1:
            k += 1
            for it in sl:
                d = st.get(it, [0, 0, 0, 0, 0, 0])
                rows.append((u, k, ts - R0, len(sl), it, int(c == it), int(c is not None), d[0], d[1], d[2], (ts - d[3]) / 3600 if d[1] else -1, d[4], int(it == lastc), (ts - lastct) / 3600 if lastc else -1, int(it == ours), (ts - d[5]) / 3600 if d[0] else -1))
        for it in sl:
            d = st.setdefault(it, [0, 0, 0, 0, 0, 0])
            d[0] += 1; d[2] += 1; d[5] = ts
            if r1: d[4] += 1
            if c == it: d[1] += 1; d[2] = 0; d[3] = ts
        if c is not None: lastc = c; lastct = ts
X = pd.DataFrame(rows, columns=['u', 'k', 't', 'size', 'item', 'y', 'anyc', 'nshow', 'nclk', 'since', 'hclk', 'rshow', 'islast', 'hlast', 'ours', 'hshow'])
X.to_pickle('expo.pkl')
def tab(x, by):
    g = x.groupby(by, observed=True).agg(n=('y', 'size'), ctr=('y', 'mean'), slate_clicked=('anyc', 'mean'))
    g['win_share'] = x[x.anyc == 1].groupby(by, observed=True).y.mean(); g['n_clk_slates'] = x[x.anyc == 1].groupby(by, observed=True).size()
    return (g * [1, 100, 100, 100, 1]).round(1)
cb = lambda s: pd.cut(s, [-1, 0, 1, 2, 3, 5, 8, 12, 20, 1000])
print('== NEVER clicked before: by prior exposures'); print(tab(X[X.nclk == 0], cb(X.nshow[X.nclk == 0])).to_string())
P = X[X.nclk > 0]
print('== PREVIOUSLY clicked: by exposures since last click'); print(tab(P, cb(P.since)).to_string())
print('== PREVIOUSLY clicked: by total prior exposures'); print(tab(P, cb(P.nshow)).to_string())
print('== PREVIOUSLY clicked: by click count x exposures since last click (win share on clicked slates, n)')
P = P.assign(nc=P.nclk.clip(upper=5), sb=pd.cut(P.since, [-1, 0, 1, 2, 4, 8, 1000]))
pc = P[P.anyc == 1]
print(pc.pivot_table(index='nc', columns='sb', values='y', aggfunc='mean', observed=True).mul(100).round(1).to_string())
print(pc.pivot_table(index='nc', columns='sb', values='y', aggfunc='size', observed=True).to_string())
print('== ctr same pivot'); print(P.pivot_table(index='nc', columns='sb', values='y', aggfunc='mean', observed=True).mul(100).round(1).to_string())
print('== PREVIOUSLY clicked: hours since last click of the item'); print(tab(P, pd.cut(P.hclk, [0, .5, 2, 6, 12, 24, 48, 96, 240, 1e6])).to_string())
L = X[X.islast == 1]
print('== the user LAST-CLICKED item: by hours since that click'); print(tab(L, pd.cut(L.hlast, [0, .5, 2, 6, 12, 24, 48, 96, 240, 1e6])).to_string())
print('== last-clicked item by exposures since'); print(tab(L, cb(L.since)).to_string())
print('== previously clicked, NOT last-clicked: by exposures since'); N = P[P.islast == 0]; print(tab(N, cb(N.since)).to_string())
print('== slate click rate by hours since user last click'); e = X.drop_duplicates(['u', 'k']); print(e.groupby(pd.cut(e.hlast, [-2, 0, .5, 2, 6, 12, 24, 48, 96, 240, 1e6]), observed=True).anyc.agg(['size', 'mean']).round(3).to_string())
