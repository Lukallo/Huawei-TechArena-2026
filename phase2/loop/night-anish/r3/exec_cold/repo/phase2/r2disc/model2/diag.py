# Diagnostics for the hints: click rate vs times seen; last-click repeat vs time gap; hour-of-day effects. Online state (exact, pre-event).
import collections, numpy as np, pandas as pd
S = 'C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
R0 = 1736380800
ev = pd.read_pickle(S + 'r2policy/ev.pkl')
rows = []
for u, E in ev.items():
    st = {}; lastc = None; lastc_ts = 0; last_ts = 0; hourc = collections.defaultdict(collections.Counter)
    for (ts, sl, c, pooled, rowid, ours) in E:
        if pooled and c is not None:
            hb = (ts % 86400) // 21600
            for it in sl:
                d = st.get(it, (0, 0, 0, 0))
                tot_h = sum(hourc[hb].values())
                rows.append((len(sl), int(c == it), d[0], d[1], d[2], int(it == lastc), (ts - lastc_ts) / 3600 if lastc else -1, (ts - last_ts) / 3600 if last_ts else -1,
                             hourc[hb][it] / tot_h if tot_h else -1, d[1] / max(sum(x[1] for x in st.values()), 1), (ts - d[3]) / 3600 if d[1] else -1))
        for it in sl:
            d = st.get(it, (0, 0, 0, 0))
            st[it] = (d[0] + 1, d[1] + (c == it), 0 if c == it else d[2] + 1, ts if c == it else d[3])
        if c is not None: lastc = c; lastc_ts = ts; hourc[(ts % 86400) // 21600][c] += 1
        last_ts = ts
d = pd.DataFrame(rows, columns=['size', 'y', 'nshow', 'nclk', 'since', 'is_last', 'h_last', 'h_prev', 'dp_share', 'share', 'h_item'])
pd.set_option('display.width', 250)
print('rows', len(d), 'base rate', d.y.mean().round(3))
b = lambda s, bins: pd.cut(s, bins, right=False)
print('\n[1] click rate vs times seen, never clicked before'); x = d[d.nclk == 0]
print(x.groupby(b(x.nshow, [0, 1, 2, 3, 4, 6, 10, 20, 1000]), observed=True).y.agg(['mean', 'size']).round(3).T.to_string())
for k in [1, 2, 3]:
    print(f'[1] clicked before exactly {k}x: by times seen'); x = d[d.nclk == k]
    print(x.groupby(b(x.nshow, [1, 2, 3, 4, 6, 10, 20, 1000]), observed=True).y.agg(['mean', 'size']).round(3).T.to_string())
print('[1] clicked before (any): by shows since last click'); x = d[d.nclk > 0]
print(x.groupby(b(x.since, [0, 1, 2, 3, 5, 10, 1000]), observed=True).y.agg(['mean', 'size']).round(3).T.to_string())
print('\n[2] is the last-clicked item: click rate by hours since that click'); x = d[d.is_last == 1]
print(x.groupby(b(x.h_last, [0, 0.25, 1, 3, 8, 24, 72, 240, 1e6]), observed=True).y.agg(['mean', 'size']).round(3).T.to_string())
print('[2] clicked before but NOT last: by hours since the item own last click'); x = d[(d.is_last == 0) & (d.nclk > 0)]
print(x.groupby(b(x.h_item, [0, 1, 3, 8, 24, 72, 240, 1e6]), observed=True).y.agg(['mean', 'size']).round(3).T.to_string())
print('[2] last-clicked item x nclk'); x = d[d.is_last == 1]
print(x.groupby([b(x.nclk, [1, 2, 3, 5, 1000]), b(x.h_last, [0, 1, 8, 24, 1e6])], observed=True).y.agg(['mean', 'size']).round(3).T.to_string())
print('\n[3] clicked before: click rate by share of user clicks in SAME 6h daypart vs overall share'); x = d[(d.nclk > 0) & (d.dp_share >= 0)]
x = x.assign(lift=x.dp_share - x.share)
print(x.groupby([b(x.share, [0, 0.2, 0.4, 0.7, 1.01]), b(x.lift, [-1, -0.15, -0.03, 0.03, 0.15, 1.01])], observed=True).y.agg(['mean', 'size']).round(3).T.to_string())
print('[3] time since user previous event (h): top-click-share item win rate'); x = d[(d.share >= 0.5)]
print(x.groupby(b(x.h_prev, [0, 0.25, 1, 3, 8, 24, 72, 1e6]), observed=True).y.agg(['mean', 'size']).round(3).T.to_string())
