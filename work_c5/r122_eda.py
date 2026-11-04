# R122 raw-CSV EDA sweep (magpie): 'what a Kaggle team would have found'. Streams train.csv in chunks (no full load), plus eval.csv.
# Checks (numbers per Marsellus 00:01): (1) id density + Spearman(raw hex id, item CTR / user has-click); (2) slate order within event
# vs item_id / rowid; (6) file order vs time, event_id order; (10) non-zero seconds, day_type vs weekday; (9) duplicate histories;
# (5) minute bursts; (4) eval users / items absent from train.
import sys, time, collections, numpy as np, pandas as pd
from scipy.stats import spearmanr
t0 = time.time(); say = lambda *a: print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
D = 'C:/Users/luka/Documents/2026 Huawei TechArena'
hx = lambda s: s.str.slice(4, 16).apply(lambda v: int(v, 16)).to_numpy(np.float64)   # first 48 bits of the hex id
cols = ['rowid', 'event_id', 'user_id', 'item_id', 'timestamp', 'time_bucket', 'day_type', 'clicked']
ev_first_pos, ev_ts = [], []; asc_item = asc_row = n_ev = 0; prev_ev = None; buf = []
item_stats = collections.defaultdict(lambda: [0, 0]); user_ev = {}; nonzero_sec = 0; n_rows = 0; dt_tab = collections.Counter()
ts_prev = None; ts_decr = 0
pos = 0
for ch in pd.read_csv(f'{D}/train.csv', usecols=cols, chunksize=2_000_000):
    n = len(ch); n_rows += n
    ts = ch['timestamp'].to_numpy(); nonzero_sec += int((ts % 60 != 0).sum())
    wd = pd.to_datetime(ts, unit='s').dayofweek.to_numpy(); dt_tab.update(zip(ch['day_type'].to_numpy().tolist(), (wd >= 5).tolist()))
    if ts_prev is not None: ts_decr += int(ts[0] < ts_prev)
    ts_decr += int((np.diff(ts) < 0).sum()); ts_prev = ts[-1]
    ih = hx(ch['item_id']); rh = hx(ch['rowid'])
    g = ch.assign(ih=ih, rh=rh).groupby('event_id', sort=False)
    for e, sub in g:
        if len(sub) != 10: continue
        n_ev += 1; asc_item += bool((np.diff(sub['ih'].to_numpy()) > 0).all()); asc_row += bool((np.diff(sub['rh'].to_numpy()) > 0).all())
    it = ch['item_id'].to_numpy(); cl = ch['clicked'].to_numpy()
    s = pd.DataFrame({'i': it, 'c': cl}).groupby('i')['c'].agg(['sum', 'count'])
    for i, (sm, ct) in zip(s.index, s.to_numpy()): item_stats[i][0] += sm; item_stats[i][1] += ct
    ev_ts.append(ch.groupby('event_id', sort=False)['timestamp'].first())
    say(f'chunk done, rows {n_rows:,}')
items = pd.DataFrame.from_dict(item_stats, orient='index', columns=['clk', 'imp']); items = items[items.imp >= 50]
r_item, _ = spearmanr(hx(pd.Series(items.index)), items.clk / items.imp)
evts = pd.concat(ev_ts); r_ev, _ = spearmanr(hx(pd.Series(evts.index)), evts.to_numpy())
print('\n==== R122 table')
print(f'(1) items with >= 50 imps: {len(items):,}; Spearman(hex item id, item CTR) {r_item:+.4f}')
print(f'(2) events with 10 rows: {n_ev:,}; share with item_id ascending within the slate {asc_item / n_ev:.4f} (random 1/10! = 2.8e-7); rowid ascending {asc_row / n_ev:.4f}')
print(f'(6) file order vs time: timestamp decreases between consecutive rows {ts_decr:,} times of {n_rows:,}; Spearman(hex event id, event ts) {r_ev:+.4f}')
print(f'(10) rows with non-zero seconds {nonzero_sec:,} of {n_rows:,}; day_type vs (weekday >= 5): {dict(dt_tab)}')
say('pass 1 done')
# (9) duplicate histories: one history string per event
hist_ct = collections.Counter(); first5 = collections.defaultdict(set)
for ch in pd.read_csv(f'{D}/train.csv', usecols=['event_id', 'user_id', 'history_item_ids'], chunksize=2_000_000):
    one = ch.drop_duplicates('event_id')
    for u, h in zip(one['user_id'].to_numpy(), one['history_item_ids'].to_numpy()):
        if len(h) > 4:
            hist_ct[(h, u)] = 1; ids = h[2:].split('","')[:5]
            if len(ids) == 5: first5[tuple(ids)].add(u)
by_hist = collections.Counter(h for h, u in hist_ct)
print(f'(9) distinct (history, user) pairs {len(hist_ct):,}; max users sharing one full history string {max(by_hist.values()) if by_hist else 0}; '
      f'first-5-history tuples shared by >= 2 users: {sum(len(v) >= 2 for v in first5.values()):,} (max {max((len(v) for v in first5.values()), default=0)})')
say('pass 2 done')
# (5) minute bursts and (4) eval coverage from the converted arrays
T = np.load('data/train.npz'); E = np.load('data/eval.npz')
mi = T['r_ts'] // 60; key = T['r_item'].astype(np.int64) * 10**8 + mi
_, inv, cnt = np.unique(key, return_inverse=True, return_counts=True); burst = cnt[inv]
print(f'(5) per-(item, minute) showing counts: median {np.median(cnt):.0f}, 95th pct {np.percentile(cnt, 95):.0f}, max {cnt.max()}; '
      f'CTR by row burst size 1 / 2-3 / 4+: ' + ', '.join(f'{T["r_click"][(burst >= a) & (burst <= b)].mean():.4f}' for a, b in ((1, 1), (2, 3), (4, 10**9))))
tu, ti = set(np.unique(T['e_user'])), set(np.unique(T['r_item']))
print(f'(4) eval users absent from train: {np.mean([u not in tu for u in np.unique(E["e_user"])]):.4f}; eval items absent from train: {np.mean([i not in ti for i in np.unique(E["r_item"])]):.4f}')
say('done')
