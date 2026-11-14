"""Build per-row frame: slate, click, our offer, user history stats. Own code."""
import json, pickle, collections, sys
import numpy as np, pandas as pd
D = '/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/data'
O = '/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r3/rep_h1'

x = pd.read_csv(f'{D}/r2in/x_pred.csv')
t0 = x.timestamp.min()
ours = pd.read_csv(f'{D}/r2_ours_submitted_model_r2riv.csv')
x = x.merge(ours, on='rowid', how='left').rename(columns={'itemID': 'ours'})
cat = pd.read_csv(f'{D}/r2in/catalog.csv').set_index('itemID')
vf, vt = cat.valid_from.to_dict(), cat.valid_to.to_dict()

lab = pd.read_csv(f'{D}/r2lab/phase-2-round-2-labels.csv.gz')
lab = lab[lab.timestamp >= t0]
g = lab.groupby('event_id')
ev = pd.DataFrame({'user_id': g.user_id.first(), 'timestamp': g.timestamp.first(),
                   'slate': g.itemID.agg(lambda s: frozenset(s))})
clk = lab[lab.clicked == 1].groupby('event_id').itemID.first()
ev['clicked'] = clk.reindex(ev.index)
ev = ev.reset_index()
print('events', len(ev), 'clicked share', ev.clicked.notna().mean())
dup = ev.duplicated(['user_id', 'timestamp'], keep=False)
print('dup events on (user,ts)', dup.sum())
x = x.merge(ev[~dup], on=['user_id', 'timestamp'], how='left')
print('rows matched', x.event_id.notna().mean(), 'ours on slate', np.mean([o in s for o, s in zip(x.ours, x.slate) if isinstance(s, frozenset)]))

# history
clicks = collections.defaultdict(collections.Counter)
shows = collections.defaultdict(collections.Counter)
lastc = collections.defaultdict(dict)
with open(f'{D}/r2in/feedback.jsonl') as f:
    for line in f:
        e = json.loads(line)
        u = e['user_id']
        for it in set(e['displayed_items']):
            shows[u][it] += 1
        c = e['clicked_item']
        if c:
            clicks[u][c] += 1
            lastc[u][c] = max(lastc[u].get(c, 0), e['timestamp'])
print('users with clicks', len(clicks))
# per row candidate list: (item, clicks, shows, lastclick) for valid past-clicked items
cands = []
for u, ts in zip(x.user_id, x.timestamp):
    L = []
    for it, c in clicks.get(u, {}).items():
        if it in vf and vf[it] <= ts <= vt[it]:
            L.append((it, c, shows[u][it], lastc[u][it]))
    cands.append(L)
x['cands'] = cands
x['day'] = (x.timestamp - t0) // 86400
# for the rival-coverage estimate: overall shows of each item in user history (all pooled)
x.to_pickle(f'{O}/rows.pkl')
print(x.day.value_counts().sort_index().to_dict())
