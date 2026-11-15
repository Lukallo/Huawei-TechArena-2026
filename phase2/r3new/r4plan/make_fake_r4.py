"""Fake round-4 input for timing/robustness: r3 feedback + one fake pooled game slate (1-9 items, ~45% clicked) per
r3 x_pred row, x_pred = r3 x_pred shifted +5 days (rowid prefix r4_), catalog shifted +5 days.  usage: IN3 OUT"""
import sys, os, json, numpy as np, pandas as pd
inp, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True); rng = np.random.default_rng(0); SH = 5 * 86400
fb = pd.read_parquet(inp + '/feedback_long.parquet'); x = pd.read_parquet(inp + '/x_pred.parquet'); cat = pd.read_csv(inp + '/catalog.csv')
mr = fb[fb.clicked == 1].sort_values('timestamp').groupby('user_id').itemID.last()
pop = fb[fb.clicked == 1].itemID.value_counts().index[:5].values
items = cat.itemID.values
x = x.sort_values('timestamp').reset_index(drop=True)
n = len(x); size = rng.choice(np.arange(1, 10), n, p=[.2, .18, .22, .25, .1, .03, .01, .005, .005])
m = x.user_id.map(mr).values
rows = []
for i in range(n):
    s = [m[i]] if isinstance(m[i], str) else []
    s += [pop[rng.integers(0, 5)]] + list(items[rng.integers(0, len(items), 8)])
    s = list(dict.fromkeys(s))[:size[i]]
    c = -1
    if rng.random() < 0.45:
        c = 0 if (s[0] == m[i] and rng.random() < 0.7) else rng.integers(0, len(s))
    eid = 'tevt_g%07d' % i
    for j, it in enumerate(s):
        rows.append((eid, x.user_id.iat[i], x.timestamp.iat[i], it, int(j == c)))
g = pd.DataFrame(rows, columns=['event_id', 'user_id', 'timestamp', 'itemID', 'clicked'])
pd.concat([fb, g.astype(fb.dtypes.to_dict())], ignore_index=True).to_parquet(out + '/feedback_long.parquet', index=False)
x4 = x.assign(timestamp=x.timestamp + SH, rowid='r4_' + x.rowid.astype(str).str[3:]); x4.to_parquet(out + '/x_pred.parquet', index=False); x4.to_csv(out + '/x_pred.csv', index=False)
cat.assign(valid_from=cat.valid_from + SH, valid_to=cat.valid_to + SH).to_csv(out + '/catalog.csv', index=False)
cfg = json.load(open(inp + '/round_config.json')); cfg['window'] = [w + SH for w in cfg['window']]; cfg['round_id'] = 4; json.dump(cfg, open(out + '/round_config.json', 'w'))
print('fake r4: fb lines', len(fb) + len(g), 'game events', n, 'game lines', len(g))
