#!/usr/bin/env python3
"""Dry-run round-3 input built from what we already have (for a timing / rule test tonight, before the real input).

  python make_dry_r3.py OUT_DIR [--expire-top DAY] [--seed 0]

feedback.jsonl  = round-2 labels (all 249,998 events) -> exactly what the round-3 feedback should contain
catalog.csv     = round-2 items alive at the end of round 2, valid from the round-3 start; 8.4 % expire at a uniform
                  time inside the round (round-2 rate); + 7 % new items arriving mid-round. --expire-top DAY forces the
                  most-clicked round-2 item to expire at that day (tests the new-user fallback and the warm switch)
x_pred.csv      = 5,000 users x 15 rows: 4,000 round-2 x_pred users, 400 known users not in round 2, 600 unseen ids;
                  each takes the row-time pattern of a round-2 user shifted by 5 days
round_config.json in the organisers' layout (format_version 3), sha256 filled in for the files written.
The outcome of this round is unknown: use it for timing, validity and rule-agreement checks only (check_1000.py)."""
import argparse, collections, hashlib, json, os
import numpy as np, pandas as pd
HU = 'C:/Users/luka/Documents/Huawei'
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--expire-top', type=float, default=None); ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); rng = np.random.default_rng(a.seed)
R2_0, R3_0, DAY = 1736812800, 1737244800, 86400; W = [R3_0, R3_0 + 5 * DAY]
lab = pd.read_csv(f'{HU}/phase-2-round-2-labels.csv', dtype={'event_id': str, 'user_id': str, 'itemID': str})
lab.to_csv(f'{a.out}/feedback_long.csv', index=False)
ev = collections.OrderedDict()
for e, u, t, i, c in zip(lab.event_id, lab.user_id, lab.timestamp, lab.itemID, lab.clicked):
    d = ev.get(e)
    if d is None: d = ev[e] = {'clicked_item': None, 'displayed_items': [], 'event_id': e, 'timestamp': int(t), 'user_id': u}
    d['displayed_items'].append(i)
    if c == 1: d['clicked_item'] = i
with open(f'{a.out}/feedback.jsonl', 'w', encoding='utf-8', newline='\n') as f:
    for d in ev.values(): f.write(json.dumps(d) + '\n')
cat = pd.read_csv(f'{HU}/phase-2-round-2-input/catalog.csv', dtype={'itemID': str})
alive = cat[cat.valid_to >= R3_0].itemID.values
vt = np.full(len(alive), W[1]); ex = rng.random(len(alive)) < 0.084
vt[ex] = R3_0 + rng.integers(600, 5 * DAY - 600, ex.sum())
c3 = pd.DataFrame({'itemID': alive, 'valid_from': R3_0, 'valid_to': vt})
ck = lab[(lab.clicked == 1) & (lab.timestamp >= R2_0)].itemID.value_counts()
top = next(i for i in ck.index if i in set(alive))
if a.expire_top is not None: c3.loc[c3.itemID == top, 'valid_to'] = int(R3_0 + a.expire_top * DAY)
nn = int(0.07 * len(c3))
new = pd.DataFrame({'itemID': ['itm_' + hashlib.md5(f'dry{k}'.encode()).hexdigest() for k in range(nn)], 'valid_from': R3_0 + rng.integers(600, 5 * DAY - 600, nn), 'valid_to': W[1]})
c3 = pd.concat([c3, new]).sample(frac=1, random_state=a.seed).reset_index(drop=True)
c3.to_csv(f'{a.out}/catalog.csv', index=False); c3.to_parquet(f'{a.out}/catalog.parquet', index=False)
xp = pd.read_csv(f'{HU}/phase-2-round-2-input/x_pred.csv', dtype=str); xp['timestamp'] = xp.timestamp.astype('int64')
u2 = xp.user_id.unique(); rng.shuffle(u2)
known = np.array(sorted(set(lab.user_id) - set(u2))); rng.shuffle(known)
repl = dict(zip(u2[4000:4400], known[:400])); repl.update({u: 'usr_' + hashlib.md5(f'dryu{k}'.encode()).hexdigest() for k, u in enumerate(u2[4400:])})
x3 = pd.DataFrame({'user_id': xp.user_id.map(lambda u: repl.get(u, u)), 'timestamp': xp.timestamp + 5 * DAY}).sort_values('timestamp', kind='stable').reset_index(drop=True)
x3.insert(0, 'rowid', [f'r3_{k+1:06d}' for k in range(len(x3))])
x3.to_csv(f'{a.out}/x_pred.csv', index=False); x3.to_parquet(f'{a.out}/x_pred.parquet', index=False)
lab.to_parquet(f'{a.out}/feedback_long.parquet', index=False)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def ent(fn, fmt, rows, canon): return {'file': fn, 'format': fmt, 'rows': rows, 'sha256': sha(f'{a.out}/{fn}'), 'canonical': canon}


cfg = {'format_version': 3, 'round_id': 3, 'n_rows': len(x3), 'window': W, 'x_pred_file': 'x_pred.csv', 'catalog_file': 'catalog.csv',
       'catalog_policy': 'available_in_round_window',
       'files': {'x_pred': [ent('x_pred.csv', 'csv', len(x3), True), ent('x_pred.parquet', 'parquet', len(x3), False)],
                 'catalog': [ent('catalog.csv', 'csv', len(c3), True), ent('catalog.parquet', 'parquet', len(c3), False)],
                 'feedback': [ent('feedback.jsonl', 'jsonl', len(ev), True), ent('feedback_long.csv', 'csv-long', len(lab), False), ent('feedback_long.parquet', 'parquet-long', len(lab), False)]},
       'canonical_rule': 'every dataset ships in redundant encodings of one canonical source; if encodings ever disagree, the canonical file wins'}
json.dump(cfg, open(f'{a.out}/round_config.json', 'w'), indent=2)
print('wrote', a.out, 'events', len(ev), 'items', len(c3), 'expiring', int((c3.valid_to < W[1]).sum()), 'top item', top[-6:], 'valid_to day', float((c3[c3.itemID == top].valid_to.iloc[0] - R3_0) / DAY), 'rows', len(x3), 'users', x3.user_id.nunique())
