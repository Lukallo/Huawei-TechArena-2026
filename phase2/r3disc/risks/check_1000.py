#!/usr/bin/env python3
"""10:00 checks on a new round input (read-only). Prints PASS / WARN / FAIL lines + the numbers to eyeball.

  python check_1000.py --input  C:/Users/luka/Documents/Huawei/phase-2-round-3-input
                       --prev-input C:/Users/luka/Documents/Huawei/phase-2-round-2-input
                       --prev-labels C:/Users/luka/Documents/Huawei/phase-2-round-2-labels.csv
                       [--offers our_output.csv]   (rowid,itemID)  -> checks the submission against the rules

Self-test (round 2 as "new", round 1 as "previous"):
  python check_1000.py --input .../phase-2-round-2-input --prev-input .../phase-2-round-1-input
                       --prev-labels .../phase-2-round-1-labels.csv --offers .../r2_ours_submitted_model_r2ad.csv
"""
import argparse, collections, hashlib, json, os, sys, time
import numpy as np, pandas as pd

DAY = 86400
ap = argparse.ArgumentParser()
ap.add_argument('--input', required=True); ap.add_argument('--prev-input', required=True); ap.add_argument('--prev-labels', default=None)
ap.add_argument('--offers', default=None); ap.add_argument('--skip-sha', action='store_true')
a = ap.parse_args()
t0 = time.time(); NB = collections.Counter()


def say(level, msg):
    NB[level] += 1; print(f'[{level:4s}] {msg}')


def chk(cond, msg, warn_only=False):
    say('PASS' if cond else ('WARN' if warn_only else 'FAIL'), msg)


def flat(o, p=''):
    if isinstance(o, dict):
        for k, v in o.items(): yield from flat(v, p + '/' + k)
    elif isinstance(o, list):
        for k, v in enumerate(o): yield from flat(v, p + f'[{k}]')
    else: yield p, o


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def sh(i): return str(i)[-6:]


# ---------------------------------------------------------------- 1. config / files / schema
print('== 1. files, config, schema')
cfg = json.load(open(f'{a.input}/round_config.json')); pcfg = json.load(open(f'{a.prev_input}/round_config.json'))
f1, f0 = dict(flat(cfg)), dict(flat(pcfg))
chk(set(f1) == set(f0), f'round_config keys identical to previous round (new: {sorted(set(f1)-set(f0))}, gone: {sorted(set(f0)-set(f1))})')
for k in ('/format_version', '/catalog_policy', '/n_rows', '/x_pred_file', '/catalog_file', '/canonical_rule'):
    chk(f1.get(k) == f0.get(k), f'{k}: {f1.get(k)!r} (previous {f0.get(k)!r})')
W = cfg['window']; PW = pcfg['window']
chk(W[0] == PW[1], f'window {W} starts where the previous one ended ({PW[1]})')
chk(W[1] - W[0] == PW[1] - PW[0], f'window length {(W[1]-W[0])/DAY} days (previous {(PW[1]-PW[0])/DAY})')
chk(sorted(os.listdir(a.input)) == sorted(os.listdir(a.prev_input)), f'same file names as previous round: {sorted(os.listdir(a.input))}')
if not a.skip_sha:
    for grp, lst in cfg.get('files', {}).items():
        for e in lst:
            p = f'{a.input}/{e["file"]}'
            chk(os.path.exists(p) and sha(p) == e['sha256'], f'sha256 {e["file"]}')
xp = pd.read_csv(f'{a.input}/x_pred.csv', dtype=str); cat = pd.read_csv(f'{a.input}/catalog.csv', dtype={'itemID': str})
pxp = pd.read_csv(f'{a.prev_input}/x_pred.csv', dtype=str); pcat = pd.read_csv(f'{a.prev_input}/catalog.csv', dtype={'itemID': str})
chk(list(xp.columns) == list(pxp.columns), f'x_pred columns {list(xp.columns)}')
chk(list(cat.columns) == list(pcat.columns), f'catalog columns {list(cat.columns)}')
for f in ('x_pred', 'catalog'):
    try:
        q = pd.read_parquet(f'{a.input}/{f}.parquet'); pq = pd.read_parquet(f'{a.prev_input}/{f}.parquet')
        chk([str(x) for x in q.dtypes] == [str(x) for x in pq.dtypes] and list(q.columns) == list(pq.columns), f'{f}.parquet columns/dtypes {[str(x) for x in q.dtypes]} (previous {[str(x) for x in pq.dtypes]})')
        chk(len(q) == len(xp if f == 'x_pred' else cat), f'{f}.parquet rows == csv rows ({len(q)})')
    except Exception as e:  # noqa
        say('WARN', f'{f}.parquet not compared: {e}')
xp['timestamp'] = pd.to_numeric(xp.timestamp, errors='coerce')
chk(xp.timestamp.notna().all() and (xp.timestamp % 1 == 0).all(), 'x_pred timestamps are integer seconds')
chk(xp.rowid.str.len().nunique() == 1 and xp.rowid.str.match(r'^r\d+_\d+$').all(), f'rowid format {xp.rowid.iloc[0]} (previous {pxp.rowid.iloc[0]})', True)
chk(set(xp.user_id.str.len()) == set(pxp.user_id.str.len()) and set(cat.itemID.str.len()) == set(pcat.itemID.str.len()), f'id lengths user {set(xp.user_id.str.len())} item {set(cat.itemID.str.len())}')

# ---------------------------------------------------------------- 2. feedback
print('== 2. feedback')
FB = []; keys = collections.Counter()
with open(f'{a.input}/feedback.jsonl', encoding='utf-8') as f:
    for l in f:
        e = json.loads(l); keys[tuple(sorted(e))] += 1
        FB.append((e['user_id'], int(e['timestamp']), tuple(e['displayed_items']), e.get('clicked_item'), e['event_id']))
FB.sort(key=lambda e: e[1])
chk(list(keys) == [('clicked_item', 'displayed_items', 'event_id', 'timestamp', 'user_id')], f'jsonl key sets {dict(keys)}')
ts = np.array([e[1] for e in FB])
chk(ts.max() < W[0], f'all feedback before the window (max {ts.max()}, window start {W[0]}); events {len(FB)}')
chk(len(set(e[4] for e in FB)) == len(FB), 'event_id unique')
chk(all(e[3] in e[2] for e in FB if e[3]), 'clicked item is in displayed items')
chk(all(len(set(e[2])) == len(e[2]) and e[2] for e in FB), 'slates non-empty, no duplicate items')
inprev = ((ts >= PW[0]) & (ts < PW[1])).sum()
chk(inprev == len(pxp), f'events inside the previous round window: {inprev} (expected {len(pxp)}: one per previous x_pred row)')
dupk = sum(v > 1 for v in collections.Counter((e[0], e[1]) for e in FB).values())
say('PASS' if dupk < 20 else 'WARN', f'duplicate (user, timestamp) events: {dupk} (round 1: 8, round 2: 9)')
if a.prev_labels:
    lab = pd.read_csv(a.prev_labels, dtype=str)
    chk(set(lab.event_id) == set(e[4] for e in FB), f'feedback event set == previous labels event set ({lab.event_id.nunique()} vs {len(FB)})')
    lc = lab[lab.clicked == '1'].drop_duplicates('event_id').set_index('event_id').itemID.to_dict()
    chk(all(lc.get(e[4]) == e[3] for e in FB), 'clicks identical to previous labels')
sz = collections.Counter(len(e[2]) for e in FB if e[1] >= PW[0])
say('INFO', f'previous-round slate size mean {sum(k*v for k,v in sz.items())/max(sum(sz.values()),1):.2f} (round 1: 4.74, round 2: 3.04); click rate {np.mean([e[3] is not None for e in FB if e[1]>=PW[0]]):.3f}')

# ---------------------------------------------------------------- 3. x_pred
print('== 3. x_pred')
chk(len(xp) == cfg['n_rows'] == 75000, f'rows {len(xp)}')
chk(xp.rowid.is_unique, 'rowid unique')
per = xp.groupby('user_id').size()
chk(len(per) == 5000 and per.min() == per.max() == 15, f'users {len(per)}, rows per user {per.min()}..{per.max()}')
chk(((xp.timestamp >= W[0]) & (xp.timestamp < W[1])).all(), 'all row times inside the window')
say('PASS' if xp.duplicated(['user_id', 'timestamp']).sum() <= 3 else 'WARN', f'duplicate (user, timestamp) rows: {xp.duplicated(["user_id","timestamp"]).sum()} (rounds 1-2: 1 each)')
chk(xp.timestamp.is_monotonic_increasing, 'rows sorted by time', True)
byday = ((xp.timestamp - W[0]) // DAY).value_counts().sort_index().tolist()
chk(min(byday) > 14000 and max(byday) < 16000, f'rows by day {byday}', True)
fu = collections.Counter(e[0] for e in FB); lastev = {}
for e in FB: lastev[e[0]] = e[1]
xu = xp.drop_duplicates('user_id').user_id
new = [u for u in xu if u not in fu]
share_new = len(new) / len(xu)
say('PASS' if 0.05 <= share_new <= 0.20 else 'WARN', f'users with NO feedback: {len(new)} ({100*share_new:.1f}% of rows; round 1: 936 / 18.7%, round 2: 668 / 13.4%) -> the new-user rule covers this share')
prevu = set(pxp.user_id)
age = pd.Series([(W[0] - lastev[u]) / DAY for u in xu if u in fu])
say('INFO', f'known users: in previous x_pred {sum(u in prevu for u in xu)} (round 2: 3998); last event < 1 d: {100*(age<1).mean():.1f}%, 1-5 d: {100*((age>=1)&(age<5)).mean():.1f}%, 5-10 d: {100*((age>=5)&(age<10)).mean():.1f}%, >= 10 d: {100*(age>=10).mean():.1f}% (stale users: favourite wins ~35 % instead of ~48 %)')

# ---------------------------------------------------------------- 4. catalogue
print('== 4. catalogue')
chk(cat.itemID.is_unique, f'itemID unique ({len(cat)} items; previous {len(pcat)})')
chk(cat.notna().all().all() and (cat.valid_from < cat.valid_to).all(), 'no nulls, valid_from < valid_to')
chk((cat.valid_from >= W[0]).all() and (cat.valid_to <= W[1]).all(), 'validity clipped to the window (as in rounds 1-2); if not, the meaning of valid_to changed', True)
CV = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
exp = (cat.valid_to < W[1]).mean(); late = (cat.valid_from > W[0]).mean()
say('PASS' if exp < 0.15 else 'WARN', f'items expiring mid-round {100*exp:.1f}% (round 1: 4.7%, round 2: 7.8%); items arriving mid-round {100*late:.1f}% (6.7% / 7.0%; nobody offered one in round 2)')
palive = set(pcat[pcat.valid_to >= PW[1]].itemID); miss = palive - set(cat.itemID)
chk(len(miss) == 0, f'items alive at the end of the previous round carried over: {len(palive)-len(miss)} / {len(palive)} (round 1 -> 2: 7448 / 7448)', True)
back = set(pcat[pcat.valid_to < PW[1]].itemID) & set(cat.itemID)
chk(len(back) == 0, f'items that expired last round and came back: {len(back)}', True)
carried = cat[cat.itemID.isin(palive)]
chk((carried.valid_from == W[0]).all(), 'carried items are valid from the window start', True)
# times with no valid item
edges = np.unique(np.r_[cat.valid_from.values, cat.valid_to.values])
say('INFO', f'validity edges inside the window: {len(edges)}')

# ---------------------------------------------------------------- 5. new-user item
print('== 5. new-user item (most-clicked item of the previous round valid at the row time)')
first = {}; nclk = collections.Counter(); R = {k: collections.Counter() for k in ('last_round', 'last_day', 'new_users_last_round', 'all_time')}
shows = collections.Counter()
for u, t, items, c, _ in FB:
    first.setdefault(u, t)
    if t >= PW[0]:
        for i in items: shows[i] += 1
    if c:
        R['all_time'][c] += 1
        if t >= PW[0]:
            R['last_round'][c] += 1
            if first[u] >= PW[0]: R['new_users_last_round'][c] += 1
        if t >= PW[1] - DAY: R['last_day'][c] += 1
order = [i for i, _ in R['last_round'].most_common(200)]
for k, v in R.items():
    print(f'       {k:>22}:', [(sh(i), n, f'valid {(CV[i][0]-W[0])/DAY:.2f}-{(CV[i][1]-W[0])/DAY:.2f}d' if i in CV else 'NOT IN CATALOGUE') for i, n in v.most_common(5)])
top = order[0]
chk(all(v.most_common(1)[0][0] == top for v in R.values()), f'all four rankings agree on the top item {sh(top)}', True)
chk(top in CV, f'top item {sh(top)} is in the catalogue', True)
if top in CV:
    chk(CV[top][0] <= W[0] and CV[top][1] >= W[1], f'top item valid for the whole round (valid_to day {(CV[top][1]-W[0])/DAY:.2f}); if not, the fallback takes over at expiry', True)
chk(shows[top] >= 5000, f'top item had mass exposure last round ({shows[top]} shows, {R["last_round"][top]} clicks); low-exposure items do not transfer', True)
valid_order = [i for i in order if i in CV]
seq = []; t = W[0]
while t < W[1] and len(seq) < 10:
    it = next((i for i in valid_order if CV[i][0] <= t < CV[i][1]), None)
    if it is None: break
    seq.append((sh(it), round((t - W[0]) / DAY, 2), R['last_round'][it], shows[it])); t = CV[it][1]
print('       new-user offer over the round (item, from day, last-round clicks, shows):', seq)
chk(all(s[3] >= 1000 for s in seq), 'every item in that sequence had >= 1000 shows last round', True)
nrows = xp[xp.user_id.isin(set(new))]
newpick = {r.rowid: next((i for i in valid_order if CV[i][0] <= r.timestamp < CV[i][1]), None) for r in nrows.itertuples()}

# ---------------------------------------------------------------- 6. warm state
print('== 6. known users: state at the round start')
st = collections.defaultdict(dict)
for u, t, items, c, _ in FB:
    su = st[u]
    for i in items:
        s = su.get(i)
        if s is None: s = su[i] = [0, 0, 0, 0]
        s[1] += 1
        if i == c: s[0] += 1; s[2] = 0; s[3] = t
        else: s[2] += 1


def sc_m2(s): return (s[0], s[3])
def sc_D(s):
    b = s[0] - 0.1 * (s[1] - s[0])
    return (b / (1 + 0.1 * s[2]) if b > 0 else b, s[3])
def sc_R1(s): return ((s[0] + 1) / (s[1] + 14), s[0], s[3])


def picks(u, t):
    su = st.get(u)
    if not su: return None
    val = [i for i in su if su[i][0] > 0 and i in CV and CV[i][0] <= t < CV[i][1]]
    if not val: return {}
    return {k: max(val, key=lambda i: f(su[i])) for k, f in (('m2', sc_m2), ('D', sc_D), ('R1', sc_R1))}


seg = collections.Counter(); dif = collections.Counter(); P = {}
fav0 = {}
for r in xp.itertuples():
    p = picks(r.user_id, r.timestamp); P[r.rowid] = p
    if p is None: seg['new'] += 1; continue
    if r.user_id not in fav0: fav0[r.user_id] = (picks(r.user_id, W[0]) or {}).get('m2')
    if not p: seg['cold'] += 1; continue
    seg['warm'] += 1; dif['D!=m2'] += p['D'] != p['m2']; dif['R1!=m2'] += p['R1'] != p['m2']; dif['D!=R1'] += p['D'] != p['R1']
    dif['fav_expired'] += fav0[r.user_id] is not None and p['m2'] != fav0[r.user_id] and not (CV[fav0[r.user_id]][0] <= r.timestamp < CV[fav0[r.user_id]][1])
n = len(xp)
say('INFO', f'rows: warm {100*seg["warm"]/n:.1f}% (round 2: 82.1), cold {100*seg["cold"]/n:.1f}% (4.5), new {100*seg["new"]/n:.1f}% (13.4)')
w = max(seg['warm'], 1)
say('PASS' if 0.04 <= dif['D!=m2'] / w <= 0.30 else 'WARN', f'warm rows where rule D differs from most-clicked: {100*dif["D!=m2"]/w:.1f}% (round 2 realised 20.5%; predicted for round 3 ~10%); (c+1)/(s+14) differs {100*dif["R1!=m2"]/w:.1f}%; D vs (c+1)/(s+14) {100*dif["D!=R1"]/w:.1f}%')
say('INFO', f'warm rows after the round-start favourite expired (pipeline must offer the next best): {100*dif["fav_expired"]/w:.1f}% (round 2: 11.9% of warm rows)')
mx = max(sum(s[0] for s in su.values()) for su in st.values())
chk(mx <= 50, f'max clicks of one user in the feedback: {mx} (solution.py hist_len = 50 truncates longer histories)', True)
nocat = np.mean([e[3] not in CV for e in FB if e[3]])
say('INFO', f'click events on items not in this catalogue: {100*nocat:.1f}% (round 1: 0.3%, round 2: 3.8%)')

# ---------------------------------------------------------------- 7. our offers
if a.offers:
    print('== 7. submission file')
    o = pd.read_csv(a.offers, dtype=str)
    chk(list(o.columns)[:2] == ['rowid', 'itemID'], f'columns {list(o.columns)}')
    chk(len(o) == len(xp) and o.rowid.is_unique and set(o.rowid) == set(xp.rowid), f'one offer per x_pred row ({len(o)})')
    chk(list(o.rowid) == list(xp.rowid), 'same row order as x_pred', True)
    m = xp.merge(o, on='rowid', how='left')
    chk(m.itemID.notna().all() and m.itemID.isin(CV.keys()).all(), 'every offer is a catalogue item')
    ok = np.array([i in CV and CV[i][0] <= t < CV[i][1] for i, t in zip(m.itemID, m.timestamp)])
    chk(ok.all(), f'every offer valid at the row time ({100*ok.mean():.3f}%)')
    isnew = m.rowid.isin(newpick.keys())
    agree = np.mean([newpick[r] == i for r, i in zip(m.rowid[isnew], m.itemID[isnew])]) if isnew.any() else float('nan')
    chk(agree > 0.999, f'new-user rows offering the most-clicked previous-round item valid at the row: {100*agree:.1f}% of {int(isnew.sum())} rows')
    say('INFO', f'new-user rows: offered items {[(sh(i), c) for i, c in m[isnew].itemID.value_counts().head(4).items()]}')
    wr = [(P[r], i) for r, i in zip(m.rowid, m.itemID) if P[r]]
    say('INFO', f'warm rows: offer == D pick {100*np.mean([p["D"]==i for p,i in wr]):.1f}%, == most-clicked {100*np.mean([p["m2"]==i for p,i in wr]):.1f}%, == (c+1)/(s+14) pick {100*np.mean([p["R1"]==i for p,i in wr]):.1f}%, a valid past click of the user {100*np.mean([st[u].get(i,[0])[0]>0 for u,i,r in zip(m.user_id,m.itemID,m.rowid) if P[r]]):.1f}%')
    cr = [(u, i) for u, i, r in zip(m.user_id, m.itemID, m.rowid) if P[r] == {}]
    if cr:
        say('INFO', f'cold rows ({len(cr)}): offers the user was already shown >= 3 times without a click: {100*np.mean([st[u].get(i,[0,0])[1]>=3 for u,i in cr]):.1f}% (should be ~0); top offers {[(sh(i), c) for i, c in collections.Counter(i for _, i in cr).most_common(4)]}')
    vc = m.itemID.value_counts(normalize=True)
    say('INFO', f'offer concentration: distinct items {m.itemID.nunique()}, top-5 {[(sh(i), round(100*v,1)) for i, v in vc.head(5).items()]}')
    ch = m.sort_values('timestamp').groupby('user_id').itemID.agg(lambda s: (s != s.shift()).sum() - 1)
    say('INFO', f'users whose offer changes within the round: {100*(ch>0).mean():.1f}% (should be about the share of users with an expiring pick; round 2 submitted: 32.9%)')
print(f'\nDONE in {time.time()-t0:.0f}s: ' + ', '.join(f'{k} {v}' for k, v in NB.items()))
