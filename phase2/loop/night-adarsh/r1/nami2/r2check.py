# What did our round-2 build offer the no-valid-click rows? Compare with the day hit on r2in feedback.
import gzip, json, collections, numpy as np, pandas as pd
DAY = 86400
fb = [json.loads(l) for l in gzip.open('C:/ta/data/r2in/feedback.jsonl.gz', 'rt')]
cat = pd.read_parquet('C:/ta/data/r2in/catalog.parquet', columns=['itemID', 'valid_from', 'valid_to'])
cv = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
valid = lambda it, ts: (lambda v: v is not None and v[0] <= ts < v[1])(cv.get(it))
x = pd.read_parquet('C:/ta/data/r2in/x_pred.parquet', columns=['rowid', 'user_id', 'timestamp'])
W0 = json.load(open('C:/ta/data/r2in/round_config.json'))['window'][0]
off = pd.read_csv('C:/ta/data/r2ours/r2_ours_submitted_model_r2riv.csv').set_index('rowid').itemID
clk = collections.defaultdict(list); nh = collections.Counter(); pop1 = collections.Counter(); popA = collections.Counter()
shownA = collections.defaultdict(collections.Counter)
tmax = max(e['timestamp'] for e in fb)
for e in fb:
    u = e['user_id']; nh[u] += 1
    for i in e.get('displayed_items') or []: shownA[u][i] += 1
    c = e.get('clicked_item')
    if c:
        clk[u].append(c); popA[c] += 1
        if e['timestamp'] >= W0 - DAY: pop1[c] += 1
print('feedback max ts - W0 (h):', (tmax - W0) / 3600)
top = [i for i, _ in pop1.most_common(300)] + [i for i, _ in popA.most_common(300)]
top = list(dict.fromkeys(top))
rec = []
for r in x.itertuples():
    u = r.user_id
    if nh[u] == 0: seg = 'cold'
    elif not clk[u]: seg = 'nev'
    elif not any(valid(i, r.timestamp) for i in clk[u]): seg = 'exp'
    else: seg = 'warm'
    if seg == 'warm': continue
    cand = [j for j in top if valid(j, r.timestamp) and j not in set(clk[u])]
    hit = max(cand, key=lambda j: (pop1[j], popA[j])) if cand else None
    o = off.get(r.rowid)
    rank = sorted(cand, key=lambda j: (pop1[j], popA[j]), reverse=True)
    rec.append((seg, u, (r.timestamp - W0) // DAY, o, hit, rank.index(o) if o in rank else -1, shownA[u][o], shownA[u][hit] if hit else 0))
d = pd.DataFrame(rec, columns='seg u day ours hit rank seen_ours seen_hit'.split())
for s, g in d.groupby('seg'):
    print(f'{s}: rows {len(g)} ours==hit {np.mean(g.ours == g.hit)*100:.1f}% ours rank in day-pop (0=hit) '
          f'{g["rank"].value_counts(normalize=True).sort_index().head(6).round(3).to_dict()} distinct ours {g.ours.nunique()} '
          f'user had seen our item >=1: {np.mean(g.seen_ours > 0)*100:.1f}% mean times {g.seen_ours.mean():.2f}')
    print('   top our items share', g.ours.value_counts(normalize=True).head(3).round(3).tolist())
print('--- top day-pop items before round 2 (short ids), clicks 1d / all, valid_to - W0 (d), our share on no-click rows')
sh1 = collections.Counter()
for e in fb:
    if e['timestamp'] >= W0 - DAY:
        for i in e.get('displayed_items') or []: sh1[i] += 1
oc = d.ours.value_counts()
for i, n in pop1.most_common(6):
    vf, vt = cv.get(i, (np.nan, np.nan))
    print(i[-6:], n, popA[i], 'shown1d', sh1[i], 'ctr1d %.3f' % (n / max(sh1[i], 1)), 'vt-W0 %.2f' % ((vt - W0) / DAY), 'vf-W0 %.2f' % ((vf - W0) / DAY), 'ours rows', oc.get(i, 0))
print('by day: ', d.groupby(['day']).apply(lambda g: g.ours.value_counts().head(2).to_dict()).to_dict())
