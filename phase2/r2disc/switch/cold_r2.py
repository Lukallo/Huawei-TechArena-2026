import json, time, collections, pandas as pd, numpy as np, bestresp_orig as br
D = 'C:/Users/luka/Documents/Huawei/phase-2-round-2-input'
j = pd.read_pickle('../../labels_r1/joined.pkl'); own = dict(zip(j.event_id, j.ours_sf))
fb = [json.loads(l) for l in open(f'{D}/feedback.jsonl')]
cat = pd.read_csv(f'{D}/catalog.csv'); cv = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
xp = list(pd.read_csv(f'{D}/x_pred.csv')[['rowid', 'user_id', 'timestamp']].itertuples(index=False, name=None))
t0 = time.time(); w = br.pick(fb, cv, xp, own_prev=own); a = br.pick(fb, cv, xp, own_prev=own, warm_only=False); print('sec', time.time() - t0)
fbu = set(e['user_id'] for e in fb); t_min = min(r[2] for r in xp)
cold = [(r, u, ts) for r, u, ts in xp if r not in w]
print('rows', len(xp), 'warm', len(w), 'cold', len(cold), 'cold with a model pick', sum(r in a for r, _, _ in cold))
for nm, sel in [('brand new', [c for c in cold if c[1] not in fbu]), ('has feedback, no valid click', [c for c in cold if c[1] in fbu])]:
    cnt = collections.Counter(a.get(r, 'NONE')[:12] for r, _, _ in sel)
    print(nm, len(sel), cnt.most_common(6))
    byday = collections.Counter((int((ts - t_min) // 86400), a.get(r, 'NONE')[:12]) for r, _, ts in sel); print('   by day:', sorted(byday.items()))
