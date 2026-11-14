# Runtime + switch statistics on the real round-2 input (no labels). own_prev = our round-1 offers by event_id.
import sys, time, json, pandas as pd, numpy as np, bestresp
D = 'C:/Users/luka/Documents/Huawei/phase-2-round-2-input'
j = pd.read_pickle('C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/labels_r1/joined.pkl')
own = dict(zip(j.event_id, j.ours_sf))
fb = [json.loads(l) for l in open(f'{D}/feedback.jsonl')]
print('own_prev matched events', sum(e['event_id'] in own for e in fb))
cat = pd.read_csv(f'{D}/catalog.csv'); cv = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
xp = list(pd.read_csv(f'{D}/x_pred.csv')[['rowid', 'user_id', 'timestamp']].itertuples(index=False, name=None))
res = {}
for mode, op in [('shipped', own), ('model', own), ('rival', own), ('model', None)]:
    t0 = time.time(); res[(mode, op is None)] = bestresp.pick(fb, cv, xp, mode=mode, own_prev=op, verbose=True)
    print(mode, 'own_prev' if op else 'no own_prev', 'rows', len(res[(mode, op is None)]), 'sec %.1f' % (time.time() - t0))
sh = res[('shipped', False)]
for k, v in res.items():
    print(k, 'differs from shipped on %.1f%% of %d warm rows' % (100 * np.mean([v[r] != sh[r] for r in sh]), len(sh)))
pd.to_pickle(res, 'r2_picks.pkl')
