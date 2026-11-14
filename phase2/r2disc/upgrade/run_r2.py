# Real round-2 input: defaults == base module (identical picks), plus how many picks each upgrade changes and runtime.
import sys, time, json, importlib.util, pandas as pd, numpy as np
U = 'C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/r2disc/upgrade/'
def load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
base = load('base', 'C:/Users/luka/Documents/Huawei/wt_r3/venue/solution/bestresp.py'); new = load('new', U + 'bestresp.py')
D = 'C:/Users/luka/Documents/Huawei/phase-2-round-2-input'
own = json.load(open('C:/Users/luka/Documents/Huawei/wt_r1final/venue/solution/own_prev.json'))
fb = [json.loads(l) for l in open(f'{D}/feedback.jsonl')]
cat = pd.read_csv(f'{D}/catalog.csv'); cv = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
xp = list(pd.read_csv(f'{D}/x_pred.csv')[['rowid', 'user_id', 'timestamp']].itertuples(index=False, name=None))
res = {}
for name, mod, kw in [('base', base, {}), ('new_default', new, {}), ('A', new, dict(tie_decay=0.95)), ('B', new, dict(bag=5)),
                      ('A+B', new, dict(tie_decay=0.95, bag=5)), ('ship_base', new, dict(mode='shipped')), ('ship_A', new, dict(mode='shipped', tie_decay=0.95))]:
    t0 = time.time(); res[name] = mod.pick(fb, cv, xp, own_prev=own, **kw); print(name, 'rows', len(res[name]), 'sec %.1f' % (time.time() - t0), flush=True)
b = res['base']
for k, v in res.items():
    ref = res['ship_base'] if k.startswith('ship') else b
    print(k, 'identical keys', set(v) == set(ref), 'changed picks', sum(v.get(r) != ref[r] for r in ref), 'of', len(ref))
pd.to_pickle(res, U + 'r2_picks.pkl')
