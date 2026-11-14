import sys, time, pandas as pd, importlib.util
sys.path.insert(0, '.')
import bestresp as new
spec = importlib.util.spec_from_file_location('old', '../bestresp/bestresp.py'); old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
S = 'C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
ev = pd.read_pickle(S + 'r2policy/ev.pkl'); cat = pd.read_csv('C:/Users/luka/Documents/Huawei/phase-2-round-1-input/catalog.csv'); cv = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
T = 1736380800 + 4 * 86400; fb = []; own = {}; xp = []
for u, E in ev.items():
    for k, (ts, sl, c, r1, rowid, ours) in enumerate(E):
        if ts < T:
            eid = rowid or f'{u}_{k}'; fb.append(dict(user_id=u, timestamp=ts, displayed_items=list(sl), clicked_item=c, event_id=eid))
            if ours: own[eid] = ours
        elif r1 and c is not None: xp.append((rowid, u, ts))
a = old.pick(fb, cv, xp, own_prev=own); t = time.time(); b = new.pick(fb, cv, xp, own_prev=own); print('sec', round(time.time() - t, 1))
print('default identical to current mode 4:', a == b, len(a))
c = new.pick(fb, cv, xp, own_prev=own, q_rec=0.5); print('q_rec=.5 differs from mode 4 on %.2f%% of rows' % (100 * sum(a[k] != c[k] for k in a) / len(a)))
sim = pd.read_pickle('picks_T4.0.pkl'); m = sim['mode4 current (q=0)']; q = sim['fix qrec=.5 only']
print('agreement with sim.py picks: mode4 %.4f, qrec=.5 %.4f' % (sum(a[k] == m[k] for k in m.index) / len(m), sum(c[k] == q[k] for k in q.index) / len(q)))
