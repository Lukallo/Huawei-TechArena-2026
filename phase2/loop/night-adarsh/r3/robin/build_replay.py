# Per-row round-2 replay table (one row per x_pred row). Needs out/n_*.csv, out/c_*.csv (run1 + combine + undo_alt),
# wq2.pkl/evq2.pkl (official_q.py). Writes replay_r2.pkl.
import json, collections, numpy as np, pandas as pd
H = 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/robin/'
LO, HI = 1736812800, 1737244800
x = pd.read_csv(H + 'd_r2/x_pred.csv')
cat = pd.read_csv(H + 'd_r2/catalog.csv').set_index('itemID')
VF, VT = cat.valid_from.to_dict(), cat.valid_to.to_dict()
pk = lambda f: pd.read_csv(H + f'out/{f}.csv').set_index('rowid').itemID
P = dict(r3=pk('n_r3'), r2ad=pk('c_r2ad'), m2=pk('n_m2'), nu=pk('n_nu'), e36=pk('n_e36'), r3_alt=pk('c_r3'), e36_alt=pk('c_e36'))
# labelled slates (round window) joined to x_pred by (user, ts); one duplicate (user, ts) pair resolved by our offer on slate
lab = pd.read_csv(H + 'd_r2/labels_r2.csv'); lab = lab[(lab.timestamp >= LO) & (lab.timestamp < HI)]
evs = {}
for eid, g in lab.groupby('event_id', sort=False):
    c = g.itemID[g.clicked == 1].tolist()
    evs.setdefault((g.user_id.iat[0], int(g.timestamp.iat[0])), []).append((eid, tuple(g.itemID), c[0] if c else None))
wq = pd.read_pickle(H + 'wq2.pkl'); Q = collections.defaultdict(dict)
for e, i, q in zip(wq.event_id, wq.itemID, wq.q): Q[e][i] = q
# history from round-2 input feedback
hc = collections.defaultdict(collections.Counter); nev = collections.Counter(); shown = collections.defaultdict(collections.Counter)
for l in open(H + 'd_r2/feedback.jsonl'):
    e = json.loads(l); u = e['user_id']; nev[u] += 1
    for it in e['displayed_items']: shown[u][it] += 1
    if e.get('clicked_item'): hc[u][e['clicked_item']] += 1
x0 = x.timestamp.min(); used = set(); rec = []
for r in x.itertuples():
    cands = [c for c in evs.get((r.user_id, int(r.timestamp)), []) if c[0] not in used]
    if len(cands) > 1: cands = [c for c in cands if P['r2ad'][r.rowid] in c[1]] or cands
    eid, sl, clk = cands[0]; used.add(eid)
    h = hc[r.user_id]; vv = {i: k for i, k in h.items() if VF.get(i, 9e18) <= r.timestamp < VT.get(i, 0)}
    top = max(vv.values()) if vv else 0; ntop = sum(k == top for k in vv.values())
    seg = ('new user' if nev[r.user_id] == 0 else 'seen, never clicked' if not h else 'all clicks expired' if not vv
           else 'warm 1-click' if top == 1 else 'warm tie' if ntop >= 2 else 'warm clear fav')
    rec.append((r.rowid, r.user_id, int(r.timestamp), eid, sl, clk, clk is not None, len(sl), seg, top, ntop,
                (r.timestamp - LO) // 86400, (r.timestamp - x0) < 36 * 3600, Q[eid]) + tuple(P[k][r.rowid] for k in P))
cols = ['rowid', 'user', 'ts', 'event_id', 'slate', 'click', 'clicked', 'n_slate', 'seg', 'topcnt', 'ntop', 'day', 'early36', 'q'] + [f'p_{k}' for k in P]
R = pd.DataFrame(rec, columns=cols)
R['half'] = R.user.map(lambda u: int(__import__('hashlib').md5(u.encode()).hexdigest(), 16) % 2)
R.to_pickle(H + 'replay_r2.pkl')
print(R.shape, R.seg.value_counts().to_dict(), 'clicked', R.clicked.sum())
