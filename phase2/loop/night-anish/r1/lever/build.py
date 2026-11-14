# Rebuild the T-split emulation (same as harness emu_r3.py) and stash the candidate frame + our r1 offer per test row.
import sys, collections, numpy as np, pandas as pd
H = '/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r0/harness/'
L = '/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r1/lever/'
sys.path.insert(0, H); import bestresp_r3 as br
R0 = 1736380800; DAY = 86400
ev = pd.read_pickle(H + 'ev.pkl')
cat = pd.read_parquet('/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/data/r1in/catalog.parquet', columns=['itemID', 'valid_from', 'valid_to'])
cv = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
R3 = dict(mode='rival', rival_thr=0.7, tie_decay=0.95, tie_consensus=0.0)
for Td in [float(a) for a in sys.argv[1:]]:
    T = R0 + int(Td * DAY); fb = []; own = {}; test = []
    for u, E in ev.items():
        for k, (ts, sl, c, r1, rowid, ours) in enumerate(E):
            if ts < T:
                eid = rowid or f'{u}_{k}'
                fb.append(dict(user_id=u, timestamp=ts, displayed_items=list(sl), clicked_item=c, event_id=eid))
                if ours: own[eid] = ours
            elif r1 and c is not None:
                test.append((rowid, u, ts, frozenset(sl), c, ours))
    xp = [(r[0], r[1], r[2]) for r in test]
    anc = br.pick(fb, cv, xp, mode='shipped')
    r3 = br.pick(fb, cv, xp, own_prev=own, **R3); d = br.LAST['d'].copy(); ship = br.LAST['ship'].item.to_dict()
    t = pd.DataFrame(test, columns='rowid u ts slate click our_r1'.split())
    t['anc'] = t.rowid.map(anc); t['r3'] = t.rowid.map(r3); t['ship'] = t.rowid.map(ship)
    t = t[t.anc.notna()].reset_index(drop=True)
    d = d[d.rowid.isin(set(t.rowid))]
    pd.to_pickle(dict(t=t, d=d), L + f'cand_T{Td}.pkl'); print(Td, len(t), len(d), flush=True)
