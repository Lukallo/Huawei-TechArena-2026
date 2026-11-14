"""Probe 4: round-3 emulation inside round 2. History = feedback + round-2 events before day T; test = round-2 clicked rows >= T."""
import pickle, sys, os
from cand import *
from rules import *
d = load(); R = d['R']; FB = d['FB']; cat = d['cat']
CV = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
ev2 = [(r.user_id, r.timestamp, r.items, r.clicked if isinstance(r.clicked, str) else None) for r in R.itertuples()]
keep = None if len(sys.argv) < 3 else sys.argv[2].split('|')
for T in [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else '1,2,3').split(',')]:
    cut = W0 + T * DAY
    hist = sorted(FB + [e for e in ev2 if e[1] < cut], key=lambda e: e[1])
    gclk = collections.Counter(); gshow = collections.Counter()
    for u, ts, items, cc in hist:
        if ts >= R1_0:
            for i in items: gshow[i] += 1
            if isinstance(cc, str): gclk[cc] += 1
    RS = build(hist, cut, W0, R[R.timestamp >= cut], CV, gclk, gshow)
    pickle.dump(RS, open(f'{HERE}/rs_emu{T}.pkl', 'wb'))
    warm = np.array([r['seg'] == 'warm' for r in RS]); half = np.array([r['half'] for r in RS]); users = np.array([r['user'] for r in RS])
    seg = collections.Counter(r['seg'] for r in RS)
    print(f'\n######## EMULATION T = day {T}: test clicked rows {len(RS)}, segments {dict(seg)}')
    rl = all_rules()
    if keep: rl = {k: v for k, v in rl.items() if any(s in k for s in keep) or k.startswith('mode2')}
    report(RS, rl, Boot(users), warm, half, title=f'WARM emu T={T};')
