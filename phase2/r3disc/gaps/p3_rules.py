"""Probe 3b: warm-user hand rules, exact on realised round-2 slates. History = round-2 feedback only (a-priori)."""
import pickle, sys, os
from cand import *
from rules import *
d = load(); R = d['R']; FB = d['FB']; cat = d['cat']
CV = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
gclk = collections.Counter(); gshow = collections.Counter()
for u, ts, items, cc in FB:
    if ts >= R1_0:
        for i in items: gshow[i] += 1
        if isinstance(cc, str): gclk[cc] += 1
RS = build(FB, W0, R1_0, R, CV, gclk, gshow)
pickle.dump(RS, open(f'{HERE}/rs_r2.pkl', 'wb'))
warm = np.array([r['seg'] == 'warm' for r in RS]); half = np.array([r['half'] for r in RS]); users = np.array([r['user'] for r in RS])
B = Boot(users)
report(RS, all_rules(), B, warm, half, title='WARM, realised round 2, history = feedback;')
