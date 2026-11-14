import pickle, numpy as np, pandas as pd, sys
from pol import policies
R = pickle.load(open('rows.pkl', 'rb')); P = policies()
res = {}
for bed, rows in R.items():
    users = np.array([r['u'] for r in rows]); half = np.array([r['half'] for r in rows])
    W = {}; O = {}
    for pn, f in P.items():
        picks = [f(r['C'])[0] for r in rows]
        W[pn] = np.array([p == r['win'] for p, r in zip(picks, rows)], float)
        O[pn] = np.array([p in r['slate'] for p, r in zip(picks, rows)], float)
        if pn == 'M2': m2p = picks
        W[pn + '#diff'] = np.array([p != q for p, q in zip(picks, m2p)], float)
    res[bed] = dict(users=users, half=half, W=W, O=O)
    print(bed, 'done', flush=True)
pickle.dump(res, open('scores.pkl', 'wb'))
