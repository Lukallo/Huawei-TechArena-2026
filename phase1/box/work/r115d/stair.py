import sys, numpy as np, pandas as pd
from scipy.stats import norm, rankdata
# candidate (pool val order) -> std probit(rank) z; event mean m residualised (OLS over events) on f24 / R102 / r95 event means; out = m_res + (z - m)
c = np.load(sys.argv[1]).astype(np.float64).ravel(); q = norm.ppf(rankdata(c) / (len(c) + 1)); z = (q - q.mean()) / q.std()
ev = lambda x: x.reshape(-1, 10).mean(1)
f = np.load('box/work/box3/c13in/fm_f24_va.npy').astype(np.float64); r = np.load('box/work/r102/r102_va.npy').astype(np.float64)
r95 = np.load('box/work/r115d/r95z_va.npy')
X = np.c_[np.ones(len(z) // 10), ev(f), ev(r), ev(r95)]; me = ev(z); b = np.linalg.lstsq(X, me, rcond=None)[0]; mr = me - X @ b
print('event-mean R^2 on f24/R102/r95', round(1 - mr.var() / me.var(), 3))
out = np.repeat(mr, 10) + (z - np.repeat(me, 10)); np.save(sys.argv[2], out.astype(np.float32))
