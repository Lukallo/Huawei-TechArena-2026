# Quantile-match the eval column to the val column's marginal (monotone: eval order unchanged; only the scale the offset g rides on).
import numpy as np, sys
from scipy.stats import ks_2samp, rankdata
O = 'docs/LOOP_magpie/out/'
for t in ('f24bu03', 'f24jb015bu03'):
    v = np.load(O + f'magpie_{t}_va.npy').astype(np.float64); e = np.load(O + f'magpie_{t}_ev.npy').astype(np.float64)
    q = (rankdata(e, method='average') - 0.5) / len(e); m = np.quantile(v, q); m = (m - m.mean()) / m.std()
    np.save(O + f'magpie_{t}_evqm.npy', m.astype(np.float32))
    print(t, 'KS before', round(ks_2samp(v, e).statistic, 4), 'after', round(ks_2samp(v, m).statistic, 4), 'spearman(e, m)', round(np.corrcoef(rankdata(e), rankdata(m))[0, 1], 6))
