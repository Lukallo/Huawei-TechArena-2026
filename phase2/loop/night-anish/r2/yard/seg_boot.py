import numpy as np, pandas as pd
def boot(U, x, B=300, seed=0):
    rng = np.random.default_rng(seed); g = pd.DataFrame(dict(u=U, x=np.asarray(x, float))).groupby('u').x.agg(['sum', 'size']).values
    if len(g) == 0: return np.nan
    return np.std([(lambda s: s[0] / s[1])(g[rng.integers(0, len(g), len(g))].sum(0)) for _ in range(B)]) * 100
