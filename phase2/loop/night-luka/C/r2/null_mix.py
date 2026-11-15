"""Q2b: realistic null. For each real candidate C_j, two independent per-user coin mixtures of (ref, C_j) are compared:
'current' = mixture 1, 'candidate' = mixture 2 -> expected diff exactly 0, but changed rows / correlation are real.
False-PASS rate of decision rules, single candidate and family (13 r4 candidates). B=1000."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hitlib import load
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stability.py")).read().split("c, H, names = load")[0])
c, H, names = load(INP, LAB, preds)
idx = [names.index(n) for n in R4[1:]]
u = pd.factorize(c.user_id)[0]; U = u.max() + 1; half = c.half.to_numpy(); day = c.day.to_numpy(); N = len(c)
def us(v, m=None):
    return np.bincount(u if m is None else u[m], weights=v if m is None else v[m], minlength=U)
G = {j: us(H[:, j] - H[:, 0]) for j in idx}
Gh = {(j, h): us(H[:, j] - H[:, 0], half == h) for j in idx for h in (0, 1)}
Gd = {(j, k): us(H[:, j] - H[:, 0], m) for j in idx for k, m in enumerate((day <= 1, day >= 2, day <= 2, day >= 3))}
rng = np.random.default_rng(5); B = 1000
RULES = {"2SE+halves": (2.0, False), "2.5SE+halves": (2.5, False), "3SE+halves": (3.0, False),
         "2SE+halves+dayparts>=0": (2.0, True), "2.5SE+halves+dayparts>=0": (2.5, True)}
fam = {r: 0 for r in RULES}; sing = {r: 0 for r in RULES}
for b in range(B):
    hit = {r: False for r in RULES}
    for jj, j in enumerate(idx):
        a1 = rng.random(U) < 0.5; a2 = rng.random(U) < 0.5
        w = a2.astype(float) - a1.astype(float)          # per-user: candidate mix minus current mix (in units of C_j - ref)
        g = G[j] * w; d = g.sum() / N * 100; se = np.sqrt(U) * g.std() / N * 100
        hp = all((Gh[(j, h)] * w).sum() > 0 for h in (0, 1))
        dp = all((Gd[(j, k)] * w).sum() >= 0 for k in range(4))
        for r, (z, need_d) in RULES.items():
            ok = se > 0 and d > z * se and hp and (dp or not need_d)
            if ok:
                hit[r] = True
                if jj == 0: sing[r] += 1
    for r in RULES: fam[r] += hit[r]
for r in RULES: print(f"{r:28s} family({len(idx)}) false-PASS {fam[r]/B*100:5.1f}%   single {sing[r]/B*100:5.1f}%")
