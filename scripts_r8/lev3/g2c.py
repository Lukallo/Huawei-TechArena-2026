"""Conditional gate: base' = probit(rank(base)) + wv z(GV) on val, + wd z(GD) on d6; then the usual g2 legs on base'.
python g2c.py NAME VA D6 GV GD wv wd"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import g2
from scipy.stats import rankdata, norm
a = sys.argv; L = g2.legs(); z = lambda x: (x - x.mean()) / x.std()
for leg, f, w in (("va", a[4], float(a[6])), ("d6", a[5], float(a[7]))):
    b, y, ev = L[leg]; pb = norm.ppf((rankdata(b) - .5) / len(b)); c = np.load(f).astype(float); c = np.nan_to_num(c, nan=np.nanmean(c))
    L[leg] = (pb + w * z(c), y, ev)
g2.run(a[1], np.load(a[2]), np.load(a[3]))
