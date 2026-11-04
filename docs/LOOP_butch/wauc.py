"""butch: fast event-weighted global AUC on the 479,090 val rows (10 rows/event)."""
import numpy as np
from scipy.stats import rankdata
Z = np.load("/root/w/yva.npz"); y = Z["y"].astype(np.float64); n = len(y); E = n // 10
D = "/root/w/dl/"
def ld(name):
    return np.load(D + name).astype(np.float64).ravel()
class Sc:
    """pre-sorted score: weighted AUC for any per-event weight vector in O(n)."""
    def __init__(self, s):
        o = np.argsort(s, kind="mergesort"); u, inv = np.unique(s[o], return_inverse=True)
        self.o, self.inv, self.k = o, inv, len(u)
        self.ev = (o // 10)
    def auc(self, we):
        w = we[self.ev]; yy = y[self.o]
        wp = np.bincount(self.inv, w * yy, self.k); wn = np.bincount(self.inv, w * (1 - yy), self.k)
        cn = np.cumsum(wn) - wn
        return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))
def subsets(B, frac, seed=0):
    """private/public-like weights: a random frac of events, then a bootstrap within it (as box1 R63)."""
    g = np.random.default_rng(seed); k = int(E * frac)
    for _ in range(B):
        pick = g.choice(E, k, replace=False); pk = g.choice(pick, k)
        yield np.bincount(pk, minlength=E).astype(np.float64)
