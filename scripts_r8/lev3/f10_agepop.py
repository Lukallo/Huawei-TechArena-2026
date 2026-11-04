# Item "groups" from age x popularity at the cut: age band (time since first impression < cut) x pre-cut impression
# count quintile -> 6 x 5 = 30 groups; never-shown items -> group 30.
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
mode = sys.argv[1]; D, tg = load(mode); cut = D["cut"]; pre = D["pre"]; pi, pt = D["r_item"][pre], D["rts"][pre]
first = np.full(NI, np.inf); np.minimum.at(first, pi, pt.astype(float)); n = np.bincount(pi, minlength=NI)
age = (cut - first) / 3600.; ab = np.searchsorted([6, 24, 48, 96, 168], age); seen = n > 0
q = np.quantile(n[seen], [.2, .4, .6, .8]); pb = np.searchsorted(q, n)
g = np.where(seen, ab * 5 + pb, 30); print(mode, np.bincount(g[tg["i"]], minlength=31).round(-2))
np.save(R + f"data/r8/d6/lev3/nmfstrict_{mode}_s0_gagepop.npy", g)
