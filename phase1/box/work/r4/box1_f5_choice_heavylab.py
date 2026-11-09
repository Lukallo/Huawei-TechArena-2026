# STRICT recent-exposure segment x group lift. Centroids: k-means on users' decayed (hl HL d) pre-cut impression group
# mix. Each target row: own vector = user's decayed pre-cut mix counts + OWN slate's group counts (weight OW each),
# assigned to the nearest centroid. Labels < cut. No other target-period slates. mode va|d6|ev
import sys, os, numpy as np, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
from sklearn.cluster import MiniBatchKMeans
mode = sys.argv[1]; HL = float(sys.argv[2]); KS = int(sys.argv[3]); SD = int(sys.argv[4]); OW = float(sys.argv[5]); H = os.path.dirname(os.path.abspath(__file__))
D, tg = load(mode); cut = D["cut"]; day = 86400.; K = int(os.environ.get("KSH", "300"))
GF = os.environ.get("GF", ""); g = np.load(R + (f"data/r8/d6/lev3/nmfstrict_{mode}_s0" + (("_g" + GF[6:]) if GF[6:] else "") + ".npy" if GF.startswith("strict") else f"data/r8/d6/lev2_nmfg_{mode}_s" + (GF[3:] if GF.startswith("nmf") else "0") + "_g20.npy")); G = int(g.max()) + 1
pre = D["pre"]; pu, pi, pt, py = D["r_user"][pre], D["r_item"][pre], D["rts"][pre], D["y"][pre]
tu, ti, tev = tg["u"], tg["i"], tg["ev"]; gT = g[ti]
Uc = np.asarray(sp.csr_matrix((0.5 ** ((cut - pt) / (HL * day)), (pu, g[pi])), shape=(NU, G)).todense())
has = Uc.sum(1) > 0; Un = Uc[has] / Uc[has].sum(1, keepdims=True)
km = MiniBatchKMeans(KS, random_state=SD, n_init=3).fit(Un); seg = np.full(NU, -1); seg[has] = km.labels_
# per target event vector
ue, inv = np.unique(tev, return_inverse=True)
S = np.asarray(sp.csr_matrix((np.ones(len(tev)), (inv, gT)), shape=(len(ue), G)).todense())
eu = np.zeros(len(ue), np.int64); eu[inv] = tu
V = Uc[eu] + OW * S; V = V / V.sum(1, keepdims=True)
eseg = km.predict(V)
CHOICE = os.environ.get("CHOICE") == "1"   # R4-1 (lever-r4-marsellus): label rows = pre-cut events holding >= 1 click
if CHOICE:
    pev = D["r_ev"][pre]; mch = np.isin(pev, pev[py > 0]); pi, pu, py = pi[mch], pu[mch], py[mch]
HEAVYLAB = int(os.environ.get("HEAVYLAB", "0"))   # R4-2 (lever-r4-marsellus): label rows only from users with >= HEAVYLAB pre-cut events
if HEAVYLAB:
    pev_ = D["r_ev"][pre]; ue_, fi_ = np.unique(pev_, return_index=True); nev = np.bincount(pu[fi_], minlength=NU); mh = nev[pu] >= HEAVYLAB; pi, pu, py = pi[mh], pu[mh], py[mh]
gi = g[pi]; s_pre = seg[pu]; key2 = s_pre * G + gi
c2 = np.bincount(key2, weights=py, minlength=KS * G); n2 = np.bincount(key2, minlength=KS * G)
cs = np.bincount(s_pre, weights=py, minlength=KS) / np.maximum(np.bincount(s_pre, minlength=KS), 1)
cg = np.bincount(gi, weights=py, minlength=G) / np.bincount(gi, minlength=G); cb = py.mean()
e = np.maximum((cs[:, None] * cg[None, :] / cb).ravel(), 1e-6)
lf = np.log((c2 + K * e) / (n2 + K)) - np.log(e)
col = lf[eseg[inv] * G + gT].astype(np.float32); print(mode, HL, KS, SD, OW, "sd", col.std(), "agree w/ user seg", (eseg[inv] == seg[tu]).mean(), flush=True)
np.save(os.path.join(H, ("f5ch" if CHOICE else ("f5hl" if HEAVYLAB else "f5")) + f"{GF}" + ("" if K == 300 else f"K{K}") + f"_h{HL:g}_k{KS}_s{SD}_o{OW:g}_{mode}.npy"), col)
