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
gi = g[pi]; s_pre = seg[pu]; key2 = s_pre * G + gi
c2 = np.bincount(key2, weights=py, minlength=KS * G); n2 = np.bincount(key2, minlength=KS * G)
cs = np.bincount(s_pre, weights=py, minlength=KS) / np.maximum(np.bincount(s_pre, minlength=KS), 1)
cg = np.bincount(gi, weights=py, minlength=G) / np.bincount(gi, minlength=G); cb = py.mean()
e = np.maximum((cs[:, None] * cg[None, :] / cb).ravel(), 1e-6)
lf = np.log((c2 + K * e) / (n2 + K)) - np.log(e)
# --- long-term segment (undecayed pre-cut impression mix, k-means 20) x recent SRS segment x group, residual vs SRS rate
Ua = np.asarray(sp.csr_matrix((np.ones(len(pu)), (pu, g[pi])), shape=(NU, G)).todense()); ha = Ua.sum(1) > 0
kmL = MiniBatchKMeans(20, random_state=SD + 100, n_init=3).fit(Ua[ha] / Ua[ha].sum(1, keepdims=True)); segL = np.zeros(NU, np.int64); segL[ha] = kmL.labels_
rate_sg = (c2 + K * e) / (n2 + K)
kp = (segL[pu] * KS + s_pre) * G + gi; cp = np.bincount(kp, weights=py, minlength=20 * KS * G); npp = np.bincount(kp, minlength=20 * KS * G)
pri = np.tile(rate_sg, 20); KP = float(os.environ.get("KP", "300"))
lp = np.log((cp + KP * pri) / (npp + KP)) - np.log(pri)
seg_t = eseg[inv]; col = lp[(segL[tu] * KS + seg_t) * G + gT].astype(np.float32)
print(mode, "pair resid sd", col.std(), "seg changed frac", (segL[tu] != seg_t).mean(), flush=True)
np.save(os.path.join(H, f"f9_s{SD}_{mode}.npy"), col)
