# STRICT recent-exposure segment x group lift. Centroids: k-means on users' decayed (hl HL d) pre-cut impression group
# mix. Each target row: own vector = user's decayed pre-cut mix counts + OWN slate's group counts (weight OW each),
# assigned to the nearest centroid. Labels < cut. No other target-period slates. mode va|d6|ev
import sys, os, numpy as np, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
from sklearn.cluster import MiniBatchKMeans
mode = sys.argv[1]; HL = float(sys.argv[2]); KS = int(sys.argv[3]); SD = int(sys.argv[4]); OW = float(sys.argv[5]); H = os.path.dirname(os.path.abspath(__file__))
D, tg = load(mode); cut = D["cut"]; day = 86400.; K = 300
GF = os.environ.get("GF", ""); g = np.load(R + (f"data/r8/d6/lev3/nmfstrict_{mode}_s0" + (("_g" + GF[6:]) if GF[6:] else "") + ".npy" if GF.startswith("strict") else f"data/r8/d6/lev2_nmfg_{mode}_s0_g20.npy")); G = int(g.max()) + 1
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
# --- extra: segment x ITEM exposure share and segment x item CTR lift (SRS segments; impressions/labels < cut)
seg_t = eseg[inv]; out = {}
k3 = s_pre.astype(np.int64) * NI + pi; u3, inv3 = np.unique(k3, return_inverse=True); n3 = np.bincount(inv3); c3 = np.bincount(inv3, weights=py)
ns = np.bincount(s_pre, minlength=KS).astype(float); ni = np.bincount(pi, minlength=NI).astype(float); N = len(pi)
tk = seg_t.astype(np.int64) * NI + ti; pp = np.clip(np.searchsorted(u3, tk), 0, len(u3) - 1); hit = u3[pp] == tk
nst = np.where(hit, n3[pp], 0.0); cst = np.where(hit, c3[pp], 0.0)
expct = ns[seg_t] * ni[ti] / N
out["si_expo"] = np.log((nst + 5) / (expct + 5))
rate_sg = ((c2 + K * e) / (n2 + K))[seg_t * G + gT]
out["si_lift"] = np.log((cst + 50 * rate_sg) / (nst + 50)) - np.log(rate_sg)
ev = tg["ev"]; u_, iv = np.unique(ev, return_inverse=True)
for k in list(out): v = out[k]; out[k + "_c"] = v - (np.bincount(iv, weights=v) / np.bincount(iv))[iv]
for k, v in out.items(): out[k] = np.asarray(v, np.float32); print(k, "sd", out[k].std(), flush=True)
np.savez(os.path.join(H, f"f8_{mode}.npz"), **out)
