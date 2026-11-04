# L22 with segments from RECENT exposure (decayed impressions, hl HL days, + target slates), labels < cut. mode va|d6|ev
import sys, os, numpy as np, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
from sklearn.cluster import MiniBatchKMeans
mode = sys.argv[1]; HL = float(sys.argv[2]); KS = int(sys.argv[3]) if len(sys.argv) > 3 else 20; SD = int(sys.argv[4]) if len(sys.argv) > 4 else 0; H = os.path.dirname(os.path.abspath(__file__))
D, tg = load(mode); cut = D["cut"]; G = 20; day = 86400.; K = 300
g = np.load(R + f"data/r8/d6/lev2_nmfg_{mode}_s0_g20.npy")
pre = D["pre"]; pu, pi, pt, py = D["r_user"][pre], D["r_item"][pre], D["rts"][pre], D["y"][pre]
tu, ti = tg["u"], tg["i"]; gT = g[ti]
w = np.r_[0.5 ** ((cut - pt) / (HL * day)), np.ones(len(tu))]
U = np.asarray(sp.csr_matrix((w, (np.r_[pu, tu], np.r_[g[pi], gT])), shape=(NU, G)).todense())
U = U / np.maximum(U.sum(1, keepdims=True), 1e-9)
seg = MiniBatchKMeans(KS, random_state=SD, n_init=3).fit_predict(U)
gi = g[pi]; s_pre = seg[pu]; key2 = s_pre * G + gi
c2 = np.bincount(key2, weights=py, minlength=KS * G); n2 = np.bincount(key2, minlength=KS * G)
cs = np.bincount(s_pre, weights=py, minlength=KS) / np.maximum(np.bincount(s_pre, minlength=KS), 1)
cg = np.bincount(gi, weights=py, minlength=G) / np.bincount(gi, minlength=G); cb = py.mean()
e = np.maximum((cs[:, None] * cg[None, :] / cb).ravel(), 1e-6)
lf = np.log((c2 + K * e) / (n2 + K)) - np.log(e)
col = lf[seg[tu] * G + gT].astype(np.float32); print(mode, HL, KS, "sd", col.std(), flush=True)
np.save(os.path.join(H, f"f3_h{HL:g}_k{KS}" + ("" if SD == 0 else f"_s{SD}") + f"_{mode}.npy"), col)
