# Click-based item groups: KL-NMF(20) on user x item CLICKS < cut (visible history clicks + labelled clicks);
# items with no click before cut -> group 20.
import sys, os, numpy as np, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
from sklearn.decomposition import NMF
mode = sys.argv[1]; D, tg = load(mode); cut = D["cut"]; pre = D["pre"]
hu = np.repeat(D["e_user"], np.diff(D["h_off"])); hm = D["h_ts"] < cut; ck = pre & (D["y"] > 0)
u = np.r_[hu[hm], D["r_user"][ck]]; i = np.r_[D["h_item"][hm], D["r_item"][ck]]
M = sp.csr_matrix((np.ones(len(u), np.float32), (u, i)), shape=(NU, NI)); M.data[:] = 1
Hc = NMF(20, init="nndsvda", beta_loss="kullback-leibler", solver="mu", max_iter=150, random_state=0).fit(M).components_
seen = np.asarray(M.sum(0)).ravel() > 0; g = (Hc / np.maximum(Hc.sum(1, keepdims=True), 1e-12)).argmax(0); g[~seen] = 20
print(mode, "unclicked items", (~seen).sum(), "target rows unclicked", (~seen[tg["i"]]).mean(), flush=True)
np.save(R + f"data/r8/d6/lev3/nmfstrict_{mode}_s0_gclk.npy", g)
