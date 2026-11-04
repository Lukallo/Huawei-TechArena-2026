# Strict NMF item groups: KL-NMF(20) on user x item impressions < cut ONLY; items unseen before cut -> group 20.
import sys, os, numpy as np, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
from sklearn.decomposition import NMF
mode = sys.argv[1]; SD = int(sys.argv[2]); NG = int(sys.argv[3])
D, tg = load(mode); pre = D["pre"]
M = sp.csr_matrix((np.ones(pre.sum(), np.float32), (D["r_user"][pre], D["r_item"][pre])), shape=(NU, NI))
Hc = NMF(NG, init="nndsvda", beta_loss="kullback-leibler", solver="mu", max_iter=150, random_state=SD).fit(M).components_
seen = np.asarray(M.sum(0)).ravel() > 0
g = (Hc / Hc.sum(1, keepdims=True)).argmax(0); g[~seen] = NG
print(mode, "unseen items", (~seen).sum(), "target rows in new group", (g[tg["i"]] == 20).mean(), flush=True)
np.save(R + f"data/r8/d6/lev3/nmfstrict_{mode}_s{SD}_g{NG}.npy", g)
