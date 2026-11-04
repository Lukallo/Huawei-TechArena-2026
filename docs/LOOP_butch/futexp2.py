import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
T = np.load("/root/w/dl/data_npz/data/train.npz"); Z = np.load("/root/w/yva.npz")
vri = Z["vri"]; y = Z["y"].astype(int); ev = T["r_ev"][vri]; it = T["r_item"][vri].astype(np.int64); ts = T["e_ts"][ev]
ri = T["r_item"].astype(np.int64); rt = T["e_ts"][T["r_ev"]]; rc = T["r_click"]
sel = rt >= 1737676800 - 86400
key = ri[sel] * 10**10 + rt[sel]; k = np.sort(key)
ck = np.sort(ri[sel & (rc == 1)] * 10**10 + rt[sel & (rc == 1)])
def cnt(kk, lo, hi):
    return np.searchsorted(kk, it * 10**10 + ts + hi, "right") - np.searchsorted(kk, it * 10**10 + ts + lo, "right")
has = np.repeat(y.reshape(-1, 10).sum(1) > 0, 10)
W = lambda x: pd.Series(x).groupby(ev).transform(lambda s: s - s.mean()).values
for H in (3600, 6 * 3600):
    a, b = cnt(k, 60, H), cnt(k, -H - 60, -60)       # skip the row's own minute
    ca, cb = cnt(ck, 60, H), cnt(ck, -H - 60, -60)
    f = np.log1p(a) - np.log1p(b); g = np.log1p(ca) - np.log1p(cb)
    print(f"H {H//3600}h dense log: exposure lift within-AUC {roc_auc_score(y[has], W(f)[has]):.4f} | click lift {roc_auc_score(y[has], W(g)[has]):.4f} | after-imps {roc_auc_score(y[has], W(np.log1p(a))[has]):.4f} before-imps {roc_auc_score(y[has], W(np.log1p(b))[has]):.4f}", flush=True)
