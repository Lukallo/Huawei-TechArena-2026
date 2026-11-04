"""Policy-response probe: does an item's exposure AFTER t (in label-free first-event slates) rise when it was clicked at t?"""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
T = np.load("/root/w/dl/data_npz/data/train.npz"); Z = np.load("/root/w/yva.npz")
vri = Z["vri"]; y = Z["y"].astype(int); ev = T["r_ev"][vri]; it = T["r_item"][vri].astype(np.int64); ts = T["e_ts"][ev]
# exposure log = the val-pool slates only (first events after C4, label-free), same population density style as eval
o = np.argsort(ts, kind="stable"); ts_s, it_s = ts[o], it[o]
def counts(lo, hi):   # impressions of row's item in val-pool slates with time in (t+lo, t+hi]
    key = it_s * 10**10 + ts_s; srt = np.argsort(key); k = key[srt]
    a = np.searchsorted(k, it * 10**10 + ts + lo, "right"); b = np.searchsorted(k, it * 10**10 + ts + hi, "right")
    return b - a
for H in (3600 * 6, 3600 * 24):
    after = counts(0, H) - 0; before = counts(-H - 1, -1)
    # exclude the row's own event: same ts rows of same item = itself (counted in 'after' at lo=0? (t, t+H] excludes t)
    f = np.log1p(after) - np.log1p(before)
    w = pd.Series(f).groupby(ev).transform(lambda s: s - s.mean()).values
    E = len(y) // 10; has = y.reshape(-1, 10).sum(1) > 0; m = np.repeat(has, 10)
    print(f"H {H//3600}h: within-event AUC of exposure lift on clicked events {roc_auc_score(y[m], w[m]):.4f} | raw after-count {roc_auc_score(y[m], pd.Series(np.log1p(after)).groupby(ev).transform(lambda s: s - s.mean()).values[m]):.4f} | before-count {roc_auc_score(y[m], pd.Series(np.log1p(before)).groupby(ev).transform(lambda s: s - s.mean()).values[m]):.4f}", flush=True)
