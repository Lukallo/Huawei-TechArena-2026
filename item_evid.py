import numpy as np
from sklearn.metrics import roc_auc_score
exec(open("pskip_refit.py", encoding="utf-8").read().split('print("--- refit with')[0])
imp = np.bincount(T["r_item"][T["r_ts"] < c], minlength=P.NI).astype(float)
icl_orig = icl.copy()
print("--- item evidence = clicks + lambda x impressions ---", flush=True)
for lam in (0.0, 0.02, 0.05, 0.1, 0.2):
    icl[:] = icl_orig + lam * imp
    for s_ in (2.25, 1.5):
        n, p = model(np.array([4.71, s_, 0.322, 2.79]))
        print(f"lambda {lam:<4} item_scale {s_}: nll {n:.5f} global {roc_auc_score(y, p):.4f}", flush=True)
