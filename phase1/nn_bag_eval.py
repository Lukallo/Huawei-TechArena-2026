import glob, numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
yva = np.load("data/yva.npy"); lg = rankdata(np.load("data/pva.npy"))
fs = sorted(glob.glob("data/nn_va_seed*.npy")); ps = [rankdata(np.load(f)) for f in fs]
for f, p in zip(fs, ps): print(f, round(roc_auc_score(yva, p), 5))
nn = np.mean(ps, 0)
print(f"NN bag of {len(ps)}: {roc_auc_score(yva, nn):.5f}")
for w in (0.6, 0.7, 0.8, 0.9): print(f"  blend w_nn={w}: {roc_auc_score(yva, w * nn + (1 - w) * lg):.5f}")
