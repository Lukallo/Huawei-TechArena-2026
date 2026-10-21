import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
exec(open("posterior_fit.py", encoding="utf-8").read().split('print("--- joint MLE')[0])
nll, ps = model(np.array([4.61, 0.029, 2.55, 0.167, 2.77]))
yl = np.load("data/postf_yva.npy"); pl = np.load("data/postf_pva_lgb.npy")
assert (yl == y).all(), "row order mismatch"
print(f"structural Bayesian MNL {roc_auc_score(y, ps):.5f} | LightGBM (v14+fit config) {roc_auc_score(y, pl):.5f}")
print("rank correlation:", round(float(np.corrcoef(rankdata(ps), rankdata(pl))[0, 1]), 4))
ne = len(y) // 10; Y = y.reshape(ne, 10); rng = np.random.default_rng(0)
def paired(a, b):
    d = []
    for _ in range(200):
        i = rng.integers(0, ne, ne); d.append(roc_auc_score(Y[i].ravel(), b.reshape(ne, 10)[i].ravel()) - roc_auc_score(Y[i].ravel(), a.reshape(ne, 10)[i].ravel()))
    return f"{np.mean(d):+.5f} (95% CI {np.percentile(d, 2.5):+.5f} .. {np.percentile(d, 97.5):+.5f})"
rl, rs = rankdata(pl), rankdata(ps)
for w in (0.05, 0.1, 0.2, 0.3):
    b = (1 - w) * rl + w * rs; print(f"  rank blend w_struct={w}: {roc_auc_score(y, b):.5f}  vs LightGBM {paired(rl, b)}")
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
for w in (0.1, 0.2, 0.3):
    b = (1 - w) * lg(pl) + w * lg(ps); print(f"  logit blend w_struct={w}: {roc_auc_score(y, b):.5f}  vs LightGBM {paired(pl, b)}")
