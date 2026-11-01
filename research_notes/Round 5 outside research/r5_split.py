# Round 5 diagnostic: how much can public (30%) vs private (70%) AUC differ for two different models?
import numpy as np
from sklearn.metrics import roc_auc_score
y = np.load("data/c2_yva.npy").ravel(); a = np.load("data/c2_pva_lgb.npy").ravel(); b = np.load("data/c3_pva_lgb.npy").ravel()
yb = np.load("data/c3_yva.npy").ravel(); assert len(yb)==len(y) and (yb==y).all()
print("n", len(y), "same labels", len(y) == len(yb) and bool((y == yb).all()), "pos", int(y.sum()))
print("AUC a", roc_auc_score(y, a), "AUC b", roc_auc_score(y, b), "corr", np.corrcoef(a, b)[0, 1])
rng = np.random.default_rng(0); ev = np.arange(len(y)) // 10; ne = ev.max() + 1
d_pub, d_priv, single = [], [], []
for _ in range(200):
    pub = rng.random(len(y)) < 0.3          # row-level random split, as the instructions describe
    dp = roc_auc_score(y[pub], a[pub]) - roc_auc_score(y[pub], b[pub])
    dq = roc_auc_score(y[~pub], a[~pub]) - roc_auc_score(y[~pub], b[~pub])
    d_pub.append(dp); d_priv.append(dq); single.append(roc_auc_score(y[pub], a[pub]) - roc_auc_score(y[~pub], a[~pub]))
d_pub, d_priv = np.array(d_pub), np.array(d_priv)
print(f"diff(a-b) public mean {d_pub.mean():+.5f} sd {d_pub.std():.5f}; public-minus-private of the diff sd {(d_pub - d_priv).std():.5f}")
print(f"single model public-minus-private AUC sd {np.std(single):.5f}  (val n rows {len(y)}; eval has 529390 -> scale sd by sqrt({len(y)}/529390)={np.sqrt(len(y)/529390):.3f})")
