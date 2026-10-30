"""Stack test of the learned exposure-space utility term (r5b_bilin.py): residual LightGBM over tsf_k20 with
(a) the plain exposure features of r5b_expo_stack.py, (b) + bilinear score e_u^T A f_i (+dmax, rank, event lse),
(c) bilinear only. 2-fold by user, paired user bootstrap. VAL_DAY=4."""
import os
import lightgbm as lgb, numpy as np
from sklearn.metrics import roc_auc_score as AUC
F32 = np.float32
R = np.load("data/pt2tsf20_Rva.npy"); y = np.load("data/pt2tsf20_yva.npy").astype(np.float64)
X = np.load("data/pt2tsf20_Xva.npy").astype(F32); base = np.load("data/pt2tsf20_pva_lgb.npy")
z = np.load("data/r5b_bilin_val.npz"); pos = np.empty(R.max() + 1, np.int64); pos[z["rows"].ravel()] = np.arange(z["rows"].size)
bil = z["bil"].ravel()[pos[R]]; pvb = z["pv"].ravel()[pos[R]]
Bv = bil.reshape(-1, 10)
B = {"bil": bil.astype(F32), "bil_dmax": (Bv - Bv.max(1, keepdims=True)).ravel().astype(F32),
     "bil_rk": Bv.argsort(1).argsort(1).ravel().astype(F32),
     "bil_lse": np.repeat(np.log(np.exp(Bv).sum(1)), 10).astype(F32), "bil_p": pvb.astype(F32)}
Ex = dict(np.load("data/r5b_expo_feats_va.npz")); Ex = {k: v for k, v in Ex.items() if not k.startswith("tr_")}
logit = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
T = np.load("data/train.npz"); users = T["r_user"][R].astype(np.int64); fold = (users * 2654435761 % 1000003) % 2
prm = dict(objective="binary", learning_rate=0.02, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.5,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=int(os.environ.get("N_THREADS", 12)))
arms = {"none": {}, "expo": Ex, "bil": B, "expo+bil": {**Ex, **B}}
z0 = logit(base); out = {}
for a, F in arms.items():
    Xa = np.column_stack([X] + [F[k][:, None] for k in sorted(F)]) if F else X
    zz = np.empty(len(y))
    for f in (0, 1):
        tr, te = fold != f, fold == f
        m = lgb.train(prm, lgb.Dataset(Xa[tr], y[tr], init_score=z0[tr]), 300)
        zz[te] = m.predict(Xa[te], raw_score=True) + z0[te]
    out[a] = zz; print(f"  {a:9s} residual global {AUC(y, zz):.5f}", flush=True)
uu, inv = np.unique(users, return_inverse=True); rng = np.random.default_rng(0)
wts = [np.bincount(rng.integers(0, len(uu), len(uu)), minlength=len(uu))[inv] for _ in range(100)]
for a in list(arms)[1:]:
    d = [AUC(y, out[a], sample_weight=w) - AUC(y, out["none"], sample_weight=w) for w in wts]
    print(f"{a:9s} vs none: {np.mean(d):+.5f} [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]")
