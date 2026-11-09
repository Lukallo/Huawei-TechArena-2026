"""Event-level has-click model -> injected into the row model as init_score and/or feature; plus global recalibration."""
import numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
PRE = "kap_"
cols = open("data/cols.txt").read().split("\n")
Xtr, ytr = np.load(f"data/{PRE}Xtr.npy"), np.load(f"data/{PRE}ytr.npy")
Xva, yva = np.load(f"data/{PRE}Xva.npy"), np.load(f"data/{PRE}yva.npy")
nf = Xtr.shape[1]; cols = cols[:nf]
key = [c for c in ("sph_roc", "sph_full", "ft_roc", "ft_full", "svd_full_cos", "sph_kcos", "in_hist_cnt", "ui_lc", "i_ctr", "mf_score") if c in cols]
def event_matrix(X):
    E = X.reshape(-1, 10, X.shape[1])
    const = E[:, 0, :]                                         # event-constant columns keep their value; others = first row (fine for trees)
    agg = []
    for c in key:
        v = E[:, :, cols.index(c)].astype(np.float64)
        mx = v.max(1); agg += [mx, v.mean(1), v.std(1), mx + np.log(np.exp(v - mx[:, None]).sum(1)), np.sort(v, 1)[:, -2]]
    return np.column_stack([const] + agg).astype(np.float32)
Etr, Eva = event_matrix(Xtr), event_matrix(Xva)
htr, hva = ytr.reshape(-1, 10).max(1), yva.reshape(-1, 10).max(1)
P = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.5,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=12, feature_pre_filter=False)
# out-of-fold P(any click) on training events
fold = np.random.default_rng(0).integers(0, 5, len(htr)); oof = np.zeros(len(htr))
for k in range(5):
    m = lgb.train(P, lgb.Dataset(Etr[fold != k], htr[fold != k]), 600)
    oof[fold == k] = m.predict(Etr[fold == k])
mev = lgb.train(P, lgb.Dataset(Etr, htr), 600); pva_any = mev.predict(Eva)
print(f"event has-click AUC: OOF train {roc_auc_score(htr, oof):.4f} | val {roc_auc_score(hva, pva_any):.4f}  (row-model sum was ~0.681)", flush=True)
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
R = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=12, seed=1, feature_pre_filter=False)
def row_model(Xa, Xb, init_a=None, init_b=None, n=1000):
    m = lgb.train(R, lgb.Dataset(Xa, ytr, init_score=init_a), n)
    raw = m.predict(Xb, raw_score=True) + (0 if init_b is None else init_b)
    return 1 / (1 + np.exp(-raw))
base = row_model(Xtr, Xva); print(f"baseline row model           {roc_auc_score(yva, base):.5f}", flush=True)
f_tr, f_va = np.repeat(lg(oof), 10)[:, None], np.repeat(lg(pva_any), 10)[:, None]
p_feat = row_model(np.hstack([Xtr, f_tr]), np.hstack([Xva, f_va]))
print(f"+ P(any) as a feature        {roc_auc_score(yva, p_feat):.5f}", flush=True)
init_tr, init_va = np.repeat(lg(oof * 0.1), 10), np.repeat(lg(pva_any * 0.1), 10)
p_init = row_model(Xtr, Xva, init_tr, init_va)
print(f"+ P(any) as init_score       {roc_auc_score(yva, p_init):.5f}", flush=True)
np.save("data/evexp_val_preds.npy", np.vstack([base, p_feat, p_init]))
# global recalibration (5-fold CV on validation events)
for name, p in (("feature", p_feat), ("init", p_init), ("baseline", base)):
    lp = lg(p).reshape(-1, 10); lse = np.log(np.exp(lp).sum(1, keepdims=True))
    A = np.column_stack([lp.ravel(), (lp - lse).ravel(), np.repeat(lg(pva_any), 10)])
    vf = np.repeat(np.random.default_rng(1).integers(0, 5, len(lp)), 10); out = np.zeros(len(yva))
    for k in range(5):
        out[vf == k] = LogisticRegression(C=10).fit(A[vf != k], yva[vf != k]).decision_function(A[vf == k])
    print(f"  recalibrated ({name:8s})  {roc_auc_score(yva, out):.5f}", flush=True)
