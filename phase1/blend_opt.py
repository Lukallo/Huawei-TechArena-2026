"""Optimise rank-blend weights over all available validation predictions, with event-level cross-validation."""
import numpy as np, glob, os
from scipy.stats import rankdata
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
y = np.load("data/psk_yva.npy"); ne = len(y) // 10
cols = open("data/cols.txt").read().split("\n")
comps = {"xgb_backbone": np.load("data/psk_xgb_va.npy"), "lgb_backbone": np.load("data/psk_bb_va.npy"), "lgb_nobb": np.load("data/psk_pva_lgb.npy")}
if os.path.exists("data/jnt_pva_lgb.npy") and (np.load("data/jnt_yva.npy") == y).all(): comps["lgb_joint"] = np.load("data/jnt_pva_lgb.npy")
for f in sorted(glob.glob("data/psk_nn_va_d*_s*.npy")): comps["nn_" + os.path.basename(f)[10:-4]] = np.load(f)
Xva = np.load("data/psk_Xva.npy", mmap_mode="r")
try:
    comps["structural"] = np.asarray(Xva[:, cols.index("postF_pclick")])
except (ValueError, IndexError):
    pass
names = list(comps); R = np.column_stack([rankdata(comps[n]) / len(y) for n in names])
for n, r in zip(names, R.T): print(f"  {n:14s} {roc_auc_score(y, r):.5f}")
fold = np.repeat(np.random.default_rng(0).integers(0, 2, ne), 10)
def fit_w(mask):
    def neg(w):
        w = np.abs(w) / np.abs(w).sum(); return -roc_auc_score(y[mask], R[mask] @ w)
    w0 = np.ones(len(names)) / len(names)
    r = minimize(neg, w0, method="Powell", options=dict(maxiter=3000, xtol=1e-3))
    return np.abs(r.x) / np.abs(r.x).sum()
oof = np.zeros(len(y)); W = []
for k in (0, 1):
    w = fit_w(fold != k); W.append(w); oof[fold == k] = R[fold == k] @ w
print("weights per fold:", [dict(zip(names, np.round(w, 3))) for w in W])
print(f"cross-validated optimised blend: {roc_auc_score(y, oof):.5f}")
ref = 0.7 * R[:, names.index("lgb_backbone")] + 0.3 * np.mean([R[:, i] for i, n in enumerate(names) if n.startswith("nn_d64")], 0)
print(f"reference (v19-style 70/30): {roc_auc_score(y, ref):.5f}")
Y = y.reshape(ne, 10); rng = np.random.default_rng(1); d = []
for _ in range(200):
    i = rng.integers(0, ne, ne); d.append(roc_auc_score(Y[i].ravel(), oof.reshape(ne, 10)[i].ravel()) - roc_auc_score(Y[i].ravel(), ref.reshape(ne, 10)[i].ravel()))
print(f"optimised vs reference: paired {np.mean(d):+.5f} (95% CI {np.percentile(d, 2.5):+.5f} .. {np.percentile(d, 97.5):+.5f})")
np.save("blend_weights.npy", np.mean(W, 0)); open("blend_names.txt", "w").write("\n".join(names))
