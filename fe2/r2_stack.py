"""Residual booster over the base: LightGBM with init_score = LR(probit(rank(base))) on pre-cutoff row/event features
(no base in features). Column = learned additive correction. va column is out-of-fold (4 event folds, seed 3);
d6 and ev columns come from the model fit on all va (so d6 is a true out-of-time check).
  python fe2/r2_stack.py NAME [feature,list|all] [drop,list]"""
import sys, numpy as np, lightgbm as lgb
from scipy.stats import rankdata, norm
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, "fe2"); from r2_gate import run
name = sys.argv[1]; keep = sys.argv[2] if len(sys.argv) > 2 else "all"; drop = sys.argv[3].split(",") if len(sys.argv) > 3 else []
z = np.load("data/r8/pool_r6_rg.npz"); t = np.load("data/train.npz"); y = z["y_va"].astype(int)
ev = {"va": t["r_ev"][z["va_rowidx"]], "d6": t["r_ev"][np.load("data/r8/d6/box5_d6_rows.npy")]}
e = np.load("data/eval.npz"); pos = np.searchsorted(np.sort(e["r_rowid"]), z["ev_rowid"]); ev["ev"] = e["r_ev"][np.argsort(e["r_rowid"])[pos]]
def mat(n):
    R = dict(np.load(f"fe2/r2_rows_{n}.npz")); u, inv = np.unique(ev[n], return_inverse=True)
    for k in ("ictr", "ipop", "ictr24", "ipop24", "ilastclk"):
        R[k + "_dm"] = R[k] - (np.bincount(inv, weights=R[k]) / np.bincount(inv))[inv]
    ks = [k for k in R if (keep == "all" or k in keep.split(",")) and k not in drop]
    return np.c_[[R[k] for k in ks]].T.astype(np.float32), ks
Xv, ks = mat("va"); X6, _ = mat("d6"); Xe, _ = mat("ev")
pb = norm.ppf((rankdata(np.load("data/r8/box2_PROBE_P5_va.npy")) - .5) / len(y))
P = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_child_samples=3000, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=1)
def fit(m):
    lr = LogisticRegression().fit(pb[m, None], y[m]); init = lr.decision_function(pb[m, None])
    return lgb.train(P, lgb.Dataset(Xv[m], y[m], init_score=init), num_boost_round=250)
ue = np.unique(ev["va"]); fo = np.random.default_rng(3).integers(0, 4, len(ue))[np.searchsorted(ue, ev["va"])]
cva = np.zeros(len(y))
for k in range(4):
    cva[fo == k] = fit(fo != k).predict(Xv[fo == k], raw_score=True)
b = fit(np.ones(len(y), bool)); imp = b.feature_importance("gain"); print(name, "gain:", {k: int(v) for k, v in sorted(zip(ks, imp), key=lambda a: -a[1])[:8]})
c6, ce = b.predict(X6, raw_score=True), b.predict(Xe, raw_score=True)
for s, c in (("va", cva), ("d6", c6), ("ev", ce)): np.save(f"fe2/cols/{name}_{s}.npy", c.astype(np.float32))
line = run(name, cva, c6); open("fe2/r2_results.txt", "a").write(line + "\n")
