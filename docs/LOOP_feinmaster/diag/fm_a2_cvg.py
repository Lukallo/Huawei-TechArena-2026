"""A2 honest number: the A2 weight g cross-fitted INSIDE fm_gate's folds (same 2 reps x 2 event halves, rng seed 0, 48-step Caruana).
Per fold: g = argmax AUC(y_tr, A1_tr + g J_tr) on grid 0..0.2 step 0.005 (train half only); candidate column rank(A1 + g J) (rank is
label-free); Caruana on the train half over base + candidate; AUC on the test half. Also the in-sample-g column (G_IS), A1 alone, and the
base. Usage: POOL=<npz> [POOL_W=<json>] python3 fm_a2_cvg.py A1_VA.npy G_IS   (A1 in pool row order; J = cen(data/fm_joint_b14_va.npy)).
Leak: J/A1 label-free; g and Caruana weights see train-half labels only."""
import os, sys, json
_FMR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))
sys.path.insert(0, _FMR); sys.path.insert(0, _FMR + "/docs/LOOP_feinmaster/diag")
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as AUC
from fm_d3_common import cen
POOL = os.environ["POOL"]; z = np.load(POOL, allow_pickle=False)
W0 = {'tsfx24g': 1, 'mnlx_lsf_k24_seed0': 4, 'mnlx_tsf_k16_seed0': 5, 'mnlx_tsf_k20_seed0': 3, 'mnlx_warm_k12_seed0': 2,
      'tsfxw14g': 1, 'tsfx20g': 2, 'tsfx16g': 8, 'lsfx24g': 6, 'rglgb': 16}
if os.environ.get("POOL_W"): W0 = json.load(open(os.environ["POOL_W"]))["weights"]
rk = lambda v: rankdata(v) / len(v)
y = z["y_va"].astype(np.int8); names = list(W0); X = np.column_stack([rk(z[f"va_{n}"]) for n in names])
A1 = np.load(sys.argv[1]); GIS = float(sys.argv[2]); J = cen(np.load(f"{_FMR}/data/fm_joint_b14_va.npy"))
assert len(A1) == len(y) == len(J)
STEPS = 48
def caruana(X, yy):
    cnt = np.zeros(X.shape[1]); cur = np.zeros(len(X))
    for t in range(STEPS):
        best = max(range(X.shape[1]), key=lambda j: AUC(yy, (cur * t + X[:, j]) / (t + 1)))
        cnt[best] += 1; cur = (cur * t + X[:, best]) / (t + 1)
    return cnt
def held(Xc, tr, te):
    w = caruana(Xc[tr], y[tr]); return AUC(y[te], Xc[te] @ w / w.sum())
grid = np.r_[0:0.2001:0.005]
nE = len(y) // 10; rng = np.random.default_rng(0); res = {k: [] for k in ("base", "a1", "g_is", "g_cv")}; gs = []
for rep in range(2):
    half = np.repeat(rng.random(nE) < 0.5, 10)
    for tr in (half, ~half):
        te = ~tr
        g = max(grid, key=lambda g: AUC(y[tr], A1[tr] + g * J[tr])); gs.append(round(float(g), 3))
        res["base"].append(held(X, tr, te))
        res["a1"].append(held(np.column_stack([X, rk(A1)]), tr, te))
        res["g_is"].append(held(np.column_stack([X, rk(A1 + GIS * J)]), tr, te))
        res["g_cv"].append(held(np.column_stack([X, rk(A1 + g * J)]), tr, te))
        print(f"  fold: g_cv {g:.3f} | " + " ".join(f"{k} {v[-1]:.5f}" for k, v in res.items()), flush=True)
b = np.array(res["base"])
for k in ("a1", "g_is", "g_cv"):
    d = np.array(res[k]) - b; print(f"{k:5s} vs base {d.mean():+.5f} folds {np.round(d, 5)} ({(d > 0).sum()}/4 > 0)")
d = np.array(res["g_cv"]) - np.array(res["a1"]); print(f"g_cv vs a1 (A2 increment, honest) {d.mean():+.5f} folds {np.round(d, 5)} ({(d > 0).sum()}/4 > 0)")
d = np.array(res["g_is"]) - np.array(res["g_cv"]); print(f"g_is - g_cv (in-sample optimism) {d.mean():+.5f} folds {np.round(d, 5)}; g_cv per fold {gs} vs g_is {GIS}")
