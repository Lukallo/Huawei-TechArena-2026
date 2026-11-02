"""A2 seed stability (Nihal C): per seed k, candidate over the box_r7joint_refit pool = S + R + 0.105 cen(j_k) (same form as A3/a2r7),
written as data/fm_a2s_r7_<tag>_va.npy (pool row order) for fm_gate; plus the residual view (Gate over S, fixed g; J cross-fit over S + R).
Seeds: s0 = sphfit start (A2 itself), s1-s4 = sphfit + 0.1 N(0,1); 'avg' = mean of cen(j) over the 5.  Leak: label-free; labels only in gates."""
import sys, json, os
_FMR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))
sys.path.insert(0, _FMR); sys.path.insert(0, _FMR + "/docs/LOOP_feinmaster/diag")
import numpy as np
from scipy.stats import norm, spearmanr
from sklearn.metrics import roc_auc_score as AUC
from fm_d3_common import Gate, cen
from fm_cohorts import rk, within_auc
BOX = os.path.expanduser("~/fm_pool_r7/pool_box_r7joint_refit"); P = os.path.expanduser("~/fm_a2box")
pr = lambda b: norm.ppf(np.clip(b, 1e-6, 1 - 1e-6))
z = np.load(BOX + ".npz", allow_pickle=False); W = json.load(open(BOX + ".json"))["weights"]; y = z["y_va"].astype(np.int8)
S = pr(rk(sum(w * rk(z[f"va_{k}"]) for k, w in W.items()))); R = np.load(f"{P}/a1terms_va.npy")
D = f"{_FMR}/data"
seeds = {"s0": f"{D}/fm_a2b_b14_o2_s0_n0_va.npy"} | {f"s{k}": f"{D}/fm_a2b_b14_o2_s{k}_n0.1_va.npy" for k in range(1, 5)}
J = {k: cen(np.load(f)) for k, f in seeds.items()}
J["avg"] = cen(np.mean([J[k] for k in seeds], 0))
ref = cen(np.load(f"{D}/fm_joint_b14_va.npy")); print(f"s0 vs A2 j14 rho {spearmanr(J['s0'], ref)[0]:.6f}")
G = Gate(y, S, len(y) // 10); G2 = Gate(y, S + R, len(y) // 10)
rows = []
for k, j in J.items():
    c = S + R + 0.105 * j; np.save(f"{D}/fm_a2s_r7_{k}_va.npy", c)
    fx = np.array([AUC(y[G.fold == f], c[G.fold == f]) - G.base[f] for f in range(4)])
    print(f"{k}: within {within_auc(j, y):.4f}  rho vs s0 {spearmanr(j, J['s0'])[0]:.4f}  | fixed A2 over refit {fx.mean():+.6f} folds {np.round(fx, 5)}")
    d, gs, _ = G2.one(j, f"{k}: J cross-fit over refit + R")
