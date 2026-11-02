"""A2b: average of joint-MAP restarts at beta 14 vs the single sphfit-start fit (A2), both as a cross-fitted residual over A1
(fm_d3_common.Gate.one, 4 user folds, g fit on 3). Also the A2 one-column analogue over A1 at fixed g = 0.105 (in-sample g),
paired per fold. Bar: average beats A2 by >= +0.00005 with >= 3/4 folds. Leak: scores label-free; labels only in the gate."""
import sys, glob, os
_FMR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))
sys.path.insert(0, _FMR); sys.path.insert(0, _FMR + "/docs/LOOP_feinmaster/diag")
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score as AUC
from fm_d3_common import Gate, cen, load_a1, within_auc
y, ri, blend, s0 = load_a1()
fs = sorted(glob.glob(f"{_FMR}/data/fm_a2b_b14_o2_s*_n0.3_va.npy")); ref = np.load(f"{_FMR}/data/fm_a2b_b14_o2_s0_n0_va.npy")
print("restarts:", [os.path.basename(f) for f in fs])
S = [ref] + [np.load(f) for f in fs]
for i, s in enumerate(S): print(f"  seed {i}: within {within_auc(s, y):.4f}  rho-within vs seed0 {spearmanr(cen(s), cen(ref))[0]:+.4f}")
avg = np.mean([cen(s) for s in S], 0)
print(f"  average of {len(S)}: within {within_auc(avg, y):.4f}")
G = Gate(y, s0, len(y) // 10)
dA, _, _ = G.one(cen(ref), "A2 (seed 0, sphfit start) over A1")
dV, _, _ = G.one(cen(avg), f"average of {len(S)} restarts over A1")
for i in range(1, len(S)): G.one(cen(S[i]), f"restart seed {i} over A1")
G.one(cen(np.random.default_rng(1).standard_normal(len(y))), "noise control")
d = dV - dA; print(f"AVERAGE minus A2 (cross-fit residual) {d.mean():+.6f} folds {np.round(d, 6)} ({(d > 0).sum()}/4 > 0)  bar +0.00005 3/4: {'PASS' if d.mean() >= 5e-5 and (d > 0).sum() >= 3 else 'FAIL'}")
fx = lambda c: np.array([AUC(y[G.fold == f], (s0 + 0.105 * c)[G.fold == f]) - G.base[f] for f in range(4)])
a, v = fx(cen(ref)), fx(cen(avg)); print(f"fixed g 0.105: A2 {a.mean():+.6f}, average {v.mean():+.6f}, diff {np.mean(v - a):+.6f} folds {np.round(v - a, 6)}")
np.save(f"{_FMR}/data/fm_a2b_b14_avg_va.npy", avg)
