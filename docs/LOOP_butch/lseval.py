"""Evaluate a column-subset blend vs P5. python lseval.py LSDIR [P5HONDIR]
OFFS_LS / OFFS_P5 = 'file:g,...' offsets added on the probit scale (same as box2_combo_va OFF). Writes LSDIR/ls_va.npy (full-val bag-16 in-sample)."""
import sys, os; sys.path.insert(0, "/root/w/s")
import numpy as np
from blendrep import X, y, n, names, score, wblend, R, J
from scipy.stats import rankdata
from scipy.special import ndtri
from sklearn.metrics import roc_auc_score
d = sys.argv[1]; hd = sys.argv[2] if len(sys.argv) > 2 else "/root/w/hon"
L = lambda f: np.load("/root/w/dl/" + f).astype(float).ravel()
def offs(spec): return sum((float(g) * L(f) for f, g in (x.split(":") for x in spec.split(",") if x)), np.zeros(n))
O_ls, O_p5 = offs(os.environ.get("OFFS_LS", "")), offs(os.environ.get("OFFS_P5", "fm_f24_va.npy:0.07,box3_r102_va.npy:0.02,box2_r95m_va.npy:0.147,box2_r95d_va.npy:0.059,wolf_w6b_va.npy:0.034"))
H = np.repeat(np.random.default_rng(42).random(n // 10) < 0.5, 10)
wf = np.mean([np.load(f"{d}/full_{1000 + b}.npy") for b in range(16)], 0)
va = score(wf) + O_ls; np.save(f"{d}/ls_va.npy", va)
p5 = np.load("/root/w/dl/box2_PROBE_P5_va.npy")
print("weights:", {k: round(v, 3) for k, v in zip(names, wf) if v})
print(f"in-sample: LS {roc_auc_score(y, va):.6f}  P5 {roc_auc_score(y, p5):.6f}  gap {roc_auc_score(y, va) - roc_auc_score(y, p5):+.6f}")
def hon(dd, pref, O):
    res = []
    for side, te in ((0, ~H), (1, H)):     # weights fit on house half `side`, scored on the other half
        w = np.mean([np.load(f"{dd}/{pref}{side}_{5000 + b}.npy") for b in range(16)], 0)
        s = score(w, te) + O[te]; res.append(roc_auc_score(y[te], s))
    return np.array(res)
a = hon(d, "h", O_ls); b = hon(hd, "h", O_p5)
print(f"honest (bag-16 per house half, scored on the other): LS {a.round(6)}  P5 {b.round(6)}  gap per half {(a - b).round(6)} mean {(a - b).mean():+.6f}")
