"""seed spread of the P5 blend: seed s uses bag halves rng(1000+16s+b) (s=0 == shipped) and honest halves rng(5000+16s+b)."""
import sys, os; sys.path.insert(0, "/root/w/s")
import numpy as np
from blendrep import y, n, names, score
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
L = lambda f: np.load("/root/w/dl/" + f).astype(float).ravel()
O = 0.07 * L("fm_f24_va.npy") + 0.02 * L("box3_r102_va.npy") + 0.147 * L("box2_r95m_va.npy") + 0.059 * L("box2_r95d_va.npy") + 0.034 * L("wolf_w6b_va.npy")
H = np.repeat(np.random.default_rng(42).random(n // 10) < 0.5, 10)
p5 = np.load("/root/w/dl/box2_PROBE_P5_va.npy"); ins, hon, W = [], [], []
for s in range(int(sys.argv[1]) if len(sys.argv) > 1 else 8):
    w = np.mean([np.load(f"/root/w/bag/cnt_{1000 + 16 * s + b}.npy") for b in range(16)], 0); W.append(w)
    va = score(w) + O; ins.append(roc_auc_score(y, va))
    h = []
    for side, te in ((0, ~H), (1, H)):
        wh = np.mean([np.load(f"/root/w/hon/h{side}_{5000 + 16 * s + b}.npy") for b in range(16)], 0)
        h.append(roc_auc_score(y[te], score(wh, te) + O[te]))
    hon.append(np.mean(h))
    print(f"seed {s}: in-sample {ins[-1]:.6f} (vs P5 {ins[-1] - roc_auc_score(y, p5):+.7f}) honest {hon[-1]:.6f} halves {np.round(h, 6)} | spearman vs P5 {spearmanr(va, p5)[0]:.6f}", flush=True)
ins, hon = np.array(ins), np.array(hon)
print(f"SPREAD in-sample sd {ins.std(ddof=1):.7f} range {ins.max() - ins.min():.7f} | honest sd {hon.std(ddof=1):.7f} range {hon.max() - hon.min():.7f} mean {hon.mean():.6f}")
Wn = np.array(W) / 48; print("weight sd per member (/48):", {k: round(float(v), 4) for k, v in zip(names, Wn.std(0)) if v > 0.005})
