import sys; sys.path.insert(0, "/root/w/s")
import numpy as np
from scipy.stats import rankdata
from scipy.special import ndtri
from sklearn.linear_model import LogisticRegression
from wauc import Sc, E
L = lambda f: np.load(f).astype(np.float64).ravel(); u = lambda v: rankdata(v) / len(v)
s = ndtri(rankdata(0.6 * u(L("/root/w/dl/box2_PROBE_P5_va.npy")) + 0.4 * u(L("/root/w/cand/box2_PROBE_P9_va.npy"))) / (E * 10 + 1))
T = np.load("/root/w/dl/data_npz/data/train.npz"); Z = np.load("/root/w/yva.npz"); y = Z["y"].astype(int)
ev = Z["ev"].reshape(-1, 10)[:, 0]; hl = np.diff(T["h_off"])[ev]; hb = np.digitize(hl, [1, 3, 6, 15]); hbr = np.repeat(hb, 10)
lab = ["0", "1-2", "3-5", "6-14", "15+"]; one = np.ones(E); a0 = Sc(s).auc(one)
print("events per bucket:", dict(zip(lab, np.bincount(hb))), "| has-click rate:", dict(zip(lab, np.round([y.reshape(-1, 10)[hb == b].max(1).mean() for b in range(5)], 3))))
npos = np.array([((hbr == i) & (y == 1)).sum() for i in range(5)]); nneg = np.array([((hbr == j) & (y == 0)).sum() for j in range(5)]); tot = npos.sum() * nneg.sum()
print("RAY 5x5 block AUC (row = positive's bucket, col = negative's) [pair share]:")
for i in range(5):
    sp = np.sort(s[(hbr == i) & (y == 1)]); row = []
    for j in range(5):
        sn = np.sort(s[(hbr == j) & (y == 0)]); a = (np.searchsorted(sn, sp, "left") + np.searchsorted(sn, sp, "right")).sum() / 2 / (len(sp) * len(sn))
        row.append(f"{a:.4f}[{len(sp) * len(sn) / tot:.3f}]")
    print(f"  pos {lab[i]:>4}: " + " ".join(row))
for i in range(5): print(f"  bucket {lab[i]}: mean score {s[hbr == i].mean():+.3f}, within-bucket AUC {Sc(s).auc((hb == i).astype(float)):.4f}")
# proxy: replace h_len = 0 rows' scores by their segment (bucket) mean -> how much of the metric do cold-user scores carry?
s0 = s.copy(); m0 = hbr == 0; s0[m0] = s[m0].mean()
print(f"PROXY h_len=0 scores -> bucket mean: delta {(Sc(s0).auc(one) - a0) * 1e6:+.1f}e-6 (cold rows {m0.sum()})")
s1 = s.copy(); m1 = hbr <= 1; s1[m1] = s[m1].mean(); print(f"PROXY h_len<=2 scores -> their mean: delta {(Sc(s1).auc(one) - a0) * 1e6:+.1f}e-6")
# per-bucket Platt (intercept + slope) on s, fit on train half by logistic regression, read on test half
dw = L("/root/w/dl/vincent_delayw_va.npy")[::10]; aw = L("/root/w/butch_actw4d_fine_va.npy")[::10]
rng = np.random.default_rng(0); halves = []
for rep in range(2): h = rng.random(E) < 0.5; halves += [h, ~h]
def platt(bins, tag):
    br = np.repeat(bins, 10); out = {k: [] for k in ("std", "delay", "act")}
    for k in range(4):
        tr = np.repeat(halves[k], 10); te = ~halves[k]
        Xf = np.zeros((len(s), 10)); Xf[np.arange(len(s)), br] = 1; Xf[np.arange(len(s)), 5 + br] = s
        m = LogisticRegression(C=1e4, fit_intercept=False, max_iter=2000).fit(Xf[tr], y[tr]); s2 = Xf @ m.coef_.ravel()
        A, B = Sc(s2), Sc(s)
        for leg, w in (("std", te.astype(float)), ("delay", te * dw), ("act", te * aw)): out[leg].append(A.auc(w) - B.auc(w))
    print(f"{tag}: " + " | ".join(f"{leg} select [{v[0]*1e6:+.1f} {v[1]*1e6:+.1f}] confirm [{v[2]*1e6:+.1f} {v[3]*1e6:+.1f}]e-6" for leg, v in out.items()), flush=True)
platt(hb, "PER-BUCKET PLATT real buckets")
for k in range(2): platt(np.random.default_rng(200 + k).permutation(hb), f"PER-BUCKET PLATT placebo {k}")
