import sys; sys.path.insert(0, "/root/w/s")
import numpy as np
from scipy.stats import rankdata
from scipy.special import ndtri
from wauc import Sc, E
L = lambda f: np.load(f).astype(np.float64).ravel(); u = lambda v: rankdata(v) / len(v)
s = ndtri(rankdata(0.6 * u(L("/root/w/dl/box2_PROBE_P5_va.npy")) + 0.4 * u(L("/root/w/cand/box2_PROBE_P9_va.npy"))) / (E * 10 + 1))
T = np.load("/root/w/dl/data_npz/data/train.npz"); Z = np.load("/root/w/yva.npz")
ev = Z["ev"].reshape(-1, 10)[:, 0]; hb = np.digitize(np.diff(T["h_off"])[ev], [1, 3, 6, 15])
dw = L("/root/w/dl/vincent_delayw_va.npy")[::10]; aw = L("/root/w/butch_actw4d_fine_va.npy")[::10]
G = np.round(np.arange(-0.15, 0.1501, 0.025), 3)
rng = np.random.default_rng(0); halves = []
for rep in range(2): h = rng.random(E) < 0.5; halves += [h, ~h]
def run(bins, tag):
    br = np.repeat(bins, 10); out = {k: [] for k in ("std", "delay", "act")}; picks = []
    for k in range(4):
        tr = halves[k].astype(float); te = (~halves[k]); d = np.zeros(5)
        for _ in range(2):                                   # coordinate ascent on buckets 0..3 (15+ = reference)
            for b in range(4):
                best = max(G, key=lambda g: Sc(s + np.r_[d[:b], g, d[b + 1:]][br]).auc(tr)); d[b] = best
        picks.append(d[:4].tolist()); A, B = Sc(s + d[br]), Sc(s)
        for leg, w in (("std", te.astype(float)), ("delay", te * dw), ("act", te * aw)): out[leg].append(A.auc(w) - B.auc(w))
    print(f"{tag}: " + " | ".join(f"{leg} sel [{v[0]*1e6:+.1f} {v[1]*1e6:+.1f}] conf [{v[2]*1e6:+.1f} {v[3]*1e6:+.1f}]" for leg, v in out.items()) + f" e-6 | shifts (0,1-2,3-5,6-14) per half {picks}", flush=True)
run(hb, "PER-BUCKET INTERCEPT (AUC-optimised) real")
run(np.random.default_rng(300).permutation(hb), "placebo")
