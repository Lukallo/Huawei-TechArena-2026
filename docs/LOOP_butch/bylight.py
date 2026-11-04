import sys; sys.path.insert(0, "/root/w/s")
import numpy as np
from wauc import Sc, E
T = np.load("/root/w/dl/data_npz/data/train.npz"); Z = np.load("/root/w/yva.npz")
ev = Z["ev"].reshape(-1, 10)[:, 0]; u = T["e_user"][ev]; ts = T["e_ts"][ev]
pre = T["e_ts"] < 1737676800; nev = np.bincount(T["e_user"][pre], minlength=T["e_user"].max() + 1)[u]
grp = np.digitize(nev, [1, 4, 15])        # 0 none, 1: 1-3, 2: 4-14, 3: 15+ events before C4
L = lambda f: np.load(f).astype(float).ravel()
p5 = Sc(L("/root/w/dl/box2_PROBE_P5_va.npy"))
F = {"P10 (J6)": "/root/w/dl/P10_va.npy", "P7": "/root/w/cand/box2_PROBE_P7_va.npy", "P6 (s2pt)": "/root/w/dl/box2_PROBE_P6_va.npy", "P5-P4 (W6b)": None}
print("events per group (0 / 1-3 / 4-14 / 15+ events < C4):", np.bincount(grp))
for k, f in F.items():
    if f is None: a, b = p5, Sc(L("/root/w/dl/box2_PROBE_P4_va.npy"))
    else: a, b = Sc(L(f)), p5
    out = [a.auc((grp == gi).astype(float)) - b.auc((grp == gi).astype(float)) for gi in range(4)]
    print(f"{k}: by user activity " + " ".join(f"{x * 1e6:+.1f}" for x in out) + "  e-6")
