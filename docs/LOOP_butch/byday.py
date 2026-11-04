import sys; sys.path.insert(0, "/root/w/s")
import numpy as np
from wauc import Sc, E
Z = np.load("/root/w/yva.npz"); T = np.load("/root/w/dl/data_npz/data/train.npz")
day = ((T["e_ts"][Z["ev"].reshape(-1, 10)[:, 0]] - 1737676800) // 86400).astype(int)   # 0,1,2 after C4
L = lambda f: np.load(f).astype(np.float64).ravel(); D = "/root/w/dl/"; C = "/root/w/cand/"
P = {"P2": L(D + "box2_PROBE_P2_va.npy"), "P4": L(D + "box2_PROBE_P4_va.npy"), "P5": L(D + "box2_PROBE_P5_va.npy"), "P6": L(D + "box2_PROBE_P6_va.npy"),
     "P7": L(C + "box2_PROBE_P7_va.npy"), "P9": L(C + "box2_PROBE_P9_va.npy"), "14a": L(D + "box2_combo14a_va.npy")}
P["P10"] = P["P5"] + 0.4 * L(D + "box4_L1_va.npy")
S = {k: Sc(v) for k, v in P.items()}
pairs = [("P2", "14a", "+0.000043"), ("P4", "P2", "+0.000083"), ("P5", "P4", "+0.000036"), ("P6", "P5", "-0.000016"), ("P9", "P5", "-0.000039"), ("P7", "P5", "n/a"), ("P9", "P7", "n/a"), ("P10", "P5", "n/a")]
print("events per val day:", np.bincount(day))
for a, b, pub in pairs:
    out = []
    for d in range(3):
        w = (day == d).astype(float); out.append(S[a].auc(w) - S[b].auc(w))
    one = np.ones(E); tot = S[a].auc(one) - S[b].auc(one)
    sl = np.polyfit([0, 1, 2], out, 1)[0]
    print(f"{a}-{b}: all {tot:+.6f} | day0 {out[0]:+.6f} day1 {out[1]:+.6f} day2 {out[2]:+.6f} | slope/day {sl:+.6f} | public {pub}")
