"""Cliff check of the day-0 hybrid: X in 6..48 h x early config, on all rows and on confirm half 1. Also k6-early and altA by time.
python cliff.py > cliff.txt"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, "C:/ta/night-luka/phase2/loop/night-luka/C")
from hitlib import load
S = "C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad"
INP = "C:/Users/luka/Documents/Huawei/phase-2-round-2-input"; LAB = "C:/Users/luka/Documents/Huawei/phase-2-round-2-labels.csv"
preds = {"ref": f"{S}/r4dry/p_ref.csv", "m0.15": "C:/ta/night-luka/phase2/loop/night-luka/C/r3/m015/p_miss_m0.15_d0.1.csv",
         "m0.2": f"{S}/r4dry/p_miss_m0.2_d0.1.csv", "m0.3": f"{S}/r4dry/p_miss_m0.3_d0.1.csv",
         "m0.2_d0.2": f"{S}/r4dry/p_miss_m0.2_d0.2.csv", "k6": f"{S}/r4dry/p_k6.csv", "k4": f"{S}/r4dry/p_k4.csv",
         "altA": f"{S}/r4dry/p_altA.csv"}
c, H, names = load(INP, LAB, preds)
x = pd.read_csv(f"{INP}/x_pred.csv"); T0 = x.timestamp.min()
hrs = (c.timestamp.to_numpy() - T0) / 3600; half = c.half.to_numpy(); u = pd.factorize(c.user_id)[0]; U = u.max() + 1
def st(d, m):
    g = np.bincount(u[m], weights=d[m], minlength=U); k = np.bincount(u[m], minlength=U) > 0
    return d[m].mean() * 100, np.sqrt(k.sum()) * g[k].std() / m.sum() * 100
ref = H[:, 0]; XS = [6, 12, 18, 24, 30, 36, 42, 48, 60, 72, 120]
for scope, m in (("ALL rows", np.ones(len(c), bool)), ("CONFIRM half 1", half == 1), ("select half 0", half == 0)):
    print(f"\n== {scope}: hybrid diff vs ref, pts (SE) ; X=120 = config all round ==")
    print("  cfg      " + "".join(f"{'X'+str(X):>14s}" for X in XS))
    for n in ("m0.15", "m0.2", "m0.3", "m0.2_d0.2", "k6", "k4"):
        j = names.index(n); row = ""
        for X in XS:
            d = np.where(hrs < X, H[:, j], ref) - ref; a, s = st(d, m); row += f"{a:+7.2f} ({s:.2f})"
        print(f"  {n:8s} " + row)
print("\n== altA by time window (all rows): diff vs ref restricted to rows in window, pts per row in window ==")
j = names.index("altA")
for lo, hi in ((0, 12), (12, 24), (24, 36), (36, 48), (48, 72), (72, 121)):
    m = (hrs >= lo) & (hrs < hi); print(f"  h[{lo},{hi}) {st(H[:, j] - ref, m)[0]:+.2f} ({st(H[:, j] - ref, m)[1]:.2f})")
print("\n== per-window gain of each early config (pts per row in window, all rows) ==")
for n in ("m0.15", "m0.2", "m0.3", "k6"):
    j = names.index(n)
    print(f"  {n:6s} " + " ".join(f"[{lo},{hi}) {st(H[:, j]-ref, (hrs>=lo)&(hrs<hi))[0]:+.2f}" for lo, hi in ((0,6),(6,12),(12,18),(18,24),(24,30),(30,36),(36,42),(42,48),(48,72))))
