"""Q1c: noise-only analogue of 'select on round 3, apply in round 4': random user splits of round 2 (select users A,
confirm users B), all days. Plus per-day diffs (horizon view). Run: python userhalf_boot.py > userhalf_boot.txt"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hitlib import load, diff_se
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stability.py")).read().split("c, H, names = load")[0])
c, H, names = load(INP, LAB, preds)
D = H - H[:, [0]]; day = c.day.to_numpy(); u = pd.factorize(c.user_id)[0]; U = u.max() + 1
print("== per-day diff vs ref (pts) ==")
for j in range(1, len(names)):
    print(f"  {names[j]:18s} " + " ".join(f"{D[day == k, j].mean()*100:+6.2f}" for k in range(5)))
g = np.zeros((U, D.shape[1])); np.add.at(g, u, D); n = np.bincount(u, minlength=U).astype(float)
# sub-group per-user sums for the halves / day checks inside the select users
gd = {k: np.zeros((U, D.shape[1])) for k in ("e", "l")}
np.add.at(gd["e"], u[day <= 1], D[day <= 1]); np.add.at(gd["l"], u[day >= 2], D[day >= 2])
r4idx = [names.index(x) for x in R4[1:]]; allidx = list(range(1, len(names)))
rng = np.random.default_rng(7)
RULES = {"2SE+halves": (2.0, 0.0, "d"), "2.5SE+halves": (2.5, 0.0, "d"), "3SE+halves": (3.0, 0.0, "d"),
         "2.5SE+halves pick-by-LB": (2.5, 0.0, "lb"), "2SE+halves+gain>=0.3": (2.0, 0.3, "d"), "argmax": (None, 0, "d")}
print("\n== random user split 50/50 (B=1000): select on A (rule incl. random sub-halves of A both > 0), confirm on B ==")
for setn, idx in (("r4", r4idx), ("wide", allidx)):
    res = {k: [] for k in RULES}
    for b in range(1000):
        A = rng.random(U) < 0.5; sub = rng.random(U) < 0.5
        gA, gB = g[A], g[~A]; NA, NB = n[A].sum(), n[~A].sum()
        d = gA.sum(0) / NA * 100; se = np.sqrt(A.sum()) * gA.std(0) / NA * 100
        dB = gB.sum(0) / NB * 100
        hp = (g[A & sub].sum(0) > 0) & (g[A & ~sub].sum(0) > 0)
        for rn, (z, mg, by) in RULES.items():
            if z is None: j = max(idx, key=lambda j: d[j]); res[rn].append((1, dB[j])); continue
            ok = (d > z * se) & hp & (d > mg)
            cand = [j for j in idx if ok[j]]
            if not cand: res[rn].append((0, 0.0)); continue
            key = (lambda j: d[j]) if by == "d" else (lambda j: d[j] - z * se[j])
            j = max(cand, key=key); res[rn].append((1, dB[j]))
    for rn, r in res.items():
        r = np.array(r); sw = r[:, 0] == 1
        print(f"  {setn:4s} {rn:26s} switch {sw.mean()*100:5.1f}%  P(conf<0|switch) {(r[sw,1]<0).mean()*100 if sw.any() else float('nan'):5.1f}%"
              f"  mean conf|switch {r[sw,1].mean() if sw.any() else float('nan'):+.3f}  E[gain] {r[:,1].mean():+.3f}")
