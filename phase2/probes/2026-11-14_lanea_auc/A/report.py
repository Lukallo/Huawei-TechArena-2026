"""Paired 1,000-resample user bootstrap over the res_*.npz of laneA_item.py, and the PREREG rule for A3."""
import os, numpy as np
H = os.path.dirname(os.path.abspath(__file__))
ld = lambda sp, s, v: np.load(os.path.join(H, f"res_{sp}_s{s}_{v}.npz"))
Z = {}
for sp in "AB":
    for s in (0, 1):
        base = ld(sp, s, "ship"); users = base["users"]
        uu, inv = np.unique(users, return_inverse=True)
        dr = np.random.default_rng(s).integers(0, len(uu), (1000, len(uu)))
        n = np.bincount(inv).astype(float)
        def bs(d):
            sm = np.bincount(inv, weights=d); return d.mean(), (sm[dr].sum(1) / n[dr].sum(1)).std()
        print(f"== split {sp} seed {s}: {len(users):,} slates, {len(uu):,} users")
        for v in ("ship", "A1", "A2", "A3", "ctr", "mode2"):
            r = ld(sp, s, v); assert (r["users"] == users).all()
            a, sa = bs(r["auc"]); line = f"  {v:<5} AUC {a:.4f}+-{sa:.4f} acc {r['acc'].mean():.4f}"
            if v != "ship":
                da, sda = bs(r["auc"] - base["auc"]); dc, sdc = bs(r["acc"] - base["acc"])
                Z[(sp, s, v)] = (da, sda)
                line += f" | vs ship AUC {da:+.4f}+-{sda:.4f} (z {da / sda:+.2f}) acc {dc:+.4f}+-{sdc:.4f} (z {dc / sdc:+.2f})"
            if v in ("A1", "A2", "A3"):
                for b in ("ctr", "mode2"):
                    d, sd = bs(r["auc"] - ld(sp, s, b)["auc"]); line += f" | vs {b} {d:+.4f} (z {d / sd:+.1f})"
            print(line)
ctl = {"A": 0.4887, "B": 0.4726}   # from run_A_s0.out / run_B_s0.out
c1 = all(Z[(sp, 0, "A3")][0] / Z[(sp, 0, "A3")][1] >= 2 for sp in "AB")
c2 = all(Z[(sp, 1, "A3")][0] > 0 for sp in "AB")
c3 = all(v < 0.52 for v in ctl.values())
print(f"RULE A3: clause1 (z>=2 on A and B, seed 0) {c1}; clause2 (>0 on both, seed 1) {c2}; clause3 (control<0.52) {c3}"
      f" -> {'PASS' if c1 and c2 and c3 else 'FAIL'}")
