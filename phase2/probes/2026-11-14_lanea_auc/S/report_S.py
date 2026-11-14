"""Executor S (PREREG2 row S): paired 1,000-resample user bootstrap, shipped vs A3, decider = slate_acc."""
import os, re, numpy as np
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
        for v in ("ship", "A3", "ctr", "mode2"):
            r = ld(sp, s, v); assert (r["users"] == users).all()
            a, sa = bs(r["auc"]); c, sc = bs(r["acc"])
            line = f"  {v:<5} AUC {a:.4f}+-{sa:.4f} acc {c:.4f}+-{sc:.4f}"
            if v == "A3":
                dc, sdc = bs(r["acc"] - base["acc"]); da, sda = bs(r["auc"] - base["auc"])
                Z[(sp, s)] = (dc, sdc)
                line += f" | vs ship acc {dc:+.4f}+-{sdc:.4f} (z {dc/sdc:+.2f}) AUC {da:+.4f}+-{sda:.4f} (z {da/sda:+.2f})"
                for b in ("ctr", "mode2"):
                    rb = ld(sp, s, b); d1, s1 = bs(r["acc"] - rb["acc"]); d2, s2 = bs(r["auc"] - rb["auc"])
                    line += f" | vs {b} acc {d1:+.4f} (z {d1/s1:+.1f}) AUC {d2:+.4f} (z {d2/s2:+.1f})"
            print(line)
ctl = {sp: float(re.search(r"control A3.*AUC ([0-9.]+)", open(os.path.join(H, f"run_{sp}_s0.out")).read()).group(1)) for sp in "AB"}
print("control A3 within-slate AUC:", ctl)
c1 = all(Z[(sp, 0)][0] / Z[(sp, 0)][1] >= 2 for sp in "AB")
c2 = all(Z[(sp, 1)][0] > 0 for sp in "AB")
c3 = all(v < 0.52 for v in ctl.values())
print(f"RULE S (A3, decider slate_acc): clause1 (z>=2 on A and B, seed 0) {c1}; clause2 (>0 on both, seed 1) {c2}; "
      f"clause3 (control<0.52 both) {c3} -> {'PASS' if c1 and c2 and c3 else 'FAIL'}")
