"""Paired 1,000-resample user bootstrap over U's res_*.npz, and the PREREG2 rule for decision variant U."""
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
        for v in ("ship", "U", "Udclk", "ctr", "mode2"):
            r = ld(sp, s, v); assert (r["users"] == users).all()
            a, sa = bs(r["auc"]); line = f"  {v:<5} AUC {a:.4f}+-{sa:.4f} acc {r['acc'].mean():.4f}"
            if v != "ship":
                da, sda = bs(r["auc"] - base["auc"]); dc, sdc = bs(r["acc"] - base["acc"])
                Z[(sp, s, v)] = (da, sda)
                line += f" | vs ship AUC {da:+.4f}+-{sda:.4f} (z {da / sda:+.2f}) acc {dc:+.4f}+-{sdc:.4f} (z {dc / sdc:+.2f})"
            if v in ("U", "Udclk"):
                for b in ("ctr", "mode2"):
                    d, sd = bs(r["auc"] - ld(sp, s, b)["auc"]); line += f" | vs {b} {d:+.4f} (z {d / sd:+.1f})"
            print(line)
ctl = {}
for sp in "AB":
    m = re.search(r"control U .*?AUC ([0-9.]+)", open(os.path.join(H, f"run_{sp}_s0.out")).read()); ctl[sp] = float(m.group(1))
c1 = all(Z[(sp, 0, "U")][0] / Z[(sp, 0, "U")][1] >= 2 for sp in "AB")
c2 = all(Z[(sp, 1, "U")][0] > 0 for sp in "AB")
c3 = all(v < 0.52 for v in ctl.values())
print(f"control U: {ctl}")
print(f"RULE U: clause1 (z>=2 on A and B, seed 0) {c1}; clause2 (>0 on both, seed 1) {c2}; clause3 (control<0.52) {c3}"
      f" -> {'PASS' if c1 and c2 and c3 else 'FAIL'}")
