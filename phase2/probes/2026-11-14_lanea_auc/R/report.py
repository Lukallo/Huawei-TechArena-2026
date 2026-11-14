"""Paired 1,000-resample user bootstrap over R's res_*.npz (same as A/report.py) and the PREREG2 rule for R1 (R2 reported only)."""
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
        for v in ("ship", "R1", "R2", "ctr", "mode2"):
            r = ld(sp, s, v); assert (r["users"] == users).all()
            a, sa = bs(r["auc"]); line = f"  {v:<5} AUC {a:.4f}+-{sa:.4f} acc {r['acc'].mean():.4f}"
            if v != "ship":
                da, sda = bs(r["auc"] - base["auc"]); dc, sdc = bs(r["acc"] - base["acc"])
                Z[(sp, s, v)] = (da, sda)
                line += f" | vs ship AUC {da:+.4f}+-{sda:.4f} (z {da / sda:+.2f}) acc {dc:+.4f}+-{sdc:.4f} (z {dc / sdc:+.2f})"
            if v in ("R1", "R2"):
                for b in ("ctr", "mode2"):
                    d, sd = bs(r["auc"] - ld(sp, s, b)["auc"]); line += f" | vs {b} {d:+.4f} (z {d / sd:+.1f})"
            print(line)
ctl = {}
for sp, f in (("A", "ctl_A_s0.out"), ("B", "run_B_s0.out")):
    m = re.search(r"control R1 .*?AUC ([0-9.]+) \+- ([0-9.]+).*trees (\d+)", open(os.path.join(H, f)).read())
    ctl[sp] = float(m.group(1)); print(f"control R1 split {sp}: {m.group(1)} +- {m.group(2)}, trees {m.group(3)} ({f})")
c1 = all(Z[(sp, 0, "R1")][0] / Z[(sp, 0, "R1")][1] >= 2 for sp in "AB")
c2 = all(Z[(sp, 1, "R1")][0] > 0 for sp in "AB")
c3 = all(v < 0.52 for v in ctl.values())
print(f"RULE R1: clause1 (z>=2 on A and B, seed 0) {c1}; clause2 (>0 on both, seed 1) {c2}; clause3 (control<0.52) {c3}"
      f" -> {'PASS' if c1 and c2 and c3 else 'FAIL'}")
