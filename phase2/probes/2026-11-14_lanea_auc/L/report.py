"""Paired 1,000-resample user bootstrap over res_f*.npz of learn_curve.py: each f vs f = 1.00 (same test slates)."""
import os, numpy as np
H = os.path.dirname(os.path.abspath(__file__))
ld = lambda f, v: np.load(os.path.join(H, f"res_f{f:03d}_{v}.npz"))
ref = {v: ld(100, v) for v in ("s0_ship", "s1_ship", "ctr")}
users = ref["ctr"]["users"]; uu, inv = np.unique(users, return_inverse=True); n = np.bincount(inv).astype(float)
dr = np.random.default_rng(0).integers(0, len(uu), (1000, len(uu)))
def bs(d):
    sm = np.bincount(inv, weights=d); return d.mean(), (sm[dr].sum(1) / n[dr].sum(1)).std()
print(f"{len(users):,} slates, {len(uu):,} users")
for f in (25, 50, 75, 100):
    line = f"f {f / 100:.2f}"
    for v in ("s0_ship", "s1_ship", "ctr"):
        r = ld(f, v); assert (r["users"] == users).all()
        a, sa = bs(r["auc"]); line += f" | {v} AUC {a:.4f}+-{sa:.4f} acc {r['acc'].mean():.4f}"
        if f != 100:
            d, sd = bs(r["auc"] - ref[v]["auc"]); line += f" dAUC {d:+.4f}+-{sd:.4f} z {d / sd:+.2f}"
            if v != "ctr":
                dc, sdc = bs(r["acc"] - ref[v]["acc"]); line += f" dacc {dc:+.4f}+-{sdc:.4f}"
    print(line)
