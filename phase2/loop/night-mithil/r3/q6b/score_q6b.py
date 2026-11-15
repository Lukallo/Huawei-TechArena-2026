"""Q6b scoring: paired NEW vs REF on round-2 labels (same matching as score_round.py), overall + lane A rows (hook of NEW),
lane A split by alt-replaced (pick in ALT list and != NEW_BASE pick) or not. User bootstrap 400, seed 0.
usage: score_q6b.py REF.csv NEW.csv HOOK_NEW.json [REF_BASE.csv NEW_BASE.csv]"""
import sys, json, numpy as np, pandas as pd
from math import erf, sqrt
I = "/home/user/ta/data/r2in"; L = "/home/user/ta/data/r2lab/phase-2-round-2-labels.csv"
reff, newf, hookf = sys.argv[1:4]; bases = sys.argv[4:6]
x = pd.read_csv(f"{I}/x_pred.csv", dtype={"timestamp": np.int64})
cat = pd.read_csv(f"{I}/catalog.csv"); cv = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
for f in (reff, newf):
    p = pd.read_csv(f, dtype=str); m = x.merge(p, on="rowid", how="left")
    inv = sum(1 for it, t in zip(m.itemID, m.timestamp) if it not in cv or not (cv[it][0] <= t <= cv[it][1]))
    print(f"{f.split('/')[-1]}: rows {len(p)}, dup {len(p) - p.rowid.nunique()}, missing {int(m.itemID.isna().sum())}, invalid {inv}")
hook = json.load(open(hookf)); la = {k for k, v in hook.items() if v[0] == 1}
lab = pd.read_csv(L, dtype={"timestamp": np.int64})
ev = lab.groupby("event_id").agg(user_id=("user_id", "first"), timestamp=("timestamp", "first"), clicked=("clicked", "max"))
ck = lab[lab.clicked == 1][["event_id", "itemID"]].rename(columns={"itemID": "ci"})
ev = ev.reset_index().merge(ck, on="event_id", how="left").merge(x, on=["user_id", "timestamp"], how="inner")
c = ev[ev.clicked == 1].reset_index(drop=True)
R = pd.read_csv(reff, dtype=str).rename(columns={"itemID": "a"}); N = pd.read_csv(newf, dtype=str).rename(columns={"itemID": "b"})
allr = R.merge(N, on="rowid"); chg = allr.a != allr.b; lam = allr.rowid.isin(la)
print(f"lane A rows (hook): {len(la)}; picks changed {int(chg.sum())} (lane A {int((chg & lam).sum())}, elsewhere {int((chg & ~lam).sum())})")
m = c.merge(R, on="rowid").merge(N, on="rowid")
altrow = np.zeros(len(m), bool)
if bases:
    for bf, col in zip(bases, ("a", "b")):
        B = pd.read_csv(bf, dtype=str).rename(columns={"itemID": "base"}); mm = m[["rowid", col]].merge(B, on="rowid", how="left")
        altrow |= (mm[col] != mm.base).to_numpy()
ha = (m.a == m.ci).to_numpy(float); hb = (m.b == m.ci).to_numpy(float); d = hb - ha
isl = m.rowid.isin(la).to_numpy(); n = len(m)
uu, inv = np.unique(m.user_id.to_numpy(), return_inverse=True)
idx = np.random.default_rng(0).integers(0, len(uu), (400, len(uu)))
def boot(mask):
    return np.bincount(inv, weights=d * mask, minlength=len(uu))[idx].sum(1), np.bincount(inv, weights=mask.astype(float), minlength=len(uu))[idx].sum(1)
def pz(g, se): return 0.5 * (1 + erf(g / se / sqrt(2))) if se > 0 else float("nan")
print(f"clicked rows {n}; lane A clicked {int(isl.sum())}; REF {ha.mean()*100:.2f}  NEW {hb.mean()*100:.2f}")
bd, _ = boot(np.ones(n)); g = d.mean() * 100; se = (bd / n * 100).std()
print(f"OVERALL dLB {g:+.3f} (SE {se:.3f}) z {g/se if se else float('nan'):.2f} P>0 {pz(g, se):.3f} worst {g-2*se:+.3f}")
for name, msk in (("LANE A", isl), ("LANE A, alt-touched (either arm)", isl & altrow), ("LANE A, not alt-touched", isl & ~altrow),
                  ("non-lane-A", ~isl)):
    if msk.sum() == 0: print(f"{name}: 0 clicked rows"); continue
    bd, bn = boot(msk); g2 = d[msk].sum() / n * 100; se2 = (bd / n * 100).std()
    r = d[msk].mean() * 100; ser = (bd / np.maximum(bn, 1) * 100).std()
    print(f"{name}: clicked {int(msk.sum())}, contrib {g2:+.3f} (SE {se2:.3f}); hit REF {ha[msk].mean()*100:.2f} NEW {hb[msk].mean()*100:.2f} "
          f"diff {r:+.2f} (SE {ser:.2f}) wins {int((d[msk] > 0).sum())} losses {int((d[msk] < 0).sum())}")
