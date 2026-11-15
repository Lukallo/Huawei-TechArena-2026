"""Q6 scoring: paired R1 vs REF on round-2 labels, overall and on lane A rows (hook), user bootstrap (400, seed 0),
same matching as phase2/r3prep/score_round.py. Plus 75,000 / dup / invalid checks.
usage: score_q6.py REF.csv NEW.csv HOOK.json"""
import sys, json, numpy as np, pandas as pd
from math import erf, sqrt
I = "/home/user/ta/data/r2in"; L = "/home/user/ta/data/r2lab/phase-2-round-2-labels.csv"
reff, newf, hookf = sys.argv[1:4]
x = pd.read_csv(f"{I}/x_pred.csv", dtype={"timestamp": np.int64})
cat = pd.read_csv(f"{I}/catalog.csv"); cv = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
for f in (reff, newf):
    p = pd.read_csv(f, dtype=str); m = x.merge(p, on="rowid", how="left")
    inv = sum(1 for it, t in zip(m.itemID, m.timestamp) if it not in cv or not (cv[it][0] <= t <= cv[it][1]))
    print(f"{f.split('/')[-1]}: rows {len(p)}, unique rowids {p.rowid.nunique()}, dup {len(p) - p.rowid.nunique()}, "
          f"missing x_pred rows {int(m.itemID.isna().sum())}, invalid {inv}")
hook = json.load(open(hookf)); la = {k for k, v in hook.items() if v[0] == 1}
lab = pd.read_csv(L, dtype={"timestamp": np.int64})
seen = set(pd.read_csv(f"{I}/feedback_long.csv", usecols=["user_id"]).user_id)
ev = lab.groupby("event_id").agg(user_id=("user_id", "first"), timestamp=("timestamp", "first"), clicked=("clicked", "max"))
ck = lab[lab.clicked == 1][["event_id", "itemID"]].rename(columns={"itemID": "ci"})
ev = ev.reset_index().merge(ck, on="event_id", how="left").merge(x, on=["user_id", "timestamp"], how="inner")
c = ev[ev.clicked == 1].reset_index(drop=True)
R = pd.read_csv(reff, dtype=str).rename(columns={"itemID": "a"}); N = pd.read_csv(newf, dtype=str).rename(columns={"itemID": "b"})
allr = R.merge(N, on="rowid"); chg = allr.a != allr.b
lam = allr.rowid.isin(la)
print(f"lane A rows (hook): {len(la)} of {len(hook)}; picks changed: {int(chg.sum())} (on lane A rows {int((chg & lam).sum())}, "
      f"elsewhere {int((chg & ~lam).sum())})")
m = c.merge(R, on="rowid").merge(N, on="rowid")
ha = (m.a == m.ci).to_numpy(float); hb = (m.b == m.ci).to_numpy(float); d = hb - ha
isl = m.rowid.isin(la).to_numpy(); n = len(m)
users = m.user_id.to_numpy(); uu, inv = np.unique(users, return_inverse=True)
rng = np.random.default_rng(0); idx = rng.integers(0, len(uu), (400, len(uu)))
def boot(mask):
    gd = np.bincount(inv, weights=d * mask, minlength=len(uu)); gn = np.bincount(inv, weights=mask.astype(float), minlength=len(uu))
    return gd[idx].sum(1), gn[idx].sum(1)
def pz(g, se): return 0.5 * (1 + erf(g / se / sqrt(2))) if se > 0 else float("nan")
print(f"clicked rows {n}; on lane A rows {int(isl.sum())}")
print(f"REF all {ha.mean()*100:.2f}  R1 all {hb.mean()*100:.2f}")
bd, bn = boot(np.ones(n))
g = d.mean() * 100; se = (bd / n * 100).std()
print(f"OVERALL dLB {g:+.3f} (SE {se:.3f}) z {g/se if se else float('nan'):.2f} P(gain>0) {pz(g, se):.3f} worst(g-2SE) {g-2*se:+.3f}")
bd, bn = boot(isl)
g2 = d[isl].sum() / n * 100; se2 = (bd / n * 100).std()
print(f"LANE A contribution to overall (official scale): {g2:+.3f} (SE {se2:.3f})")
r = d[isl].mean() * 100; ser = (bd / bn * 100).std()
print(f"LANE A rows hit rate: REF {ha[isl].mean()*100:.2f} R1 {hb[isl].mean()*100:.2f} diff {r:+.2f} (SE {ser:.2f}) "
      f"wins {int((d[isl] > 0).sum())} losses {int((d[isl] < 0).sum())}")
nl = ~isl
print(f"non-lane-A clicked rows diff {d[nl].sum()/n*100:+.3f} (changed hits {int((d[nl] != 0).sum())})")
