"""score_round.py v2 (area C, night 15 Nov). Same join and same first columns as r3prep/score_round.py, plus:
  - early/late day splits (days 0-1 | 2-4 and 0-2 | 3-4 of the round, UTC days from the first x_pred day)
  - per-day diff vector (horizon view: knobs that win day 0 and lose days 3-4 are horizon-fragile)
  - the PASS flag uses the calibrated rule (see C/DECISION_RULE.md):
      diff > Z*SE (default Z 2.5), both md5 user halves > 0, both day splits (01|234 AND 012|34) all four parts >= 0 (not negative; a day-0-only rule is exactly 0 late),
      diff >= --min-gain (default 0.1)
  - 'pass2' marks the old rule (>2 SE + halves) for comparison.
Usage: score_round_v2.py ROUND_INPUT_DIR LABELS_CSV REF.csv CAND1.csv [CAND2.csv ...] [--z 2.5] [--min-gain 0.1]
The first file is the reference (= the config we run now). SE = user-cluster (equals the user bootstrap of v1)."""
import sys, hashlib, argparse, numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("labels"); ap.add_argument("preds", nargs="+")
ap.add_argument("--z", type=float, default=2.5); ap.add_argument("--min-gain", type=float, default=0.1)
ap.add_argument("--prereg", default="k6,miss_m0.2_d0.1,altA,altB,hyb36", help="comma list of config names (p_<name>.csv) pre-registered from round 2: judged at --z-prereg")
ap.add_argument("--z-prereg", type=float, default=2.0)
ap.add_argument("--exclude", default="", help="comma list of name substrings not eligible for the DECISION (e.g. hyb if the warm_early_h code cannot ship)")
a = ap.parse_args()
lab = pd.read_csv(a.labels, dtype={"timestamp": np.int64})
x = pd.read_csv(f"{a.inp}/x_pred.csv", dtype={"timestamp": np.int64})
seen = set(pd.read_csv(f"{a.inp}/feedback_long.csv", usecols=["user_id"]).user_id)
ev = lab.groupby("event_id").agg(user_id=("user_id", "first"), timestamp=("timestamp", "first"), clicked=("clicked", "max"))
ck = lab[lab.clicked == 1][["event_id", "itemID"]].rename(columns={"itemID": "ci"})
ev = ev.reset_index().merge(ck, on="event_id", how="left").merge(x, on=["user_id", "timestamp"], how="inner")
c = ev[ev.clicked == 1].reset_index(drop=True)
c["new"] = ~c.user_id.isin(seen)
t0 = x.timestamp.min() // 86400 * 86400
day = ((c.timestamp - t0) // 86400).to_numpy().astype(int)
half = c.user_id.map(lambda u: int(hashlib.md5(u.encode()).hexdigest(), 16) % 2).to_numpy()
u = pd.factorize(c.user_id)[0]; U = u.max() + 1; nw = c.new.to_numpy()
print(f"x_pred rows matched {len(ev)} / {len(x)}, clicked {len(c)}, new-user clicked rows {int(nw.sum())}, "
      f"clicked rows per day {np.bincount(day).tolist()}")
K = len(a.preds) - 1
print(f"candidates {K}; rule: diff > {a.z} SE, diff >= {a.min_gain}, halves +, d01/d234 >=0, d012/d34 >=0 "
      f"(sign-flip null on round 2: 2SE+halves false-PASS 17-20 % over 13-19 cands; 2.5SE 4-6 %; 3SE ~1 %)")
def dm(d, m): return d[m].mean() * 100 if m.any() else float("nan")
ref = None; passers = []
pre = set(a.prereg.split(",")) if a.prereg else set()
def _isprereg(nm):
    b = nm[2:-4] if nm.startswith("p_") else nm[:-4]
    return b in pre or any(b == f"{x}_{y}" for x in pre for y in pre)   # combos of pre-registered parts count too
for f in a.preds:
    p = pd.read_csv(f, dtype=str).set_index("rowid").itemID
    h = (c.rowid.map(p) == c.ci).to_numpy(float)
    if ref is None: ref = h
    d = h - ref
    g = np.bincount(u, weights=d, minlength=U)
    dd = d.mean() * 100; se = np.sqrt(U) * g.std() / len(d) * 100
    h0, h1 = dm(d, half == 0), dm(d, half == 1)
    e1, l1, e2, l2 = dm(d, day <= 1), dm(d, day >= 2), dm(d, day <= 2), dm(d, day >= 3)
    pd_ = " ".join(f"{dm(d, day == k):+.2f}" for k in range(day.max() + 1))
    old = dd > 2 * se and h0 > 0 and h1 > 0 and se > 0
    nm = f.replace(chr(92), "/").split("/")[-1]
    z_ = a.z_prereg if _isprereg(nm) else a.z
    new = (dd > z_ * se and dd >= a.min_gain and se > 0 and min(h0, h1) > 0 and min(e1, l1, e2, l2) >= -1e-9)
    if new and f != a.preds[0]: passers.append((_isprereg(nm), dd, se, nm))
    flag = (f"  <-- PASS ({'prereg' if _isprereg(nm) else 'fresh'} z>{z_})") if new else ("  (pass2 only: old rule)" if old else "")
    print(f"{nm:28s} all {h.mean()*100:6.2f}  new {dm(h, nw):6.2f}  known {dm(h, ~nw):6.2f}  diff {dd:+.2f} (SE {se:.2f}, z {dd/se if se>0 else 0:+.1f})"
          f" halves {h0:+.2f}/{h1:+.2f}  d01|d234 {e1:+.2f}/{l1:+.2f}  d012|d34 {e2:+.2f}/{l2:+.2f}  per-day [{pd_}]{flag}")
b = None
if passers:
    ex = [e for e in a.exclude.split(",") if e]
    el = [p for p in passers if not any(e in p[3] for e in ex)]
    pa = [p for p in el if p[0]] or el
    b = max(pa, key=lambda p: p[1] - 2 * p[2]) if pa else None   # highest lower bound diff - 2 SE
if passers and b is not None:
    print(f"DECISION: SWITCH to {b[3]}  diff {b[1]:+.2f} (SE {b[2]:.2f}) [{'pre-registered rule A' if b[0] else 'fresh rule B'}]; "
          f"chosen by highest diff-2SE; all passers (diff, SE): {[(p[3], round(float(p[1]),2), round(float(p[2]),2)) for p in sorted(passers, key=lambda p: -(p[1]-2*p[2]))]}")
    print("  (DECISION_RULE.md order: hyb36_alt* needs the warm_early_h code; else k6_alt*; else alt*; check per-day vector is not day-0-only for non-hybrids)")
if b is None:
    print("DECISION: KEEP the reference config (no candidate passes)")
