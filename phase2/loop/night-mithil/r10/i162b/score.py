"""Round-2 scoring of r4fast picks (PREREG checks A-D).  python score.py PICKS_DIR"""
import sys, os, zlib, numpy as np, pandas as pd
P = sys.argv[1]; IN = "/home/user/ta/data/r2in"; W0 = 1736812800
L = pd.read_csv("/home/user/ta/data/r2lab/phase-2-round-2-labels.csv", dtype={"itemID": str, "user_id": str, "event_id": str})
x = pd.read_parquet(f"{IN}/x_pred.parquet").astype({"rowid": str, "user_id": str})
x = x[~x.duplicated(["user_id", "timestamp"], keep=False)]
e = L.drop_duplicates("event_id")[["event_id", "user_id", "timestamp"]].merge(x, on=["user_id", "timestamp"])
S = L.merge(e[["event_id", "rowid"]], on="event_id").drop_duplicates(["rowid", "itemID"])
on = set(zip(S.rowid, S.itemID)); win = S[S.clicked == 1].drop_duplicates("rowid").set_index("rowid").itemID
R = e.set_index("rowid"); R["win"] = win; R = R[R.win.notna()].copy()
R["half"] = [zlib.crc32(u.encode()) & 1 for u in R.user_id]; R["day"] = (R.timestamp - W0) // 86400
fb = pd.read_parquet(f"{IN}/feedback_long.parquet"); warm_u = set(fb[fb.clicked == 1].user_id)   # any past click (cold = none)
R["cold"] = ~R.user_id.isin(warm_u)
pk = {f[:-4]: pd.read_csv(os.path.join(P, f), dtype=str).set_index("rowid").itemID for f in os.listdir(P) if f.endswith(".csv")}
for k, v in pk.items():
    R[k] = v.reindex(R.index)
uu, uinv = np.unique(R.user_id, return_inverse=True); rng = np.random.default_rng(0); BW = rng.poisson(1.0, (500, len(uu)))
def stat(d, m=None):
    m = np.ones(len(R), bool) if m is None else m
    s = np.bincount(uinv[m], d[m], len(uu)); c = np.bincount(uinv[m], minlength=len(uu)).astype(float)
    if c.sum() == 0: return np.nan, np.nan, 0
    return s.sum() / c.sum(), ((BW @ s) / np.maximum(BW @ c, 1)).std(), int(c.sum())
W = {k: (R[k] == R.win).to_numpy(float) for k in pk}; ON = {k: np.array([(i, a) in on for i, a in zip(R.index, R[k])]) for k in pk}
def lb(k, m=None): return stat(W[k], m)
def diff(a, b, m=None): return stat(W[a] - W[b], m)
def h2h(a, b, m=None):
    mm = ON[a] & ON[b] & (R[a] != R[b]).to_numpy(); mm = mm if m is None else mm & m
    return stat(W[a] - W[b], mm)
f = lambda t: f"{100*t[0]:+6.2f} ({100*t[1]:.2f}) z {t[0]/max(t[1],1e-9):+5.1f} n {t[2]:,}"
print(f"clicked rows {len(R):,} (cold {R.cold.mean():.1%})\n== A. lower bound (off-slate = 0) and on-slate share")
for k in ("shipped", "L1", "MD", "MDE", "MDW5"):
    if k in pk: print(f"  {k:<8} {lb(k)[0]:.4f} ({lb(k)[1]:.4f})  on-slate {ON[k].mean():.3f}")
for a, b in (("MDW5", "MDE"), ("MDW5", "MD"), ("MDW5", "L1"), ("MDW5", "shipped")):
    h = np.array(R.half)
    print(f"  {a}-{b:<8} lower bound {f(diff(a, b))}  halves {100*diff(a,b,h==0)[0]:+.2f}/{100*diff(a,b,h==1)[0]:+.2f} | both-on h2h {f(h2h(a, b))}")
c = R.cold.to_numpy()
print(f"  MDW5-MDE on cold rows: lower bound {f(diff('MDW5','MDE',c))}; picks differ on {(R.MDW5 != R.MDE)[c].mean():.1%} of cold rows, {(R.MDW5 != R.MDE)[~c].mean():.1%} of warm")
if "shuf_MDW5" in pk:
    print(f"== B. shuffled history: MDW5 - shipped {f(diff('shuf_MDW5', 'shuf_shipped'))}  (real {f(diff('MDW5','shipped'))})")
print("== C. per day: MDW5 - L1")
for d in sorted(R.day.unique()):
    m = (R.day == d).to_numpy(); print(f"  day {d}: lower bound {f(diff('MDW5','L1',m))} | h2h {f(h2h('MDW5','L1',m))}")
g = sorted(k for k in pk if k.startswith("g_"))
if g:
    print("== D. m/d grid, lower bound per user half (pick on one half, score the other)")
    h = R.half.to_numpy()
    for k in g: print(f"  {k:<14} half0 {lb(k, h==0)[0]:.4f}  half1 {lb(k, h==1)[0]:.4f}  all {lb(k)[0]:.4f}")
    for s in (0, 1):
        best = max(g, key=lambda k: lb(k, h == s)[0]); t = 1 - s
        print(f"  select on half {s}: best {best}; on half {t}: best {lb(best, h==t)[0]:.4f} vs MDW5 {lb('MDW5', h==t)[0]:.4f}, diff {f(stat(W[best]-W['MDW5'], h==t))}")
