"""#160 user types: latent-class re-click mixture, stability (days 0-1 -> day 2), pick-flipping, round-4 counts.
Read-only on round-3 feedback.  Usage: python types_mix.py [data_dir]   (default C:/ta/data/r3in)
Re-show = a past click of the user shown to that user again (same as types_r3.py)."""
import sys, glob, hashlib, numpy as np, pandas as pd
D = sys.argv[1] if len(sys.argv) > 1 else "C:/ta/data/r3in"
fb = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(D + "/feedback_long.part*.parquet"))], ignore_index=True)
fb = fb.sort_values(["user_id", "timestamp", "event_id"]).reset_index(drop=True)
T0 = fb.timestamp.min(); fb["day"] = (fb.timestamp - T0) // 86400
print("rows", len(fb), "users", fb.user_id.nunique(), "days", sorted(fb.day.unique()))
B = 200; rng0 = np.random.default_rng(0)

# ---------------------------------------------------------------- re-show table, one pass
def build(ev):
    """ev sorted by user,time. Returns re-show rows and fresh shows; features at show time from strictly earlier events."""
    a = ev[["user_id", "timestamp", "itemID", "clicked", "event_id", "day"]].to_numpy()
    rec, fresh = [], []
    n = len(a); i = 0
    while i < n:
        u = a[i, 0]; last = {}; ncl = {}; miss = {}; first = {}
        while i < n and a[i, 0] == u:
            t = a[i, 1]; j = i
            while j < n and a[j, 0] == u and a[j, 1] == t: j += 1
            if last:
                rec_it = max(last, key=last.get); mc = max(ncl.values()); old = min(first, key=first.get)
            clicks = []
            for r in range(i, j):
                it, c = a[r, 2], a[r, 3]
                if it in last:
                    rec.append((u, a[r, 4], a[r, 5], t, it, c, (t - last[it]) / 3600., ncl[it], miss[it], len(last),
                                it == rec_it, ncl[it] == mc, it == old))
                else:
                    fresh.append((u, a[r, 5], c, len(last) > 0))
                if c: clicks.append(it)
                elif it in last: miss[it] += 1
            for it in clicks:
                if it not in first: first[it] = t
                last[it] = t; ncl[it] = ncl.get(it, 0) + 1; miss[it] = 0
            i = j
    R = pd.DataFrame(rec, columns="u ev day t it c gap ncl miss npast is_rec is_most is_old".split())
    F = pd.DataFrame(fresh, columns="u day c warm".split())
    return R, F

R, F = build(fb); R["lg"] = np.log1p(R.gap)
print(f"re-shows {len(R)}")
# --- (a) item-level lock-in, non-circular: features use strictly earlier events only
R["ncl_b"] = np.minimum(R.ncl, 3); R["gb"] = pd.cut(R.gap, [0, 6, 24, 48, 1e9], right=False)
def boot(df, fn, nb=500, seed=0):
    users = df.u.unique(); gi = df.groupby("u").indices; rng = np.random.default_rng(seed); out = []
    for _ in range(nb):
        us = rng.choice(users, len(users)); out.append(fn(df.iloc[np.concatenate([gi[u] for u in us])]))
    return np.std(out, axis=0)
t = R.groupby("ncl_b").c.agg(["mean", "size"]).reindex([1, 2, 3]); se = boot(R, lambda d: d.groupby("ncl_b").c.mean().reindex([1,2,3]).to_numpy())
print("re-click by # past clicks of the item (1, 2, 3+):"); print(t.assign(se=se).round(4).to_string())
print("by gap bucket x (ncl>=2):"); print(R.groupby(["gb", R.ncl >= 2], observed=True).c.agg(["mean", "size"]).round(4).to_string())
# gap-adjusted: logistic c ~ lg + [ncl>=2] + [miss>0] + is_rec, user-cluster bootstrap
import numpy.linalg as la
def logit(d):
    X = np.c_[np.ones(len(d)), d.lg, (d.ncl >= 2), (d.miss > 0), d.is_rec.astype(float)]; y = d.c.to_numpy(float); b = np.zeros(X.shape[1])
    for _ in range(30):
        p = 1/(1+np.exp(-X@b)); W = p*(1-p)+1e-9; b = b + la.solve(X.T@(X*W[:,None]) + 1e-4*np.eye(X.shape[1]), X.T@(y-p))
    return b
b = logit(R); se = boot(R, logit, nb=300)
for n_, v, e in zip(["const", "log1p(gap h)", "item re-clicked before (ncl>=2)", "shown-not-clicked since", "is user's most recent click"], b, se):
    print(f"   {n_:32s} {v:+.3f} +- {e:.3f}  (z {v/e:+.1f})")
# --- (b) cross-fitted 3a: label each user on a random half of their re-shows, evaluate on the other half
print("\ncross-fitted 'repeater' label (users with >=2 re-shows):")
rng = np.random.default_rng(11); m = R[R.u.map(R.u.value_counts()) >= 2].copy()
res = []
for rep in range(50):
    m["fold"] = rng.random(len(m)) < 0.5
    lab = m[m.fold].groupby("u").c.max(); ev = m[~m.fold].copy(); ev["lab"] = ev.u.map(lab)
    ev = ev[ev.lab.notna()]; g = ev.groupby("lab").c.mean(); res.append((g.get(1, np.nan), g.get(0, np.nan), (ev.lab == 1).sum(), len(ev)))
res = np.array(res, float)
print(f"   held-out re-click | labelled repeater {100*np.nanmean(res[:,0]):.1f}%  | not {100*np.nanmean(res[:,1]):.1f}%  (avg over 50 splits; held-out repeater shows ~{res[:,2].mean():.0f} of {res[:,3].mean():.0f})")
d0 = m.copy(); d0["fold"] = np.random.default_rng(0).random(len(d0)) < 0.5
def cf(d):
    lab = d[d.fold].groupby("u").c.max(); ev = d[~d.fold]; l = ev.u.map(lab); g = ev.c.groupby(l).mean()
    return g.get(1, np.nan) - g.get(0, np.nan)
v = cf(d0); e = boot(d0, cf, nb=500, seed=3); print(f"   one split, diff {100*v:+.1f} +- {100*e:.1f} pts (z {v/e:.1f})")
