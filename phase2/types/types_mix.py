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
R, F = build(fb)
R["lg"] = np.log1p(R.gap)
print(f"re-shows {len(R)}  users {R.u.nunique()}  re-click {R.c.mean():.4f}; fresh shows {len(F)} rate {F.c.mean():.4f}")

# ---------------------------------------------------------------- 1. mixture (EM, per-class logit a_k + b_k*lg)
def sig(x): return 1 / (1 + np.exp(-x))
def wlogit(X, y, w, beta, it=25):
    for _ in range(it):
        p = sig(X @ beta); W = w * p * (1 - p) + 1e-9
        H = X.T @ (X * W[:, None]) + 1e-6 * np.eye(X.shape[1]); g = X.T @ (w * (y - p))
        beta = beta + np.linalg.solve(H, g)
    return beta
def fit_mix(df, K, seed=0, iters=300):
    uc = pd.factorize(df.u)[0]; nu = uc.max() + 1
    X = np.c_[np.ones(len(df)), df.lg.values]; y = df.c.values.astype(float)
    rng = np.random.default_rng(seed); best = None
    for start in range(4 if K > 1 else 1):
        b0 = wlogit(X, y, np.ones(len(y)), np.zeros(2))
        betas = [b0 + np.array([rng.normal(0, 1.0), 0]) for _ in range(K)]; pi = np.ones(K) / K
        ll_old = -np.inf
        for _ in range(iters):
            L = np.zeros((nu, K))
            for k in range(K):
                p = np.clip(sig(X @ betas[k]), 1e-9, 1 - 1e-9)
                L[:, k] = np.bincount(uc, y * np.log(p) + (1 - y) * np.log(1 - p), minlength=nu) + np.log(pi[k])
            m = L.max(1, keepdims=True); ll = (m[:, 0] + np.log(np.exp(L - m).sum(1))).sum()
            post = np.exp(L - m); post /= post.sum(1, keepdims=True)
            pi = post.mean(0).clip(1e-6)
            for k in range(K): betas[k] = wlogit(X, y, post[uc, k], betas[k], it=5)
            if ll - ll_old < 1e-6: break
            ll_old = ll
        if best is None or ll > best[0]: best = (ll, pi.copy(), [b.copy() for b in betas], post.copy())
    ll, pi, betas, post = best
    # order classes by rate at the median gap: class 0 = least repeating
    med = np.median(df.lg); o = np.argsort([sig(b[0] + b[1] * med) for b in betas])
    return dict(ll=ll, pi=pi[o], betas=[betas[k] for k in o], post=post[:, o], users=pd.factorize(df.u)[1],
                k=3 * K - 1, n=len(df), nu=nu, med=med)
def summ(f):
    med = f["med"]; g24 = np.log1p(24.)
    return np.r_[f["pi"], [sig(b[0] + b[1] * med) for b in f["betas"]], [sig(b[0] + b[1] * g24) for b in f["betas"]],
                 [b[1] for b in f["betas"]]]
print("\n== 1. mixture: BIC = -2LL + k ln n (n = re-shows; ln(users) variant in brackets)")
fits = {}
for K in (1, 2, 3):
    f = fit_mix(R, K); fits[K] = f
    bic = -2 * f["ll"] + f["k"] * np.log(f["n"]); bicu = -2 * f["ll"] + f["k"] * np.log(f["nu"])
    f["bic"] = bic
    print(f"K={K} LL {f['ll']:.1f} k {f['k']} BIC {bic:.1f} [{bicu:.1f}]  dBIC vs K1 {bic - fits[1]['bic']:+.1f}")
users = R.u.unique(); grp = {u: ix for u, ix in R.groupby("u").indices.items()}
for K in (2, 3):
    bs = []
    for b in range(B):
        us = rng0.choice(users, len(users)); ix = np.concatenate([grp[u] for u in us])
        d = R.iloc[ix].copy(); d["u"] = np.repeat(np.arange(len(us)), [len(grp[u]) for u in us])
        bs.append(summ(fit_mix(d, K, seed=b, iters=150)))
    bs = np.array(bs); s = summ(fits[K]); se = bs.std(0)
    lab = [f"share{k}" for k in range(K)] + [f"rate@med{k}" for k in range(K)] + [f"rate@24h{k}" for k in range(K)] + [f"slope{k}" for k in range(K)]
    print(f"K={K} (median gap {np.expm1(fits[K]['med']):.1f} h): " + "  ".join(f"{l} {v:.3f}±{e:.3f}" for l, v, e in zip(lab, s, se)))
f1 = fits[1]; print(f"K=1 rate@med {sig(f1['betas'][0][0] + f1['betas'][0][1] * f1['med']):.4f} slope {f1['betas'][0][1]:.3f}")

# ---------------------------------------------------------------- 2. stability: fit days 0-1, test day 2
print("\n== 2. stability (fit days 0-1 re-shows, test day-2 re-shows / fresh shows)")
Rf, Rt = R[R.day < 2], R[R.day == 2].copy()
m2 = fit_mix(Rf, 2); prior = m2["pi"][1]
postu = pd.Series(m2["post"][:, 1], index=m2["users"])
b1 = fit_mix(Rf, 1)["betas"][0]; Rt["res"] = Rt.c - sig(b1[0] + b1[1] * Rt.lg)
Ft = F[(F.day == 2)].copy(); Ft["res"] = Ft.c - Ft.c.mean()
def gdiff(tab, post, rng, nb=B):
    """mean residual per show for users with post>prior minus post<prior; user bootstrap SE"""
    g = tab.groupby("u").res.agg(["sum", "size"]); g = g[g.index.isin(post.index)]
    hi = (post.reindex(g.index) > prior).to_numpy(); a = g.to_numpy()
    def d(a, hi): return a[hi, 0].sum() / a[hi, 1].sum() - a[~hi, 0].sum() / a[~hi, 1].sum()
    obs = d(a, hi); bs = []
    for _ in range(nb):
        ix = rng.integers(0, len(a), len(a)); bs.append(d(a[ix], hi[ix]))
    return obs, np.std(bs), hi.sum(), (~hi).sum(), a[hi, 1].sum(), a[~hi, 1].sum(), a, hi
print(f"day0-1 K=2: shares {m2['pi'].round(3)} rate@med {[round(float(sig(b[0] + b[1] * m2['med'])), 4) for b in m2['betas']]}  prior repeater {prior:.3f}")
for name, tab in (("re-click", Rt), ("fresh click", Ft)):
    obs, se, nh, nl, sh, sl, a, hi = gdiff(tab, postu, np.random.default_rng(1))
    sh_ = []; rr = np.random.default_rng(2)
    for _ in range(B):
        p = rr.permutation(hi); sh_.append(a[p, 0].sum() / a[p, 1].sum() - a[~p, 0].sum() / a[~p, 1].sum())
    sh_ = np.array(sh_)
    print(f"{name:11s}: hi-lo residual {100 * obs:+.3f} pts ± {100 * se:.3f} (z {obs / se:.1f}); users hi {nh} lo {nl}, shows hi {sh} lo {sl}; "
          f"shuffled-user control {100 * sh_.mean():+.3f} ± {100 * sh_.std():.3f} (= {sh_.mean() / se:+.2f} SE)")

# ---------------------------------------------------------------- 3. does the type change a pick?
print("\n== 3a. re-click by class x candidate attribute (all days, class = modal posterior of full K=2 fit)")
f2 = fits[2]; cls = pd.Series(f2["post"][:, 1] > 0.5, index=f2["users"]); R["rep"] = R.u.map(cls)
R["gb"] = pd.cut(R.gap, [0, 6, 24, 48, 1e9], right=False)
R["missd"] = R.miss > 0
for col in ("is_rec", "is_most", "is_old", "missd", "gb"):
    t = R[R.npast >= 2 if col.startswith("is_") else R.npast >= 1].groupby(["rep", col], observed=True).c.agg(["mean", "size"])
    print(col, "(users with >=2 past clicks)" if col.startswith("is_") else "", "\n", t.round(4).to_string())
print("fresh-item rate by class (warm users, all days):", F[F.warm].assign(rep=lambda x: x.u.map(cls)).groupby("rep").c.agg(["mean", "size"]).round(4).to_dict())

print("\n== 3b. harness3-style day-2 replay (history < day 2): value = clicks on pick / events where pick shown")
hist = fb[(fb.day < 2) & (fb.clicked == 1)]
H = hist.groupby(["user_id", "itemID"]).timestamp.agg(["max", "min", "size"]).reset_index()
def rule_pick(how):
    if how == "last": s = H.sort_values(["user_id", "max"])
    elif how == "most": s = H.sort_values(["user_id", "size", "max"])
    elif how == "old": s = H.sort_values(["user_id", "min"], ascending=[True, False])
    return s.groupby("user_id").itemID.last()
P = {h: rule_pick(h) for h in ("last", "most", "old")}
# type-conditional rule chosen on days 0-1 only: per class, the candidate attribute with the best day 0-1 re-click
cls01 = pd.Series(m2["post"][:, 1] > 0.5, index=m2["users"])
Rf2 = Rf[Rf.npast >= 2].assign(rep=lambda x: x.u.map(cls01))
choice = {}
for rep in (False, True):
    s = Rf2[Rf2.rep == rep]; sc = {h: s[s[c]].c.mean() for h, c in (("last", "is_rec"), ("most", "is_most"), ("old", "is_old"))}
    choice[rep] = max(sc, key=sc.get); print(f"  days 0-1, class {'repeater' if rep else 'other   '}: " + " ".join(f"{h} {v:.4f}" for h, v in sc.items()) + f" -> {choice[rep]}")
tc = pd.Series({u: P[choice[bool(cls01.get(u, False))]].get(u) for u in P["last"].index})
P["type"] = tc
te = fb[fb.day == 2]
flips = {h: int((P[h] != P["last"]).sum()) for h in P}
print("  users whose pick differs from 'last':", flips, "of", len(P["last"]))
def val(pick):
    m = te.merge(pick.rename("pick"), left_on="user_id", right_index=True); m = m[m.itemID == m.pick]
    return m.groupby("user_id").clicked.agg(["sum", "size"])
V = {h: val(p) for h, p in P.items()}
us = sorted(set().union(*[set(v.index) for v in V.values()])); ui = {u: i for i, u in enumerate(us)}
idx = np.random.default_rng(0).integers(0, len(us), (300, len(us)))
half = np.array([int(hashlib.md5(u.encode()).hexdigest(), 16) % 2 for u in us])
A = {}
for h, v in V.items():
    a = np.zeros((len(us), 2)); a[[ui[u] for u in v.index]] = v.to_numpy(); A[h] = a
ref = A["last"]; rv = ref[idx].sum(1); rv = rv[:, 0] / rv[:, 1]
for h, a in A.items():
    v = a[:, 0].sum() / a[:, 1].sum(); b = a[idx].sum(1); bv = b[:, 0] / b[:, 1]
    hv = [a[half == k, 0].sum() / max(a[half == k, 1].sum(), 1) - ref[half == k, 0].sum() / max(ref[half == k, 1].sum(), 1) for k in (0, 1)]
    print(f"  {h:5s} CTR-when-shown {100 * v:.3f}% (SE {100 * bv.std():.3f}) matches {int(a[:, 1].sum())}  diff vs last "
          f"{100 * (v - ref[:, 0].sum() / ref[:, 1].sum()):+.3f} (SE {100 * (bv - rv).std():.3f}) halves {100 * hv[0]:+.3f}/{100 * hv[1]:+.3f}")

# ---------------------------------------------------------------- 4. round-4 classification power
print("\n== 4. round 4: how many re-shows does a user need to be classified?")
x = pd.read_parquet(D + "/x_pred.parquet"); rows_u = x.groupby("user_id").size()
warm_u = set(fb[fb.clicked == 1].user_id); wr = rows_u[rows_u.index.isin(warm_u)]
print(f"x_pred rows {len(x)}, users {len(rows_u)}, warm users {len(wr)} ({len(wr) / len(rows_u):.1%}); rows per warm user median {wr.median():.0f}, "
      f"p10 {wr.quantile(.1):.0f}, p90 {wr.quantile(.9):.0f}")
pi, bt = fits[2]["pi"], fits[2]["betas"]; rng = np.random.default_rng(3)
gaps = R.lg.to_numpy()
for N in (1, 3, 5, 10, 20, 40):
    acc = []
    for _ in range(4000):
        z = rng.random() < pi[1]; lg = rng.choice(gaps, N)
        p = [sig(b[0] + b[1] * lg) for b in bt]; y = rng.random(N) < p[int(z)]
        ll = [np.log(pi[k]) + (y * np.log(p[k]) + (~y) * np.log(1 - p[k])).sum() for k in (0, 1)]
        acc.append((ll[1] > ll[0]) == z)
    nu = int((wr >= N).sum())
    print(f"  N={N:2d} re-shows: classification accuracy {np.mean(acc):.3f} (base rate {max(pi):.3f}); warm users with >= N round-3 rows: {nu}")
