"""#160 addendum: slate-level choice mixture over user archetypes (repeater / popularity clicker / other).
u_row = a_z + b_z*past + c_z*past*log1p(h since click) + g_z*logit(pop);  P(no click) = 1/(1+sum exp u).
pop = smoothed leave-user-out CTR from days 0-1.  Usage: python types_choice.py [data_dir] [n_boot]"""
import sys, glob, time, hashlib, numpy as np, pandas as pd
D = sys.argv[1] if len(sys.argv) > 1 else "C:/ta/data/r3in"
NB = int(sys.argv[2]) if len(sys.argv) > 2 else 50
fb = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(D + "/feedback_long.part*.parquet"))], ignore_index=True)
fb = fb.sort_values(["user_id", "timestamp", "event_id"]).reset_index(drop=True)
T0 = fb.timestamp.min(); fb["day"] = ((fb.timestamp - T0) // 86400).astype(int)
ce = fb.groupby("event_id").clicked.transform("sum")
print(f"events {fb.event_id.nunique()}, clicks/event: " + str(fb.groupby('event_id').clicked.sum().value_counts().sort_index().to_dict()))
fb = fb[ce <= 1].reset_index(drop=True)

# past click + hours since (strictly earlier timestamp), vectorised: last click time of (user,item) before this row
fb["ui"] = pd.factorize(fb.user_id.astype(str) + "|" + fb.itemID.astype(str))[0]
ct = np.where(fb.clicked.to_numpy() == 1, fb.timestamp.to_numpy().astype(float), np.nan)
s = pd.DataFrame({"ui": fb.ui, "t": fb.timestamp, "ct": ct})
# last click time strictly before t: per (ui,t) take max click time, cummax-shift over distinct t within ui
g = s.groupby(["ui", "t"]).ct.max().reset_index()
ff = g.groupby("ui").ct.ffill().to_numpy(); same = np.r_[False, g.ui.to_numpy()[1:] == g.ui.to_numpy()[:-1]]
g["prev"] = np.where(same, np.r_[np.nan, ff[:-1]], np.nan)
lastc = s.merge(g[["ui", "t", "prev"]], on=["ui", "t"], how="left").prev.to_numpy()
fb["past"] = (~np.isnan(lastc)).astype(float)
fb["lg"] = np.where(np.isnan(lastc), 0.0, np.log1p((fb.timestamp.to_numpy() - np.nan_to_num(lastc)) / 3600.))
# popularity: days 0-1, leave-user-out smoothed CTR
h = fb[fb.day < 2]
it = h.groupby("itemID").clicked.agg(["sum", "size"]); uit = h.groupby(["user_id", "itemID"]).clicked.agg(["sum", "size"])
p0 = h.clicked.mean(); A = 50.
key = pd.MultiIndex.from_arrays([fb.user_id, fb.itemID])
own = uit.reindex(key).fillna(0).to_numpy()
tot = it.reindex(fb.itemID).fillna(0).to_numpy()
pop = (tot[:, 0] - own[:, 0] + A * p0) / (tot[:, 1] - own[:, 1] + A)
fb["lp"] = np.log(pop / (1 - pop)) - np.log(p0 / (1 - p0))
print(f"rows {len(fb)}, past-click rows {int(fb.past.sum())}, lp sd {fb.lp.std():.3f}")

X = np.c_[np.ones(len(fb)), fb.past, fb.past * fb.lg, fb.lp]; P_ = X.shape[1]
y = fb.clicked.to_numpy().astype(float)
ev = pd.factorize(fb.event_id)[0]; ne = ev.max() + 1
eu = pd.factorize(fb.user_id)[0]; ev_user = np.zeros(ne, int); ev_user[ev] = eu; nu = eu.max() + 1
ev_day = np.zeros(ne, int); ev_day[ev] = fb.day.to_numpy()
users = pd.factorize(fb.user_id)[1]

def ev_ll(th, Xr=X, yr=y, evr=ev, n=ne):
    u = Xr @ th; eu_ = np.exp(np.clip(u, -30, 30))
    S = np.bincount(evr, eu_, n); cu = np.bincount(evr, yr * u, n)
    return cu - np.log1p(S)                     # per-event log-lik

def newton(th, w, it=4):
    for _ in range(it):
        u = X @ th; e = np.exp(np.clip(u, -30, 30)); S = np.bincount(ev, e, ne); pr = e / (1 + S[ev])
        we = w[ev]
        gr = X.T @ (we * (y - pr))
        m = np.stack([np.bincount(ev, pr * X[:, j], ne) for j in range(P_)], 1)
        Hm = (X * (we * pr)[:, None]).T @ X - (m * w[:, None]).T @ m
        th = th + np.linalg.solve(Hm + 1e-6 * np.eye(P_), gr)
    return th

def fit(K, wu=None, seed=0, iters=60, init=None):
    """wu: per-user bootstrap multiplicity (None = 1)."""
    wu = np.ones(nu) if wu is None else wu
    rng = np.random.default_rng(seed)
    base = newton(np.array([-4., 1.5, -0.2, 0.8]), wu[ev_user])
    best = None
    for st in range(1 if K == 1 else 3):
        if init is not None and st == 0: th, pi = [t.copy() for t in init[0]], init[1].copy()
        else:
            th = [base + rng.normal(0, [0.4, 0.8, 0.1, 0.4]) for _ in range(K)]; pi = np.ones(K) / K
        old = -np.inf
        for i in range(iters):
            L = np.stack([np.bincount(ev_user, ev_ll(t), nu) for t in th], 1) + np.log(pi)
            mx = L.max(1, keepdims=True); lu = mx[:, 0] + np.log(np.exp(L - mx).sum(1)); ll = (wu * lu).sum()
            post = np.exp(L - mx); post /= post.sum(1, keepdims=True)
            pi = (wu[:, None] * post).sum(0) / wu.sum(); pi = pi.clip(1e-6)
            th = [newton(th[k], (wu * post[:, k])[ev_user], it=2) for k in range(K)]
            if ll - old < 0.05 * max(1, K): break
            old = ll
        if best is None or ll > best[0]: best = (ll, pi, th, post)
    ll, pi, th, post = best
    o = np.argsort([t[0] for t in th])         # order by clickiness a_z
    return dict(ll=ll, pi=pi[o], th=[th[k] for k in o], post=post[:, o], k=K * (P_ + 1) - 1)

t0 = time.time(); fits = {}
print("\n== choice mixture, all days (n for BIC = events)")
for K in (1, 2, 3, 4):
    f = fit(K, init=None); fits[K] = f
    f["bic"] = -2 * f["ll"] + f["k"] * np.log(ne)
    prev = fits.get(K - 1, f)["bic"]
    print(f"K={K} LL {f['ll']:.1f} BIC {f['bic']:.1f} dBIC vs K-1 {f['bic'] - prev:+.1f} ({time.time() - t0:.0f}s)")
    for z in range(K):
        a, b, c, gg = f["th"][z]
        print(f"   class {z}: share {f['pi'][z]:.3f}  a {a:+.2f}  past {b:+.2f}  past*lg {c:+.3f}  pop {gg:+.3f}")
Kb = max([1] + [K for K in (2, 3, 4) if all(fits[j]["bic"] - fits[j - 1]["bic"] < -10 for j in range(2, K + 1))])
print(f"chosen K (each step dBIC < -10): {Kb}")

if Kb >= 2:
    rng = np.random.default_rng(7); bs = []; bs1 = []
    for b in range(NB):
        wu = np.bincount(rng.integers(0, nu, nu), minlength=nu).astype(float)
        f = fit(Kb, wu, seed=b, iters=25, init=(fits[Kb]["th"], fits[Kb]["pi"]))
        bs.append(np.r_[f["pi"], np.concatenate(f["th"])]); bs1.append(fit(1, wu, iters=1)["th"][0])
    bs = np.array(bs); se = bs.std(0); bs1 = np.array(bs1)
    est = np.r_[fits[Kb]["pi"], np.concatenate(fits[Kb]["th"])]
    print(f"\nbootstrap ({NB} user draws), K={Kb}:")
    for z in range(Kb):
        th_se = se[Kb + z * P_: Kb + (z + 1) * P_]; th = fits[Kb]["th"][z]
        print(f"   class {z}: share {est[z]:.3f}±{se[z]:.3f}  a {th[0]:+.2f}±{th_se[0]:.2f}  past {th[1]:+.2f}±{th_se[1]:.2f}  "
              f"past*lg {th[2]:+.3f}±{th_se[2]:.3f}  pop {th[3]:+.3f}±{th_se[3]:.3f}  (pop - K1 pop: {th[3] - fits[1]['th'][0][3]:+.3f}, "
              f"SE {np.std(bs[:, Kb + z * P_ + 3] - bs1[:, 3]):.3f})")

# ---------------------------------------------------------------- stability: fit days 0-1, score day 2
K2 = max(Kb, 3)
print(f"\n== stability with K={K2} (fit days 0-1 events only, posterior from days 0-1, day-2 per-event log-lik)")
m01 = ev_day < 2
def fit_sub(K, mask, seed=0):
    global ev, X, y, ne, ev_user
    keep = m01[ev]
    sv = (ev, X, y, ne, ev_user)
    ev_n = pd.factorize(ev[keep])[0]; ne_n = ev_n.max() + 1; eu_n = np.zeros(ne_n, int); eu_n[ev_n] = eu[keep]
    ev, X, y, ne, ev_user = ev_n, X[keep], y[keep], ne_n, eu_n
    try: f = fit(K, seed=seed)
    finally: ev, X, y, ne, ev_user = sv
    return f
f01 = fit_sub(K2, m01)
for z in range(K2):
    print(f"   class {z}: share {f01['pi'][z]:.3f}  " + " ".join(f"{v:+.3f}" for v in f01["th"][z]))
post = f01["post"]  # users without day 0-1 events have post = prior? they have zero ll -> post = pi
keep2 = ~m01[ev]
ll2 = ev_ll  # per-class day-2 per-event lik
llk = []
for t in f01["th"]:
    u = X[keep2] @ t; e = np.exp(np.clip(u, -30, 30)); evk = ev[keep2]
    S = np.bincount(evk, e, ne); cu = np.bincount(evk, y[keep2] * u, ne)
    lle = (cu - np.log1p(S))[np.unique(evk)]
    llk.append(lle)
llk = np.stack(llk, 1); eus = ev_user[np.unique(ev[keep2])]
Lu = np.stack([np.bincount(eus, np.exp(0) * llk[:, k], nu) for k in range(K2)], 1)  # per-user day-2 log-lik per class
def mixll(pw): m = Lu.max(1, keepdims=True); return m[:, 0] + np.log((pw * np.exp(Lu - m)).sum(1))
has = np.bincount(eus, minlength=nu) > 0
gain = (mixll(post) - mixll(np.tile(f01["pi"], (nu, 1))))[has]
r = np.random.default_rng(5); idx = r.integers(0, has.sum(), (300, has.sum()))
print(f"day-2 log-lik gain of posterior over prior: {gain.sum():+.1f} nats over {has.sum()} users, per user {gain.mean():+.4f} ± {gain[idx].mean(1).std():.4f}"
      f" (z {gain.mean() / gain[idx].mean(1).std():.1f})")
sh = []
for s_ in range(50):
    pp = post.copy(); hp = np.where(has)[0]; pp[hp] = post[r.permutation(hp)]
    sh.append((mixll(pp) - mixll(np.tile(f01["pi"], (nu, 1))))[has].mean())
sh = np.array(sh); se_g = gain[idx].mean(1).std()
print(f"shuffled-user control: {sh.mean():+.4f} ± {sh.std():.4f} per user (= {sh.mean() / se_g:+.1f} SE)")

# ---------------------------------------------------------------- does the popularity class flip a pick?
print("\n== pick flips: under each class's utilities, user's last click (days 0-1) vs top-pop fresh item")
top_lp = fb.lp.quantile(0.9999); dlast = fb[(fb.day < 2) & (fb.clicked == 1)].groupby("user_id").timestamp.max()
gap_h = (T0 + 2.5 * 86400 - dlast) / 3600.
for z in range(K2):
    a, b, c, gg = f01["th"][z]
    # utility of the last click: its own lp ~ mean lp of clicked items; compare to top fresh lp
    lp_c = fb[(fb.day < 2) & (fb.clicked == 1)].groupby("user_id").lp.last().reindex(dlast.index)
    u_last = b + c * np.log1p(gap_h) + gg * lp_c; u_top = gg * top_lp
    cz = pd.Series(f01["post"][:, z], index=users).reindex(dlast.index).fillna(0) > 0.5
    print(f"   class {z}: warm users in class {int(cz.sum())}, share where top fresh beats last click {(u_top > u_last)[cz].mean() if cz.any() else float('nan'):.3f}")
