#!/usr/bin/env python3
"""marla R183 (pre-registered box/MESSAGES.md 16:5x UTC 4 Nov): P5-RESIDUAL GBDT. LightGBM binary logloss with init_score = a*BASE + b
(a, b = 1-D logistic calibration of y on the BASE column, fitted on the TRAIN half only), trees learn the correction r(x);
candidate column = init + r. House halves (HSEED, as box3_p9_gate.py): SELECT pair {0,1}, CONFIRM pair {2,3}; each model is fit on the
train half only, rounds n* by an inner 2-fold on the train half's events (early stopping; no test labels), config picked on the
SELECT pair, CONFIRM read once. Reads: delta AUC vs the base alone on the test half (standard / delay-weighted / activity-weighted),
1000-event bootstrap on the confirm halves. Also fits the ALL-halves model (n* = mean of the halves') for the d6 / ev transfer legs.
  MODE=val  BASE=<P5 val col, ROWS order> ROWS=adx/pool_rg/pool_r6_rg.npz FEATS="X1.npy:R1.npy,X2.npy:R2.npy" [RAW=1] [RANKNORM=1]
            [W_DELAY=vincent_delayw_va.npy W_ACT=butch_actw4d_fine_va.npy] SET=F1 OUT=box/work/marla_resid python box/marla_resid.py
  MODE=apply BASE=<d6 or ev base col, ROWS order> ROWS=<d6 rows | eval arange> FEATS=... SET=F1 CUT=<score cut ts> python box/marla_resid.py
            -> OUT/marla_resid_{SET}_{TAG}.npy = corrected column (the all-halves model + its calibration), nothing fitted.
FEATS: comma list of "X.npy:R.npy" (values with their train-row index file; mapped onto ROWS; rows missing -> NaN) or "X.npy" (already in
ROWS order). RAW=1 adds 8 label-free row columns from train.npz / eval.npz at CUT (per-day user event / click rates < cut, has-click rate,
hist len, log1p hours from the last history click to the cut, time bucket, day type, repeat flag). RANKNORM=1 = set F2 (per-side probit-rank
of every column, label-free, transfer-safe). INTER=cold = set F1c: interaction constraints so every tree combines a feature only with the
evidence columns (hlen, user event / click rates, has-click rate) = an evidence-dependent correction (Marsellus 16:57 (4)).
"""
import hashlib, json, os, time
import lightgbm as lgb, numpy as np
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as AUC

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
MODE = os.environ.get("MODE", "val"); SET = os.environ.get("SET", "F1"); TAG = os.environ.get("TAG", "va"); OUT = os.environ.get("OUT", "box/work/marla_resid"); os.makedirs(OUT, exist_ok=True)
DATA = os.environ.get("DATA", "data"); HSEED = int(os.environ.get("HSEED", 0)); NT = int(os.environ.get("NT", 16)); RANKNORM = os.environ.get("RANKNORM", "0") == "1"; RAW = os.environ.get("RAW", "0") == "1"
T0, DAY, NU = 1737331200, 86400, 54456
GRID = [dict(num_leaves=l, min_data_in_leaf=m) for l in (15, 31) for m in (500, 2000)]   # fixed before any run
BASEP = dict(objective="binary", learning_rate=0.02, feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, max_bin=127, verbose=-1, num_threads=NT, seed=HSEED)
NMAX = 2000; PATIENCE = 100

# ---------------------------------------------------------------- rows, labels, base
ROWS = os.environ["ROWS"]; rows = (np.load(ROWS)["va_rowidx"] if ROWS.endswith(".npz") else np.load(ROWS)).astype(np.int64); N = len(rows); assert N % 10 == 0; E = N // 10
EVAL = MODE == "apply" and os.environ.get("EVALSIDE", "0") == "1"
D = dict(np.load(f"{DATA}/eval.npz" if EVAL else f"{DATA}/train.npz"))
r_ev = D["r_ev"][rows].astype(np.int64); assert (r_ev.reshape(E, 10) == r_ev.reshape(E, 10)[:, :1]).all(), "ROWS must be 10 contiguous rows per event"
y = D["r_click"][rows].astype(int) if not EVAL else None
base = np.load(os.environ["BASE"]).astype(np.float64).ravel(); assert len(base) == N
CUT = int(os.environ.get("CUT", T0 + 4 * DAY))


def raw_cols(D, rows, r_ev, CUT):
    ets, eu = D["e_ts"].astype(np.int64), D["e_user"].astype(np.int64); u = eu[r_ev]
    if not EVAL:
        m = ets < CUT; ne = np.bincount(eu[m], minlength=NU); o = np.argsort(D["r_ev"], kind="stable"); yev = D["r_click"][o].reshape(-1, 10).sum(1) > 0
        nc = np.bincount(eu[m], weights=yev[m], minlength=NU)
    else:   # eval side: the user's train events are all < C7 = CUT
        Tr = dict(np.load(f"{DATA}/train.npz")); tu = Tr["e_user"].astype(np.int64); o = np.argsort(Tr["r_ev"], kind="stable"); yev = Tr["r_click"][o].reshape(-1, 10).sum(1) > 0
        ne = np.bincount(tu, minlength=NU); nc = np.bincount(tu, weights=yev, minlength=NU)
    days = (CUT - T0) / DAY; ho, hi, ht = D["h_off"], D["h_item"], D["h_ts"]
    hl = (ho[r_ev + 1] - ho[r_ev]).astype(np.float64); last = np.zeros(N); rep = np.zeros(N); it = D["r_item"][rows]
    for k in range(N):
        e = r_ev[k]; a, b = ho[e], ho[e + 1]
        if b > a:
            if k % 10 == 0: last[k:k + 10] = np.log1p(max(CUT - ht[b - 1], 0) / 3600.0)
            rep[k] = (hi[a:b] == it[k]).any()
    return np.column_stack([np.log1p(ne[u] / days), np.log1p(nc[u] / days), (nc[u] + 0.5) / (ne[u] + 1.0), np.log1p(hl), last, D["e_tb"][r_ev], D["e_dt"][r_ev], rep]).astype(np.float32)


feats, names = [], []
for spec in [s for s in os.environ.get("FEATS", "").split(",") if s]:
    xp, _, rp = spec.partition(":"); X = np.load(xp, mmap_mode="r")
    if rp:
        R = np.load(rp).astype(np.int64); pos = {r: k for k, r in enumerate(R)}; idx = np.array([pos.get(r, -1) for r in rows]); hit = idx >= 0
        Xa = np.full((N, X.shape[1]), np.nan, np.float32); Xa[hit] = np.asarray(X)[idx[hit]]; say(f"{xp}: {X.shape[1]} cols, {hit.mean():.4f} of rows covered")
    else:
        Xa = np.asarray(X, np.float32); assert len(Xa) == N
    feats.append(Xa); names += [f"{os.path.basename(xp)}:{j}" for j in range(Xa.shape[1])]
if RAW: feats.append(raw_cols(D, rows, r_ev, CUT)); names += ["u_ev_rate", "u_clk_rate", "u_hc", "hlen", "last_cut_h", "tb", "dt", "rep"]
assert feats, "no features"; X = np.concatenate(feats, 1); del feats
INTER = os.environ.get("INTER", "")   # Marsellus 16:57 (4): INTER=cold -> every tree may combine a feature only with the evidence columns (hlen, user event / click rates, has-click rate)
if INTER == "cold":
    assert RAW, "INTER=cold needs RAW=1 (the evidence columns)"; cold = [names.index(c) for c in ("u_ev_rate", "u_clk_rate", "u_hc", "hlen")]
    BASEP["interaction_constraints"] = [sorted(set([j] + cold)) for j in range(X.shape[1])]; say(f"interaction constraints: each feature x the evidence columns {cold}")
if RANKNORM:
    for j in range(X.shape[1]):
        c = X[:, j]; ok = np.isfinite(c); c[ok] = norm.ppf(rankdata(c[ok]) / (ok.sum() + 1)); X[:, j] = c
say(f"{MODE} {SET}: rows {N:,} events {E:,} features {X.shape[1]} (ranknorm {RANKNORM}, raw {RAW}); base AUC {AUC(y, base) if y is not None else float('nan'):.5f}")
wd = np.load(os.environ["W_DELAY"]).astype(np.float64).ravel() if os.environ.get("W_DELAY") else None
wa = np.load(os.environ["W_ACT"]).astype(np.float64).ravel() if os.environ.get("W_ACT") else None


def calib(b, yy):
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(b[:, None], yy); return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def fit(Xtr, ytr, init, prm, n):
    return lgb.train(dict(BASEP, **prm), lgb.Dataset(Xtr, ytr, init_score=init, params={"feature_pre_filter": False}), n)


def nstar(Xtr, ytr, init, prm, ev_ids, rng):
    """inner 2-fold on the TRAIN half's events: early-stopped rounds, averaged"""
    f = np.repeat(rng.random(len(ev_ids) // 10) < 0.5, 10); ns = []
    for tr_m in (f, ~f):
        dtr = lgb.Dataset(Xtr[tr_m], ytr[tr_m], init_score=init[tr_m], params={"feature_pre_filter": False}); dva = lgb.Dataset(Xtr[~tr_m], ytr[~tr_m], init_score=init[~tr_m], reference=dtr)
        b = lgb.train(dict(BASEP, **prm), dtr, NMAX, valid_sets=[dva], callbacks=[lgb.early_stopping(PATIENCE, verbose=False)]); ns.append(max(b.best_iteration, 20))
    return int(np.mean(ns))


if MODE == "val":
    rng = np.random.default_rng(HSEED); halves = []
    for rep in range(2):
        h = np.repeat(rng.random(E) < 0.5, 10); halves += [h, ~h]
    res = {}; cols = {}
    for gi, prm in enumerate(GRID):
        for h in range(4):
            tr, te = halves[h], ~halves[h]; a, b = calib(base[tr], y[tr]); init_tr, init_te = a * base[tr] + b, a * base[te] + b
            n = nstar(X[tr], y[tr], init_tr, prm, np.flatnonzero(tr), np.random.default_rng(100 + h)); m = fit(X[tr], y[tr], init_tr, prm, n)
            s = init_te + m.predict(X[te], raw_score=True); d0 = AUC(y[te], s) - AUC(y[te], base[te])
            dd = AUC(y[te], s, sample_weight=wd[te]) - AUC(y[te], base[te], sample_weight=wd[te]) if wd is not None else float("nan")
            da = AUC(y[te], s, sample_weight=wa[te]) - AUC(y[te], base[te], sample_weight=wa[te]) if wa is not None else float("nan")
            res[(gi, h)] = dict(n=n, a=a, b=b, d=d0, dd=dd, da=da); cols[(gi, h)] = s
            say(f"cfg {gi} {prm} half {h}: n* {n}, calib a {a:.3f} b {b:.3f}, delta std {d0 * 1e6:+.1f} delay-w {dd * 1e6:+.1f} act-w {da * 1e6:+.1f} e-6")
    sel = {gi: np.mean([res[(gi, 0)]["d"], res[(gi, 1)]["d"]]) for gi in range(len(GRID))}; best = max(sel, key=sel.get)
    conf = [res[(best, 2)]["d"], res[(best, 3)]["d"]]
    rb = np.random.default_rng(1); bs = []
    for _ in range(1000):
        tot = 0.0
        for h in (2, 3):
            te = ~halves[h]; e = np.flatnonzero(te[::10]); e = rb.choice(e, len(e)); i = (e[:, None] * 10 + np.arange(10)).ravel()
            tot += AUC(y[i], cols[(best, h)][np.searchsorted(np.flatnonzero(te), i)]) - AUC(y[i], base[i])
        bs.append(tot / 2)
    bs = np.array(bs); P = (bs > 0).mean(); p10 = np.percentile(bs, 10)
    stitched = np.full(N, np.nan); stitched4 = np.full(N, np.nan)
    for h in (2, 3): stitched[~halves[h]] = cols[(best, h)]
    for h in range(4): stitched4[~halves[h]] = cols[(best, h)] if h >= 2 else np.nan
    np.save(f"{OUT}/marla_resid_{SET}_confirm_va.npy", stitched.astype(np.float32)); np.save(f"{OUT}/marla_resid_{SET}_rows.npy", rows)
    say(f"R183 {SET} seed {HSEED}: SELECT pair per cfg {[f'{sel[g] * 1e6:+.1f}' for g in range(len(GRID))]}e-6 -> cfg {best} {GRID[best]}; "
        f"CONFIRM [{conf[0] * 1e6:+.1f} {conf[1] * 1e6:+.1f}]e-6 mean {np.mean(conf) * 1e6:+.1f}; delay-w [{res[(best, 2)]['dd'] * 1e6:+.1f} {res[(best, 3)]['dd'] * 1e6:+.1f}]; "
        f"act-w [{res[(best, 2)]['da'] * 1e6:+.1f} {res[(best, 3)]['da'] * 1e6:+.1f}]; confirm-boot P {P:.3f} p10 {p10 * 1e6:+.1f}e-6{'  PASS' if conf[0] > 0 and conf[1] > 0 and P >= 0.85 else '  FAIL'}")
    # all-halves model for the d6 / ev transfer legs (n* = mean of the four halves' n*, calibration on all rows)
    a, b = calib(base, y); n = int(np.mean([res[(best, h)]["n"] for h in range(4)])); m = fit(X, y, a * base + b, GRID[best], n)
    m.save_model(f"{OUT}/marla_resid_{SET}_all.txt"); json.dump(dict(set=SET, cfg=GRID[best], n=n, a=a, b=b, names=names, confirm=conf, P=P, p10=p10, select=sel), open(f"{OUT}/marla_resid_{SET}_all.json", "w"), indent=1)
    say(f"all-halves model saved: {OUT}/marla_resid_{SET}_all.txt (n {n}, a {a:.3f} b {b:.3f}, {X.shape[1]} features)")
else:
    J = json.load(open(f"{OUT}/marla_resid_{SET}_all.json")); m = lgb.Booster(model_file=f"{OUT}/marla_resid_{SET}_all.txt")
    assert J["names"] == names, "feature list differs from the fitted model's"
    s = J["a"] * base + J["b"] + m.predict(X, raw_score=True); np.save(f"{OUT}/marla_resid_{SET}_{TAG}.npy", s.astype(np.float32)); np.save(f"{OUT}/marla_resid_{SET}_{TAG}_rows.npy", rows)
    say(f"APPLY {SET} -> {OUT}/marla_resid_{SET}_{TAG}.npy" + (f"; AUC base {AUC(y, base):.5f} corrected {AUC(y, s):.5f} (delta {(AUC(y, s) - AUC(y, base)) * 1e6:+.1f}e-6, information only)" if y is not None else ""))
