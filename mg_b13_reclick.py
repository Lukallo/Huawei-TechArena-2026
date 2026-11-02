#!/usr/bin/env python3
"""loop-magpie B13 (docs/LOOP_magpie/QUEUE.md B13, PANEL.md 8): per-user re-click propensity gamma_u as a USER trait.

Production carries the PAIR repeat columns (ui_imp, in_hist_cnt/rank/age_h, h_uniq_ratio) and the SLATE ones (n_rep,
n_seen), not the user's own pre-cutoff tendency to re-click an item already in their history. This file builds that block:

  user level, as of cutoff c (empirical-Bayes shrunk, prior strength A = B13_A, default 5):
    rows used: train rows with e_ts < c only; a row is a "repeat showing" when its item is in its OWN event history
    (h_ts <= e_ts < c, asserted), label = r_click of that pre-cutoff row.
    b13_u_rep_n      log1p(# repeat showings)
    b13_u_rep_ctr    (rep clicks + A p_rep) / (rep shown + A)        p_rep, p_fresh = global rates as of c
    b13_u_fresh_ctr  (fresh clicks + A p_fresh) / (fresh shown + A)
    b13_u_rep_lift   logit(u_rep_ctr) - logit(u_fresh_ctr)
    b13_u_hdup       shrunk duplicate fraction of the user's history clicks with h_ts < c (train + eval histories,
                     deduped on (user, item, ts), label-free): (n - n_distinct_items + A g) / (n + A)
  scored row (its own event history = an input of the scored event, as production in_hist_* / h_uniq_ratio):
    b13_h_dup        1 - distinct / len of the row's full own history (eval-only users too)
    b13_rep_x_ctr    [in_hist_cnt > 0] x u_rep_ctr
    b13_rep_x_lift   [in_hist_cnt > 0] x u_rep_lift
    b13_rep_x_hdup   [in_hist_cnt > 0] x h_dup
    b13_rep_x_uhdup  [in_hist_cnt > 0] x u_hdup
    b13_rep_x_lage   [in_hist_cnt > 0] x u_rep_lift / (1 + log1p(in-history age in hours))
    b13_lift_x_nrep  u_rep_lift x n_rep (repeat candidates in the slate)
    b13_exp_logit    logit(u_rep_ctr) if the candidate is a repeat else logit(u_fresh_ctr)
    b13_exp_dmax     b13_exp_logit - its event max

Modes (env MODE):
  pretest  residual harness of box/box3_resmine.py (VAL_DAY=4 pool rows, the gate's 4 event folds, logistic calibration of
           the kept blend as LightGBM init_score, SHALLOW residual: 7 leaves, min leaf 2000, lr 0.01, 400 rounds).
           Arms: calib (init only) | X = B13 block | P = pair/slate repeat context (in_hist_cnt, in-hist age, n_rep, h_dup)
           | PX = P + X. VERDICT B13: PASS if X - calib >= +0.00010 in 4/4 folds; DEAD if mean < +0.00005; else PARK.
           PX - P is printed as the share that is the user trait rather than the pair flag.
           env: BASE (kept-blend val scores, pool row order; built with box/gate.py if missing), POOL, ROUNDS, NT, SMOKE.
  val|final  the block as an FEXTRA npz for box/box3_famx.py (layout of box/box3_g5_extra.py: Ftr / Ate / names / Rtr /
           Rte / mode / cuts), rows = the cache rows: training block d as of its own cutoff c_d = T0 + d days
           (val d = 1..3, final d = 1..6), the test block as of C4 (val) / C7 (final).
           env: CACHE (cache dir), PRE (v_, val only), OUT, DATA_DIR. SMOKE=1: first 1,000 events of each block, OUT
           gets .smoke.npz (not famx-usable) and a LEAKTEST (post-cutoff clicks flipped and post-cutoff history items
           scrambled must leave every column unchanged).
  merge    OUT=<b13 npz> MERGE=<other FEXTRA npz>: MERGE columns first, B13 appended (rows asserted equal).
  cmp      CTL_VA CTL_R B13_VA B13_R: standalone family AUC, b13 - control per gate fold (the gate is the verdict).
"""
import os
import sys
import time

import numpy as np
import pandas as pd

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
DAY, T0 = 86400, 1737331200
C4, C7 = T0 + 4 * DAY, T0 + 7 * DAY
MODE = os.environ.get("MODE", "pretest"); assert MODE in ("pretest", "val", "final", "merge", "cmp"), MODE
if MODE == "merge":      # MODE=merge OUT=<b13 npz> MERGE=<npz>: MERGE columns first, B13 appended (rows asserted equal)
    o, mz = os.environ["OUT"], os.environ["MERGE"]; a = dict(np.load(o)); b = np.load(mz)
    assert str(b["mode"]) == str(a["mode"]) and np.array_equal(b["Rtr"], a["Rtr"]) and np.array_equal(b["Rte"], a["Rte"]), \
        "MERGE rows differ"
    a["Ftr"] = np.hstack([b["Ftr"], a["Ftr"]]); a["Ate"] = np.hstack([b["Ate"], a["Ate"]])
    a["names"] = np.array([str(x) for x in b["names"]] + [str(x) for x in a["names"]])
    np.savez(o + ".tmp.npz", **a); os.replace(o + ".tmp.npz", o); print("MERGED", mz, a["Ftr"].shape); sys.exit(0)
if MODE == "cmp":        # MODE=cmp CTL_VA CTL_R B13_VA B13_R: standalone family AUC, b13 - control, per gate fold
    from sklearn.metrics import roc_auc_score
    pc, rc, pb, rb = [np.load(os.environ[k]) for k in ("CTL_VA", "CTL_R", "B13_VA", "B13_R")]
    assert np.array_equal(rc, rb), "control / b13 rows differ"
    Tc = np.load(f"{os.environ.get('DATA_DIR', 'data')}/train.npz"); y = Tc["r_click"][rb].astype(int)
    f = (Tc["r_ev"][rb].astype(np.int64) * np.int64(2654435761) % 2 ** 32) % 4
    d = [roc_auc_score(y[f == k], pb[f == k]) - roc_auc_score(y[f == k], pc[f == k]) for k in range(4)]
    print(f"STANDALONE b13 - ctl {roc_auc_score(y, pb) - roc_auc_score(y, pc):+.5f} folds {np.round(d, 5)} "
          f"(ctl {roc_auc_score(y, pc):.5f}; the gate lines are the verdict)"); sys.exit(0)
SMOKE = int(os.environ.get("SMOKE", 0)); A = float(os.environ.get("B13_A", 5))
D = os.environ.get("DATA_DIR", "data")
T = dict(np.load(f"{D}/train.npz")); E = dict(np.load(f"{D}/eval.npz"))
NI = int(max(T["r_item"].max(), E["r_item"].max(), T["h_item"].max(), E["h_item"].max())) + 1
NU = int(max(T["r_user"].max(), E["r_user"].max(), T["e_user"].max(), E["e_user"].max())) + 1
r_ts = T["e_ts"][T["r_ev"]]
assert E["e_ts"].min() >= C7 and r_ts.max() < C7, "train / eval split not at C7"
logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))


def own_hist(S, rows):
    """Candidate vs the row's OWN event history: (in-history count, hours since its newest occurrence or 1e4, history
    duplicate fraction 1 - distinct/len). Label-free; history entries have h_ts <= e_ts (asserted)."""
    rows = np.asarray(rows, np.int64)
    ev = S["r_ev"][rows].astype(np.int64); it = S["r_item"][rows].astype(np.int64)
    off = S["h_off"].astype(np.int64); ln = np.diff(off)
    uev = np.unique(ev); sel = ln[uev]; tot = int(sel.sum())
    idx = np.repeat(off[uev] - np.r_[0, np.cumsum(sel)[:-1]], sel) + np.arange(tot)
    he = np.repeat(uev, sel); hi = S["h_item"][idx].astype(np.int64); ht = S["h_ts"][idx].astype(np.int64)
    assert (ht <= S["e_ts"][he]).all(), "own history entry after its event"
    g = pd.DataFrame({"k": he * NI + hi, "t": ht}).groupby("k")["t"].agg(["size", "max"])
    rk = ev * NI + it
    cnt = g["size"].reindex(rk).fillna(0).values.astype(np.int64)
    last = g["max"].reindex(rk).fillna(-1).values.astype(np.int64)
    age = np.where(cnt > 0, (S["e_ts"][ev] - last) / 3600.0, 1e4)
    kev, nd = np.unique(g.index.values // NI, return_counts=True)
    ndist = pd.Series(nd, index=kev).reindex(ev).fillna(0).values
    hdup = np.where(ln[ev] > 0, 1 - ndist / np.maximum(ln[ev], 1), 0.0)
    return cnt, age, hdup, last


# label-free inputs computed once: every train row's repeat flag (own history) and the deduped history clicks
say(f"NU {NU} NI {NI}; own-history repeat flags for {len(T['r_ev']):,} train rows")
OWN_T = own_hist(T, np.arange(len(T["r_ev"])))
REP_T = OWN_T[0] > 0
say(f"  repeat rows {REP_T.mean():.4f}, repeat CTR {T['r_click'][REP_T].mean():.4f} vs fresh {T['r_click'][~REP_T].mean():.4f}")
_hu = np.concatenate([np.repeat(z["e_user"], np.diff(z["h_off"])) for z in (T, E)]).astype(np.int64)
_hi = np.concatenate([z["h_item"] for z in (T, E)]).astype(np.int64)
_ht = np.concatenate([z["h_ts"] for z in (T, E)]).astype(np.int64)
HC = pd.DataFrame({"u": _hu, "i": _hi, "t": _ht}).drop_duplicates()
HU, HI, HT = HC.u.values, HC.i.values, HC.t.values
del _hu, _hi, _ht, HC
say(f"  history clicks (train + eval histories, deduped) {len(HU):,}")


def user_agg(c, r_click=None, hist=None):
    """Per-user arrays as of cutoff c from train rows with e_ts < c and history clicks with h_ts < c (asserted)."""
    r_click = T["r_click"] if r_click is None else r_click
    hu, hi, ht = (HU, HI, HT) if hist is None else hist
    pre = np.flatnonzero(r_ts < c)
    assert (T["e_ts"][T["r_ev"][pre]] < c).all()
    rep = REP_T[pre]; assert (OWN_T[3][pre][rep] < c).all(), "a repeat flag uses a history entry >= c"
    u = T["r_user"][pre].astype(np.int64); y = r_click[pre].astype(float)
    rs = np.bincount(u, rep, NU); rc = np.bincount(u, rep * y, NU)
    fs = np.bincount(u, ~rep, NU); fc = np.bincount(u, (~rep) * y, NU)
    p_rep, p_fr = rc.sum() / max(rs.sum(), 1), fc.sum() / max(fs.sum(), 1)
    U = {"rep_n": np.log1p(rs), "rep_ctr": (rc + A * p_rep) / (rs + A), "fresh_ctr": (fc + A * p_fr) / (fs + A)}
    U["rep_lift"] = logit(U["rep_ctr"]) - logit(U["fresh_ctr"])
    m = ht < c; assert (ht[m] < c).all()
    n = np.bincount(hu[m], minlength=NU).astype(float)
    k = np.unique(hu[m] * NI + hi[m]); nd = np.bincount(k // NI, minlength=NU).astype(float)
    gdup = (n.sum() - nd.sum()) / max(n.sum(), 1)
    U["hdup"] = (n - nd + A * gdup) / (n + A)
    U["_p"] = (p_rep, p_fr, gdup, int((rs > 0).sum()))
    return U


def cols(c, S, rows, own, U=None):
    """B13 block for target rows (in 10-row events, all with e_ts >= c) as of cutoff c."""
    rows = np.asarray(rows, np.int64); ev = S["r_ev"][rows]
    assert len(rows) % 10 == 0 and (ev.reshape(-1, 10) == ev.reshape(-1, 10)[:, :1]).all(), "rows not in 10-row events"
    assert (S["e_ts"][ev] >= c).all(), "a target event lies before its cutoff"
    U = user_agg(c) if U is None else U
    cnt, age, hdup = own[0], own[1], own[2]
    u = S["r_user"][rows].astype(np.int64); rep = (cnt > 0).astype(float)
    nrep = np.repeat(rep.reshape(-1, 10).sum(1), 10)
    F = {"b13_u_rep_n": U["rep_n"][u], "b13_u_rep_ctr": U["rep_ctr"][u], "b13_u_fresh_ctr": U["fresh_ctr"][u],
         "b13_u_rep_lift": U["rep_lift"][u], "b13_u_hdup": U["hdup"][u], "b13_h_dup": hdup}
    F["b13_rep_x_ctr"] = rep * F["b13_u_rep_ctr"]; F["b13_rep_x_lift"] = rep * F["b13_u_rep_lift"]
    F["b13_rep_x_hdup"] = rep * hdup; F["b13_rep_x_uhdup"] = rep * F["b13_u_hdup"]
    F["b13_rep_x_lage"] = rep * F["b13_u_rep_lift"] / (1 + np.log1p(np.minimum(age, 1e4)))
    F["b13_lift_x_nrep"] = F["b13_u_rep_lift"] * nrep
    F["b13_exp_logit"] = np.where(rep > 0, logit(F["b13_u_rep_ctr"]), logit(F["b13_u_fresh_ctr"]))
    F["b13_exp_dmax"] = F["b13_exp_logit"] - np.repeat(F["b13_exp_logit"].reshape(-1, 10).max(1), 10)
    return {k: np.asarray(v, np.float32) for k, v in F.items()}


def take(own, m):
    return tuple(x[m] for x in own)


# ------------------------------------------------------------------ pretest: residual over the kept blend
if MODE == "pretest":
    import lightgbm as lgb
    from scipy.stats import norm
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    Z = np.load(os.environ.get("POOL", "adx/pool_rg/pool_r6_rg.npz"))
    y = Z["y_va"].astype(int); vri = Z["va_rowidx"].astype(np.int64)
    base_path = os.environ.get("BASE", "box/work/b13/base_kept_va.npy")
    if not os.path.exists(base_path):
        os.makedirs(os.path.dirname(base_path) or ".", exist_ok=True)
        argv = sys.argv; sys.argv = ["gate.py", "show"]; g = {}
        exec(open("box/gate.py").read().split("if a.cmd")[0], g)
        np.save(base_path, g["blend"](g["pool"]("va"))); sys.argv = argv
    base = np.load(base_path); assert len(base) == len(y)
    ev_of = T["r_ev"][vri]
    assert (T["e_ts"][ev_of] >= C4).all() and len(vri) % 10 == 0
    fold = (ev_of.astype(np.int64) * np.int64(2654435761) % 2 ** 32) % 4
    if SMOKE:                       # 1 event in 5, fold-preserving
        keep = np.repeat((np.arange(len(vri) // 10) % 5) == 0, 10)
        vri, y, base, ev_of, fold = vri[keep], y[keep], base[keep], ev_of[keep], fold[keep]
    say(f"pretest: {len(vri):,} pool rows ({len(vri) // 10:,} events), base AUC {roc_auc_score(y, base):.5f}")
    own = take(OWN_T, vri); U = user_agg(C4)
    say(f"  as of C4: p_rep {U['_p'][0]:.4f} p_fresh {U['_p'][1]:.4f} hist dup {U['_p'][2]:.4f} users with repeat rows {U['_p'][3]:,}")
    F = pd.DataFrame(cols(C4, T, vri, own, U))
    X_cols = list(F.columns)
    F["in_hist_cnt"] = own[0]; F["in_hist_age"] = np.minimum(own[1], 1e4); F["h_dup"] = own[2]
    F["n_rep"] = np.repeat((own[0] > 0).reshape(-1, 10).sum(1), 10)
    P_cols = ["in_hist_cnt", "in_hist_age", "n_rep", "h_dup"]
    for c_ in X_cols:
        say(f"  {c_:18s} mean {F[c_].mean():+.4f} sd {F[c_].std():.4f}")
    F["p"] = base
    F["p_dmax"] = F.p - F.groupby(ev_of).p.transform("max")
    F["p_lse"] = pd.Series(np.clip(base, 1e-6, 1)).groupby(ev_of).transform("sum").values
    zb = norm.ppf((pd.Series(base).rank().values - 0.5) / len(base))
    ZB = np.c_[zb, zb ** 2, F.p_dmax.values, np.log(F.p_lse.values)]
    R = int(os.environ.get("ROUNDS", 40 if SMOKE else 400))
    PRM = dict(objective="binary", learning_rate=0.01, num_leaves=7, min_data_in_leaf=2000 // (5 if SMOKE else 1),
               feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10,
               num_threads=int(os.environ.get("NT", 32)), verbose=-1, seed=0)

    def cv(cs):
        oof = np.zeros(len(y)); imp = np.zeros(max(len(cs), 1))
        for f in range(4):
            tr, te = fold != f, fold == f
            lr = LogisticRegression(C=100, max_iter=500).fit(ZB[tr], y[tr])
            i_tr, i_te = lr.decision_function(ZB[tr]), lr.decision_function(ZB[te])
            if not cs:
                oof[te] = i_te; continue
            b = lgb.train(PRM, lgb.Dataset(F.loc[tr, cs].values, y[tr], init_score=i_tr), R)
            oof[te] = i_te + b.predict(F.loc[te, cs].values, raw_score=True); imp += b.feature_importance("gain")
        return oof, imp

    fa = lambda p: np.array([roc_auc_score(y[fold == f], p[fold == f]) for f in range(4)])
    o0, _ = cv([]); ox, ix = cv(X_cols); op, _ = cv(P_cols); opx, _ = cv(P_cols + X_cols)
    a0 = fa(o0)
    for nm, o in [("base", base), ("calib", o0), ("X  (B13)", ox), ("P  (pair ctx)", op), ("PX (P + B13)", opx)]:
        print(f"{nm:14s} {roc_auc_score(y, o):.5f} folds {np.round(fa(o), 5)}")
    dx = fa(ox) - a0; dpx = fa(opx) - fa(op); dp = fa(op) - a0
    print(f"X - calib   {roc_auc_score(y, ox) - roc_auc_score(y, o0):+.5f} folds {np.round(dx, 5)}")
    print(f"P - calib   {roc_auc_score(y, op) - roc_auc_score(y, o0):+.5f} folds {np.round(dp, 5)}")
    print(f"PX - P      {roc_auc_score(y, opx) - roc_auc_score(y, op):+.5f} folds {np.round(dpx, 5)}")
    for c_, v in sorted(zip(X_cols, ix), key=lambda t: -t[1]):
        print(f"  gain {c_:18s} {v / max(ix.sum(), 1e-12):.4f}")
    v = "PASS" if (dx >= 1e-4).all() else ("DEAD" if dx.mean() < 5e-5 else "PARK")
    print(f"VERDICT B13: {v}{' (SMOKE: not a verdict)' if SMOKE else ''} X - calib mean {dx.mean():+.5f} min {dx.min():+.5f} "
          f"(4/4 >= +0.00010 needed); PX - P mean {dpx.mean():+.5f}")
    os.makedirs("box/work/b13", exist_ok=True)
    if not SMOKE:
        np.save("box/work/b13/pretest_oof_X.npy", ox); np.save("box/work/b13/pretest_oof_PX.npy", opx)
    say("B13_PRETEST_DONE")
    sys.exit(0)

# ------------------------------------------------------------------ val / final: FEXTRA npz on the cache rows
CACHE = os.environ["CACHE"]; PRE = os.environ.get("PRE", "v_") if MODE == "val" else "final_"
OUT = os.environ["OUT"]; NTR_DAYS = 3 if MODE == "val" else 6; END_TR = T0 + (4 if MODE == "val" else 7) * DAY
Rtr = np.load(f"{CACHE}/{PRE}Rtr.npy").astype(np.int64)
if MODE == "val":
    Rte = np.load(f"{CACHE}/{PRE}Rva.npy").astype(np.int64); S_te = T
else:
    Rte = np.load(f"{CACHE}/final_Rev.npy").astype(np.int64); S_te = E
ets = r_ts[Rtr]
blk = np.zeros(len(Rtr), int); starts = np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]
for b, s in enumerate(starts):
    blk[s:] = b + 1
assert np.unique(blk).tolist() == list(range(1, NTR_DAYS + 1)) and (starts % 10 == 0).all(), "cache blocks"
say(f"{MODE}: train rows {len(Rtr):,} blocks {[(d, int((blk == d).sum())) for d in range(1, NTR_DAYS + 1)]}, test {len(Rte):,}")
sub = lambda m: m[:10000] if SMOKE else m            # smoke: first 1,000 events of a block

NAMES = None; Ftr = None; Ute = None
for d in range(1, NTR_DAYS + 1):
    c = T0 + d * DAY; m = sub(np.flatnonzero(blk == d)); rr = Rtr[m]
    U = user_agg(c); F = cols(c, T, rr, take(OWN_T, rr), U)
    if NAMES is None:
        NAMES = list(F); Ftr = np.zeros((len(Rtr), len(NAMES)), np.float32)
    Ftr[m] = np.column_stack([F[n] for n in NAMES])
    say(f"  block {d} (cut {c}): p_rep {U['_p'][0]:.4f} p_fresh {U['_p'][1]:.4f} hdup {U['_p'][2]:.4f} rep users {U['_p'][3]:,}")
    if SMOKE and d == 1:            # LEAKTEST: post-cutoff labels / history must not move any column
        rcl = T["r_click"].copy(); post = r_ts >= c; rcl[post] = 1 - rcl[post]
        hi2 = HI.copy(); ph = HT >= c; hi2[ph] = np.random.default_rng(0).integers(0, NI, int(ph.sum()))
        F2 = cols(c, T, rr, take(OWN_T, rr), user_agg(c, rcl, (HU, hi2, HT)))
        bad = [n for n in NAMES if not np.array_equal(F[n], F2[n])]
        print("LEAKTEST " + ("OK" if not bad else f"FAIL {bad}"), flush=True); assert not bad
te_m = sub(np.arange(len(Rte))); own_te = take(OWN_T, Rte[te_m]) if MODE == "val" else own_hist(E, Rte[te_m])
F = cols(END_TR, S_te, Rte[te_m], own_te)
Ate = np.zeros((len(Rte), len(NAMES)), np.float32); Ate[te_m] = np.column_stack([F[n] for n in NAMES])
assert np.isfinite(Ftr).all() and np.isfinite(Ate).all()
mtr = np.zeros(len(Rtr), bool); mtr[np.concatenate([sub(np.flatnonzero(blk == d)) for d in range(1, NTR_DAYS + 1)])] = True
for j, n in enumerate(NAMES):
    say(f"  {n:18s} train mean {Ftr[mtr, j].mean():+.4f} sd {Ftr[mtr, j].std():.4f} | test mean {Ate[te_m, j].mean():+.4f} "
        f"sd {Ate[te_m, j].std():.4f}")
if SMOKE:
    OUT = OUT.replace(".npz", "") + ".smoke.npz"
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True); tmp = OUT + ".tmp.npz"
np.savez(tmp, Ftr=Ftr, Ate=Ate, names=np.array(NAMES), Rtr=Rtr, Rte=Rte, mode=MODE,
         cuts=np.array([T0 + d * DAY for d in range(1, NTR_DAYS + 2)], np.int64))
os.replace(tmp, OUT); say(f"B13X_OK wrote {OUT}: {NAMES}")
