#!/usr/bin/env python3
"""loop-magpie B11 (docs/LOOP_magpie/QUEUE.md B11, BIGSTEP.md Round 3): per-user attention slope w_u on the exposure
typicality channel, empirical-Bayes shrunk to the global slope, as a column block.

Exposure score = production r5b_expo ex_cos (rank-24 SVD of the row/col^0.5-normalised impressions with e_ts < c plus
each user's first target slate; factor 0 dropped; user profile = mean item factor over the impressions < c plus the
event's own slate). Hinge h = relu(ex_cos - t), t = the 40% quantile of ex_cos over the pre-cutoff rows at c (the flat
40% of docs/R5_LOOP/QUEUE.md fact 2 / diag/expo_r3.py q40). Label-free.

User slope as of cutoff c (labels of train rows with e_ts < c only, asserted):
  each pre-cutoff row gets ex_cos with the user's profile at c (impressions < c, which include its own slate);
  within-event conditional logit (exposure is share-only: no outside option needed for the slope), x in {h, ex_cos}:
    global w0 by Newton on all clicked pre-cutoff events; per user the score S_u and information I_u at w0;
    tau^2 = var(S/I) - mean(1/I) over users with >= 5 clicked events (floor 1e-6);
    w_u = w0 + S_u / (I_u + 1/tau^2)   (one-step EB posterior mean), k_u = I_u / (I_u + 1/tau^2).
Columns (target rows, events of 10, e_ts >= c asserted):
  b11_wh, b11_wc          shrunk slopes on the hinge / on ex_cos
  b11_kh, b11_kc          shrinkage factors; b11_nev = log1p(# clicked pre-cutoff events)
  b11_wh_x_h, b11_wc_x_c  w_u x the candidate's h / ex_cos
  b11_dwh_x_h, b11_dwc_x_c  (w_u - w0) x h / ex_cos  (the user-specific part)
  b11_wh_x_hd, b11_wc_x_cd  w_u x (x - event max x)       (slate-relative)
  b11_dwc_x_cc            (w_c - w0c) x (ex_cos - event mean)
  b11_lsh, b11_lsc        log softmax share of w_u x within the event
  b11_dlsh                b11_lsh - the same share at the global slope w0h
(b_u x sphere-8 cos of the QUEUE text is left out: beta_u was +0.00002 as a feature; this block is the exposure slope.)

Modes (env MODE):
  pretest  Gate 0: split-half reliability of w_u (odd / even pre-C4 events, users with >= 30 pre-C4 rows): Pearson r of
           the shrunk half estimates and z vs 200 permutations; GATE0 PASS needs r >= 0.10 and z >= 3 (hinge OR ex_cos),
           else the verdict is DEAD. Then the residual harness of box/box3_resmine.py (VAL_DAY=4 pool rows, the gate 4
           event folds, logistic calibration of the kept blend as init_score, SHALLOW residual: 7 leaves, min leaf 2000,
           lr 0.01, 400 rounds). Arms: calib | X = B11 block | P = exposure context (ex_cos, h, their event gaps) |
           PX = P + X. VERDICT B11: PASS if X - calib >= +0.00010 in 4/4 folds; DEAD if mean < +0.00005 (or gate 0
           failed); else PARK. PX - P is the part beyond the global exposure columns.
           env: BASE, POOL, ROUNDS, NT, SMOKE (SMOKE also checks ex_cos against r5b_expo.exposure_feats: EXCOS_MATCH).
  val|final  FEXTRA npz for box/box3_famx.py (layout of box/box3_g5_extra.py: Ftr / Ate / names / Rtr / Rte / mode /
           cuts), training block d as of c_d = T0 + d days (val d = 1..3, final d = 1..6), the test block as of C4 / C7.
           env: CACHE, PRE (v_, val only), OUT, DATA_DIR. SMOKE=1: first 1,000 events per block, OUT -> .smoke.npz and a
           LEAKTEST (post-cutoff labels flipped and post-cutoff non-target impressions scrambled must leave every column
           unchanged).
  merge    OUT=<b11 npz> MERGE=<other FEXTRA npz>: MERGE columns first, B11 appended (rows asserted equal).
  cmp      CTL_VA CTL_R B11_VA B11_R: standalone family AUC, b11 - control per gate fold (the gate is the verdict).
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
if MODE == "merge":
    o, mz = os.environ["OUT"], os.environ["MERGE"]; a = dict(np.load(o)); b = np.load(mz)
    assert str(b["mode"]) == str(a["mode"]) and np.array_equal(b["Rtr"], a["Rtr"]) and np.array_equal(b["Rte"], a["Rte"]), \
        "MERGE rows differ"
    a["Ftr"] = np.hstack([b["Ftr"], a["Ftr"]]); a["Ate"] = np.hstack([b["Ate"], a["Ate"]])
    a["names"] = np.array([str(x) for x in b["names"]] + [str(x) for x in a["names"]])
    np.savez(o + ".tmp.npz", **a); os.replace(o + ".tmp.npz", o); print("MERGED", mz, a["Ftr"].shape); sys.exit(0)
if MODE == "cmp":
    from sklearn.metrics import roc_auc_score
    pc, rc, pb, rb = [np.load(os.environ[k]) for k in ("CTL_VA", "CTL_R", "B11_VA", "B11_R")]
    assert np.array_equal(rc, rb), "control / b11 rows differ"
    Tc = np.load(f"{os.environ.get('DATA_DIR', 'data')}/train.npz"); y = Tc["r_click"][rb].astype(int)
    f = (Tc["r_ev"][rb].astype(np.int64) * np.int64(2654435761) % 2 ** 32) % 4
    d = [roc_auc_score(y[f == k], pb[f == k]) - roc_auc_score(y[f == k], pc[f == k]) for k in range(4)]
    print(f"STANDALONE b11 - ctl {roc_auc_score(y, pb) - roc_auc_score(y, pc):+.5f} folds {np.round(d, 5)} "
          f"(ctl {roc_auc_score(y, pc):.5f}; the gate lines are the verdict)"); sys.exit(0)

import scipy.sparse as sp                      # noqa: E402
from scipy.sparse.linalg import svds           # noqa: E402

SMOKE = int(os.environ.get("SMOKE", 0)); K = 24; Q_T = 0.40; MIN_EV = 5
D = os.environ.get("DATA_DIR", "data")
T = dict(np.load(f"{D}/train.npz")); E = dict(np.load(f"{D}/eval.npz"))
NI = max(50000, int(max(T["r_item"].max(), E["r_item"].max())) + 1)
NU = max(54456, int(max(T["r_user"].max(), E["r_user"].max())) + 1)
r_ts = T["e_ts"][T["r_ev"]]
assert E["e_ts"].min() >= C7 and r_ts.max() < C7, "train / eval split not at C7"
# train.npz rows are contiguous per event (time order) but event ids are NOT ascending: assert contiguity only
assert (np.diff(T["r_ev"]) != 0).sum() + 1 == len(np.unique(T["r_ev"])) and len(T["r_ev"]) % 10 == 0, \
    "train rows not contiguous per event"
relu = lambda z: np.maximum(z, 0.0)


def first_mask(tu, tts):
    """r5b_expo.first_event_mask: rows of each user's first target event (rows in events of 10)."""
    eu_ = tu.reshape(-1, 10)[:, 0]; et = tts.reshape(-1, 10)[:, 0]
    o = np.lexsort((et, eu_)); f = np.zeros(len(eu_), bool)
    f[o[np.r_[True, eu_[o][1:] != eu_[o][:-1]]]] = True
    return np.repeat(f, 10)


def expo(c, S, rows, r_item=None):
    """ex_cos at cutoff c: target rows (r5b_expo recipe exactly) and every pre-cutoff train row (profile at c).
    Returns (target ex_cos, pre-cutoff row ids, their ex_cos). r_item overrides the train items (LEAKTEST)."""
    r_item = T["r_item"] if r_item is None else r_item
    rows = np.asarray(rows, np.int64); ev = S["r_ev"][rows]
    assert len(rows) % 10 == 0 and (ev.reshape(-1, 10) == ev.reshape(-1, 10)[:, :1]).all(), "rows not in 10-row events"
    assert (S["e_ts"][ev] >= c).all(), "a target event lies before its cutoff"
    pre = np.flatnonzero(r_ts < c); assert (T["e_ts"][T["r_ev"][pre]] < c).all()
    bu = T["r_user"][pre].astype(np.int64); bi = r_item[pre].astype(np.int64)
    tu = S["r_user"][rows].astype(np.int64); ti = S["r_item"][rows].astype(np.int64)
    fm = first_mask(tu, S["e_ts"][ev])
    key = np.unique(np.r_[bu * NI + bi, tu[fm] * NI + ti[fm]]); Lu, Li = key // NI, key % NI
    M = sp.csr_matrix((np.ones(len(Lu), np.float32), (Lu, Li)), shape=(NU, NI))
    r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
    Mn = sp.diags(1 / np.maximum(r, 1) ** 0.5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** 0.5)
    _, s, Vt = svds(Mn.astype(np.float64), k=K, random_state=0); o = np.argsort(-s)
    Fi = Vt[o].T * np.sqrt(s[o]); Fi = (Fi / (np.linalg.norm(Fi, axis=-1, keepdims=True) + 1e-9)).astype(np.float32)
    del M, Mn
    nb = np.bincount(bu, minlength=NU).astype(np.float32)
    Pb = np.zeros((NU, K), np.float32); np.add.at(Pb, bu, Fi[bi])
    fi = Fi[ti]; own = fi.reshape(-1, 10, K).sum(1)
    eu = (Pb[tu] + np.repeat(own, 10, 0)) / (nb[tu] + 10)[:, None]
    tc = ((eu[:, 1:] * fi[:, 1:]).sum(1) / (np.linalg.norm(eu[:, 1:], axis=1) + 1e-9)).astype(np.float64)
    Pn = Pb[:, 1:] / (np.linalg.norm(Pb[:, 1:], axis=1, keepdims=True) + 1e-9)
    pc = np.empty(len(pre), np.float64)
    for a in range(0, len(pre), 1_000_000):
        z = slice(a, a + 1_000_000); pc[z] = (Pn[bu[z]] * Fi[bi[z], 1:]).sum(1)
    return tc, pre, pc


def _sm(w, X):
    z = w * X; z = z - z.max(1, keepdims=True); p = np.exp(z); return p / p.sum(1, keepdims=True)


def _score_info(w, X, Y):
    P = _sm(w, X); m1 = (P * X).sum(1); m2 = (P * X * X).sum(1); Ys = Y.sum(1)
    return (Y * X).sum(1) - Ys * m1, Ys * (m2 - m1 * m1)


def fit(c, pre, pc, r_click=None):
    """Per-user EB slopes on h and ex_cos from the pre-cutoff events (labels e_ts < c only)."""
    r_click = T["r_click"] if r_click is None else r_click
    assert len(pre) % 10 == 0 and (r_ts[pre] < c).all()
    evp = T["r_ev"][pre].reshape(-1, 10); assert (evp == evp[:, :1]).all(), "pre-cutoff rows not in 10-row events"
    Y = r_click[pre].astype(np.float64).reshape(-1, 10); kp = Y.sum(1) > 0
    ue = T["r_user"][pre][::10].astype(np.int64)[kp]; par = (evp[kp, 0] % 2).astype(int); Y = Y[kp]
    t = float(np.quantile(pc, Q_T)); nce = np.bincount(ue, minlength=NU).astype(float)
    nrow = np.bincount(T["r_user"][pre].astype(np.int64), minlength=NU)
    U = {"t": t, "nev": np.log1p(nce), "_nce": nce, "_nrow": nrow, "_ue": ue, "_par": par}
    for nm, x in (("h", relu(pc - t)), ("c", pc)):
        X = x.reshape(-1, 10)[kp]; w = 0.0
        for _ in range(12):
            s_, i_ = _score_info(w, X, Y); st = s_.sum() / max(i_.sum(), 1e-12); w += st
            if abs(st) < 1e-7:
                break
        s_, i_ = _score_info(w, X, Y)
        S = np.bincount(ue, s_, NU); I = np.bincount(ue, i_, NU)
        sel = (nce >= MIN_EV) & (I > 1e-9)
        tau2 = max(float(np.var(S[sel] / I[sel]) - np.mean(1 / I[sel])), 1e-6) if sel.sum() > 10 else 1e-6
        U[f"w0{nm}"] = w; U[f"tau2{nm}"] = tau2
        U[f"w{nm}"] = w + S / (I + 1 / tau2); U[f"k{nm}"] = I / (I + 1 / tau2)
        U[f"_se{nm}"] = s_; U[f"_ie{nm}"] = i_
    return U


def cols(tc, S, rows, U):
    rows = np.asarray(rows, np.int64); u = S["r_user"][rows].astype(np.int64)
    th = relu(tc - U["t"]); F = {}
    F["b11_wh"], F["b11_wc"] = U["wh"][u], U["wc"][u]
    F["b11_kh"], F["b11_kc"], F["b11_nev"] = U["kh"][u], U["kc"][u], U["nev"][u]
    ev = lambda v: v.reshape(-1, 10)
    rep = lambda v: np.repeat(v, 10)
    for nm, x in (("h", th), ("c", tc)):
        w = F[f"b11_w{nm}"]; d = w - U[f"w0{nm}"]
        F[f"b11_w{nm}_x_{nm}"] = w * x; F[f"b11_dw{nm}_x_{nm}"] = d * x
        F[f"b11_w{nm}_x_{nm}d"] = w * (x - rep(ev(x).max(1)))
        z = ev(w * x); ls = z - z.max(1, keepdims=True); ls = ls - np.log(np.exp(ls).sum(1, keepdims=True))
        F[f"b11_ls{nm}"] = ls.ravel()
    F["b11_dwc_x_cc"] = (F["b11_wc"] - U["w0c"]) * (tc - rep(ev(tc).mean(1)))
    z0 = ev(U["w0h"] * th); l0 = z0 - z0.max(1, keepdims=True); l0 = l0 - np.log(np.exp(l0).sum(1, keepdims=True))
    F["b11_dlsh"] = F["b11_lsh"] - l0.ravel()
    return {k: np.asarray(v, np.float32) for k, v in F.items()}, th


def ufmt(U):
    return (f"t {U['t']:.4f} w0h {U['w0h']:+.3f} tau2h {U['tau2h']:.4f} w0c {U['w0c']:+.3f} tau2c {U['tau2c']:.4f} "
            f"users >= {MIN_EV} clicked events {int((U['_nce'] >= MIN_EV).sum()):,}")


# ------------------------------------------------------------------ pretest: gate 0 + residual over the kept blend
if MODE == "pretest":
    import lightgbm as lgb
    from scipy.stats import norm
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    Z = np.load(os.environ.get("POOL", "adx/pool_rg/pool_r6_rg.npz"))
    y = Z["y_va"].astype(int); vri = Z["va_rowidx"].astype(np.int64)
    base_path = os.environ.get("BASE", "box/work/b11/base_kept_va.npy")
    if not os.path.exists(base_path):
        os.makedirs(os.path.dirname(base_path) or ".", exist_ok=True)
        argv = sys.argv; sys.argv = ["gate.py", "show"]; g = {}
        exec(open("box/gate.py").read().split("if a.cmd")[0], g)
        np.save(base_path, g["blend"](g["pool"]("va"))); sys.argv = argv
    base = np.load(base_path); assert len(base) == len(y)
    ev_of = T["r_ev"][vri]
    assert (T["e_ts"][ev_of] >= C4).all() and len(vri) % 10 == 0
    fold = (ev_of.astype(np.int64) * np.int64(2654435761) % 2 ** 32) % 4
    if SMOKE:
        keep = np.repeat((np.arange(len(vri) // 10) % 5) == 0, 10)
        vri, y, base, ev_of, fold = vri[keep], y[keep], base[keep], ev_of[keep], fold[keep]
    say(f"pretest: {len(vri):,} pool rows ({len(vri) // 10:,} events), base AUC {roc_auc_score(y, base):.5f}")
    tc, pre, pc = expo(C4, T, vri); say(f"  ex_cos done: pre-C4 rows {len(pre):,}")
    if SMOKE:
        sys.path.insert(0, os.getcwd()); from r5b_expo import exposure_feats  # noqa: E402
        ref = exposure_feats(T["r_user"][pre], T["r_item"][pre], T["r_user"][vri], T["r_item"][vri],
                             first_mask(T["r_user"][vri].astype(np.int64), T["e_ts"][ev_of]))["ex_cos"]
        dd = float(np.abs(ref - tc).max()); print(f"EXCOS_MATCH max|diff| {dd:.2e} ({'OK' if dd < 1e-3 else 'FAIL'})", flush=True)
    U = fit(C4, pre, pc); say("  as of C4: " + ufmt(U))
    # gate 0: split-half reliability of w_u (odd / even pre-C4 clicked events), users with >= 30 pre-C4 rows
    rng = np.random.default_rng(0); g0 = {}
    for nm in ("h", "c"):
        tau2 = U[f"tau2{nm}"]; hs = []
        for p in (0, 1):
            m = U["_par"] == p
            S = np.bincount(U["_ue"][m], U[f"_se{nm}"][m], NU); I = np.bincount(U["_ue"][m], U[f"_ie{nm}"][m], NU)
            hs.append((S / (I + 1 / tau2), I))
        sel = (U["_nrow"] >= 30) & (hs[0][1] > 1e-9) & (hs[1][1] > 1e-9)
        a_, b_ = hs[0][0][sel], hs[1][0][sel]; r = float(np.corrcoef(a_, b_)[0, 1]) if sel.sum() > 10 else 0.0
        null = np.array([np.corrcoef(a_, rng.permutation(b_))[0, 1] for _ in range(200)]) if sel.sum() > 10 else np.zeros(2)
        z = (r - null.mean()) / max(null.std(), 1e-12); g0[nm] = (r >= 0.10) and (z >= 3)
        print(f"GATE0 {nm}: users {int(sel.sum()):,} split-half r {r:+.4f} z {z:+.2f} vs 200 perms -> "
              f"{'PASS' if g0[nm] else 'FAIL'}", flush=True)
    gate0 = g0["h"] or g0["c"]
    F, th = cols(tc, T, vri, U); F = pd.DataFrame(F)
    X_cols = list(F.columns)
    rep = lambda v: np.repeat(v, 10)
    F["ex_cos"] = tc; F["hinge"] = th
    F["ex_cos_dmax"] = tc - rep(tc.reshape(-1, 10).max(1)); F["hinge_dmax"] = th - rep(th.reshape(-1, 10).max(1))
    P_cols = ["ex_cos", "hinge", "ex_cos_dmax", "hinge_dmax"]
    for c_ in X_cols:
        say(f"  {c_:14s} mean {F[c_].mean():+.4f} sd {F[c_].std():.4f}")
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
    for nm, o in [("base", base), ("calib", o0), ("X  (B11)", ox), ("P  (expo ctx)", op), ("PX (P + B11)", opx)]:
        print(f"{nm:14s} {roc_auc_score(y, o):.5f} folds {np.round(fa(o), 5)}")
    dx = fa(ox) - a0; dpx = fa(opx) - fa(op); dp = fa(op) - a0
    print(f"X - calib   {roc_auc_score(y, ox) - roc_auc_score(y, o0):+.5f} folds {np.round(dx, 5)}")
    print(f"P - calib   {roc_auc_score(y, op) - roc_auc_score(y, o0):+.5f} folds {np.round(dp, 5)}")
    print(f"PX - P      {roc_auc_score(y, opx) - roc_auc_score(y, op):+.5f} folds {np.round(dpx, 5)}")
    for c_, v in sorted(zip(X_cols, ix), key=lambda t: -t[1]):
        print(f"  gain {c_:14s} {v / max(ix.sum(), 1e-12):.4f}")
    v = "PASS" if (dx >= 1e-4).all() else ("DEAD" if dx.mean() < 5e-5 else "PARK")
    if not gate0:
        v = "DEAD"
    print(f"VERDICT B11: {v}{' (SMOKE: not a verdict)' if SMOKE else ''} gate0 {'PASS' if gate0 else 'FAIL'} "
          f"X - calib mean {dx.mean():+.5f} min {dx.min():+.5f} (4/4 >= +0.00010 needed); PX - P mean {dpx.mean():+.5f}")
    os.makedirs("box/work/b11", exist_ok=True)
    if not SMOKE:
        np.save("box/work/b11/pretest_oof_X.npy", ox); np.save("box/work/b11/pretest_oof_PX.npy", opx)
    say("B11_PRETEST_DONE")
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
sub = lambda m: m[:10000] if SMOKE else m

NAMES = None; Ftr = None
for d in range(1, NTR_DAYS + 1):
    c = T0 + d * DAY; m = sub(np.flatnonzero(blk == d)); rr = Rtr[m]
    tc, pre, pc = expo(c, T, rr); U = fit(c, pre, pc); F, _ = cols(tc, T, rr, U)
    if NAMES is None:
        NAMES = list(F); Ftr = np.zeros((len(Rtr), len(NAMES)), np.float32)
    Ftr[m] = np.column_stack([F[n] for n in NAMES])
    say(f"  block {d} (cut {c}): " + ufmt(U))
    if SMOKE and d == 1:            # LEAKTEST: post-cutoff labels / non-target impressions must not move any column
        post = r_ts >= c
        rcl = T["r_click"].copy(); rcl[post] = 1 - rcl[post]
        scr = post & ~np.isin(T["r_ev"], np.unique(T["r_ev"][rr]))
        ri2 = T["r_item"].copy(); ri2[scr] = np.random.default_rng(0).integers(0, NI, int(scr.sum())).astype(ri2.dtype)
        tc2, pre2, pc2 = expo(c, T, rr, ri2); assert np.array_equal(pre, pre2)
        F2, _ = cols(tc2, T, rr, fit(c, pre2, pc2, rcl))
        dmax = {n: float(np.abs(F[n] - F2[n]).max()) for n in NAMES}; bad = [n for n in NAMES if dmax[n] > 1e-6]
        print("LEAKTEST " + ("OK" if not bad else f"FAIL {[(n, dmax[n]) for n in bad]}"), flush=True); assert not bad
te_m = sub(np.arange(len(Rte)))
tc, pre, pc = expo(END_TR, S_te, Rte[te_m]); U = fit(END_TR, pre, pc); F, _ = cols(tc, S_te, Rte[te_m], U)
say("  test (cut END_TR): " + ufmt(U))
Ate = np.zeros((len(Rte), len(NAMES)), np.float32); Ate[te_m] = np.column_stack([F[n] for n in NAMES])
assert np.isfinite(Ftr).all() and np.isfinite(Ate).all()
mtr = np.zeros(len(Rtr), bool); mtr[np.concatenate([sub(np.flatnonzero(blk == d)) for d in range(1, NTR_DAYS + 1)])] = True
for j, n in enumerate(NAMES):
    say(f"  {n:14s} train mean {Ftr[mtr, j].mean():+.4f} sd {Ftr[mtr, j].std():.4f} | test mean {Ate[te_m, j].mean():+.4f} "
        f"sd {Ate[te_m, j].std():.4f}")
if SMOKE:
    OUT = OUT.replace(".npz", "") + ".smoke.npz"
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True); tmp = OUT + ".tmp.npz"
np.savez(tmp, Ftr=Ftr, Ate=Ate, names=np.array(NAMES), Rtr=Rtr, Rte=Rte, mode=MODE,
         cuts=np.array([T0 + d * DAY for d in range(1, NTR_DAYS + 2)], np.int64))
os.replace(tmp, OUT); say(f"B11X_OK wrote {OUT}: {NAMES}")
