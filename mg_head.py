#!/usr/bin/env python3
"""loop-magpie L15: shared head upgrade pack for the magpie L-lineages (L1 now; L2/L3/L6/L8/L12/L14 via an adapter).

Two steps, both keyed to the ROWS of the box's production K24 caches (box J2: fam2.sh layout box/work/k24/{v_*,final_*}
or caches.sh layout data/s4b24_* + data_fb24/final_*), so the frames are exactly the production TARGETS=all frames:
for cutoff c_d, the events in [c_d, c_d + 1 day) PLUS each user's first event in [c_d, end) (the later-first events
that look like eval rows), end = the val cutoff (24 Jan, VAL_DAY=4) in val mode and 27 Jan in final mode.

  STEP=cols HMODE=val|final DAY=d CACHE=<dir> [PRE=v_] LIN=l1 CD=<col dir> python mg_head.py
      one process per cutoff day (val d = 1..4, final d = 1..7): the lineage's fit at c_d, columns for exactly the cache
      rows whose own cutoff is c_d (training block d of Rtr, recovered as box/family.py / mg_l11_cols.py do; test day =
      every row of Rva / final_Rev). Writes CD/mg_head_<LIN>_<HMODE>_c<d>.npz (rows = cache keys in cache order, X, names,
      cut, mode, day, lin, cfg). Same row logic and asserts as mg_l11_cols.py, but the lineage's FULL column set is kept
      (the head has no production base columns, so counts / context stay in).
  STEP=head HMODE=val|final CACHE=<dir> [PRE=v_] LIN=l1 CD=<col dir> EXPO=<expo_{mode}.npz> OUT=<dir> NAME=<arm>
      joins, by train-row index, [lineage columns | cache exposure columns (regex XCOLS on the cache's cols file) |
      production exposure block (Q11 + Q23, expo_{mode}.npz as built by box/family.py / mg_l11_family.py EXPO_ONLY,
      row-aligned with the cache's Rtr / Rte)], trains the LightGBM bag (NSEED 4 x NR 900, lr 0.03, 63 leaves,
      min_data 300) and the 11-way MNL net (2 x 128 MLP per row + no-click logit from slate mean/max, 6 epochs Adam 1e-3),
      and writes:
        val:   OUT/<NAME>x_va.npy (GBDT), <NAME>m_va.npy (MNL), <NAME>xm_va.npy (probit-rank average, equal weights),
               OUT/<NAME>_Rva.npy (= the cache's Rva, train-row indices)  -> box/gate.py gate --val ... --val-rows ...
        final: OUT/l1/<NAME>{x,m,xm}_ev.npy + OUT/<NAME>_Rev.npy (= final_Rev, eval.npz row indices) -> gate.py keep
      no backbone init and no production taste columns (decorrelation is the point of an L-head).

Lineage adapters (ADAPTERS below): a lineage plugs in with a small class: `module` (an L script that runs nothing when
imported with MODE=lib and exposes the mg_l1_sals data globals r_ev r_user r_item r_click e_user e_ts e_tb e_dt h_off
h_item h_ts ev_of_h hu ord_ev ev_rows, read by its fit at call time), `prefix`, `drop`, `cfg()`, and
`columns(cut, evs) -> (X float32, names, rows)` = its fit at `cut` + per-row columns for the 10 rows of each event in
`evs`, rows = global row indices (train rows; eval rows offset by the train row count after append_eval). Lineages with
different globals override `after_append()`.

env (cols): LEAKTEST=1 -> refit with every label / non-own slate item / history item at or after the cutoff randomised
     and assert identical columns (the leak rule, checked at runtime; smoke runs it). SMOKE=1: SW=SMOKE_SW (2) and only the
     first SMOKE_EV (2,000) events of the block (not joinable in full; head SMOKE=1 accepts the gaps). FRAME_MIN (0.95):
     minimum share of the TARGETS=all frame of c_d that the cache block covers (asserted; the block must be a subset).
env (head): XCOLS (cache columns, regex, default `^(ex_|ui_imp|u_exp_|i_imp$|u_imp$|u_since_last_imp)`), NOEXPO=1 (no
     cache exposure columns and no expo block: the exposure-effect control), NOLIN=1 (exposure-only control), LDROP
     (regex, drop lineage columns), NSEED 4, NR 900, NR_FINAL (= NR), LR 0.03, LEAVES 63, MINDATA 300, NT, MNL=0 to skip
     the net, MNL_SEEDS 1, MNL_EP 6, MNL_H 128, MNL_LR 1e-3, MNL_BS 1024 (events), POOL (pool npz: extra report lines),
     XPROD=1 (L25: taste x exposure products / differences + their within-event _dmax/_rk, xprod_cols; XPROD_T, XPROD_E
     regexes; computed only from columns already in the row and its own slate, train-frame median/IQR),
     EXPO_EXTRA=<npz> (L28, default off: mg_l28_expoB.py's history-as-exposure columns, appended to the expo block as
     xp_<name>; mode and Rtr / Rte asserted equal to the cache's; their gain ranks get an `EXTRA gain ranks` line).
Leak: STEP=cols fits at c_d read only slates with e_ts < c_d and history with h_ts < c_d (inside the lineage's own fit;
final mode appends the eval events, all e_ts >= 27 Jan with dummy labels); every scored event has e_ts >= c_d (asserted);
a scored row adds only its own slate and its own history with h_ts < c_d (HCUT=1); LEAKTEST randomises everything at or
after c_d except the scored slates' items and asserts the columns do not move. The exposure columns are the production
cache's / production expo code's (impressions before the row's cutoff plus its own slate). Later-first frame events have
e_ts < 24 Jan (val) / < 27 Jan (final) and take the c_d fit, as the production cache does. Eval labels are never read.
"""
import importlib
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)

STEP = os.environ["STEP"]; assert STEP in ("cols", "head"), STEP
HMODE = os.environ["HMODE"]; assert HMODE in ("val", "final"), HMODE
CACHE = os.environ["CACHE"]; PRE = os.environ.get("PRE", "v_") if HMODE == "val" else "final_"
LIN = os.environ.get("LIN", "l1"); CD = os.environ.get("CD", f"data_l15/{LIN}")
SMOKE = int(os.environ.get("SMOKE", 0))
D = os.environ.get("DATA_DIR", "data")
DAY, T0 = 86400, 1737331200
C4, C7 = T0 + 4 * DAY, T0 + 7 * DAY
NTR_DAYS = 3 if HMODE == "val" else 6
TEST_DAY = NTR_DAYS + 1
END_TR = C4 if HMODE == "val" else C7          # no training target at or after the val cutoff (val) / 27 Jan (final)
NU, NI, NEV_ROWS = 54456, 50000, 529390
F32 = np.float32


def cache_blocks(ets):
    """Training block d (1..NTR_DAYS) of each cache training row: Rtr is the concatenation of pipeline.train_events(c_d)
    over the cutoffs in order, time-sorted inside a block; a new block starts where the row time decreases
    (box/family.py, box/xfam.py, mg_l11_cols.py)."""
    blk = np.zeros(len(ets), int); starts = np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]
    for b, s in enumerate(starts):
        blk[s:] = b + 1
    days = np.unique(blk).tolist()
    assert days == list(range(1, NTR_DAYS + 1)), f"cache blocks {days}, expected 1..{NTR_DAYS} (STEP_H must be 24)"
    assert (starts % 10 == 0).all(), "a block does not start on an event boundary"
    for d in days:
        e = ets[blk == d]
        assert (e >= T0 + d * DAY).all() and (e < END_TR).all(), f"block {d} rows outside [c_{d}, end)"
    return blk


# ====================================================================== lineage adapters
def append_eval(M):
    """Append the eval events to a lineage module's data globals exactly as mg_l1_sals MODE=final / mg_l11_cols.py do."""
    ev = np.load(f"{D}/eval.npz", allow_pickle=False)
    nEt, nRt, nHt = len(M.e_user), len(M.r_ev), len(M.h_item)
    assert ev["e_ts"].min() >= C7 and M.e_ts.max() < C7 and ev["h_off"][0] == 0 and M.h_off[-1] == nHt
    assert len(ev["r_ev"]) == NEV_ROWS
    M.r_ev = np.concatenate([M.r_ev, ev["r_ev"].astype(np.int64) + nEt]); M.r_user = np.concatenate([M.r_user, ev["r_user"]])
    M.r_item = np.concatenate([M.r_item, ev["r_item"]])
    M.r_click = np.concatenate([M.r_click, np.zeros(len(ev["r_ev"]), M.r_click.dtype)])   # dummy: never read by a fit
    M.e_user = np.concatenate([M.e_user, ev["e_user"]]); M.e_ts = np.concatenate([M.e_ts, ev["e_ts"]])
    M.e_tb = np.concatenate([M.e_tb, ev["e_tb"]]); M.e_dt = np.concatenate([M.e_dt, ev["e_dt"]])
    M.h_off = np.concatenate([M.h_off[:-1], ev["h_off"] + nHt]); M.h_item = np.concatenate([M.h_item, ev["h_item"]])
    M.h_ts = np.concatenate([M.h_ts, ev["h_ts"]])
    M.ev_of_h = np.repeat(np.arange(len(M.e_user)), np.diff(M.h_off)).astype(np.int32); M.hu = M.e_user[M.ev_of_h]
    M.ord_ev = np.argsort(M.r_ev, kind="stable"); M.ev_rows = M.ord_ev.reshape(-1, 10)
    assert (M.ev_rows[nEt:] >= nRt).all() and (M.e_user[M.r_ev] == M.r_user).all()


class ModuleAdapter:
    module, prefix, drop, env = None, "", set(), {}

    def __init__(self, final):
        os.environ["MODE"] = "lib"     # the L script defines its data + functions and runs none of its modes
        os.environ["HCUT"] = "1"       # no post-cutoff own history anywhere (val / eval rows never have it)
        for k, v in self.env.items():
            os.environ.setdefault(k, v)
        if SMOKE:
            os.environ["SW"] = os.environ.get("SMOKE_SW", "2")
        self.mod = importlib.import_module(self.module)
        self.nEt, self.nRt = len(self.mod.e_user), len(self.mod.r_ev)
        if final:
            append_eval(self.mod); self.after_append()

    def after_append(self):
        pass

    def cfg(self):
        return ""

    def columns(self, cut, evs):
        raise NotImplementedError


class L1(ModuleAdapter):
    """mg_l1_sals.py: signed observed-only ALS. Config from env (JOB-magpie-1: K=16 INIT=svd WS=0.1 LAM=3 SW=20 A=0.3)."""
    module, prefix = "mg_l1_sals", "l1_"
    drop = {"dot0", "nfold"}           # HCUT=1: fold-in is a no-op, dot0 == dotf and nfold == 0

    def cfg(self):
        L = self.mod
        return f"K{L.K}_A{L.A}_L{L.LAM}_W{L.WS}_B{L.BIAS}_{L.INIT}_SW{L.SW}_HCUT{L.HCUT}"

    def columns(self, cut, evs):
        F = self.mod.fit(cut)
        assert F["cut"] == cut
        X, names, rows = self.mod.event_features(F, evs)
        del F
        return X, names, rows


# Later lineages: subclass ModuleAdapter (module = "mg_l14_sph", "mg_l2_mnl_box", ...), reuse L1.columns when the script
# keeps mg_l1_sals' fit/event_features signatures, else call its own fit + frame functions and return (X, names, rows).
ADAPTERS = {"l1": L1}
for _m in filter(None, os.environ.get("MG_ADAPTERS", "").split(",")):   # extra adapter modules (e.g. mg_l9_adapters):
    importlib.import_module(_m).register(sys.modules[__name__])          # register(H) adds H.ModuleAdapter subclasses


# ====================================================================== STEP=cols
def frame_events(M, c, end, nEt):
    """pipeline.train_events(c, end) with TARGETS=all and STEP 24 h (copied, pipeline is not imported)."""
    et, eu = M.e_ts[:nEt], M.e_user[:nEt]
    m = np.where((et >= c) & (et < end))[0]                      # events are time-sorted
    _, first = np.unique(eu[m], return_index=True)
    w = np.where((et >= c) & (et < min(c + DAY, end)))[0]
    return np.union1d(m[first], w)


def leak_test(A, cut, evs, X1, names1, rows1):
    """Refit with every label at/after the cutoff, every non-own slate item at/after the cutoff and every history item
    at/after the cutoff randomised; the columns must not move."""
    M = A.mod; rng = np.random.default_rng(12345)
    keep = {k: getattr(M, k) for k in ("r_click", "r_item", "h_item")}
    fut = M.e_ts[M.r_ev] >= cut
    own = np.zeros(len(M.r_ev), bool); own[M.ev_rows[evs].ravel()] = True
    rc = keep["r_click"].copy(); rc[fut] = rng.integers(0, 2, int(fut.sum())).astype(rc.dtype)
    ri = keep["r_item"].copy(); mm = fut & ~own; ri[mm] = rng.integers(0, NI, int(mm.sum())).astype(ri.dtype)
    hi = keep["h_item"].copy(); mh = M.h_ts >= cut; hi[mh] = rng.integers(0, NI, int(mh.sum())).astype(hi.dtype)
    log(f"LEAKTEST: randomised {int(fut.sum()):,} labels, {int(mm.sum()):,} slate items, {int(mh.sum()):,} history items "
        f"at/after the cutoff; refitting")
    M.r_click, M.r_item, M.h_item = rc, ri, hi
    try:
        X2, names2, rows2 = A.columns(cut, evs)
    finally:
        M.r_click, M.r_item, M.h_item = keep["r_click"], keep["r_item"], keep["h_item"]
    assert names2 == names1 and np.array_equal(rows2, rows1)
    dif = np.abs(X2.astype(np.float64) - X1.astype(np.float64))
    tol = 1e-4 + 1e-3 * np.abs(X1.astype(np.float64))
    bad = ~((dif <= tol) | (np.isnan(X1) & np.isnan(X2)))
    if bad.any():
        j = np.flatnonzero(bad.any(0))
        raise AssertionError("LEAKTEST FAILED: columns depend on data at/after the cutoff: "
                             + ", ".join(f"{names1[k]} (max diff {np.nanmax(dif[:, k]):.3g})" for k in j[:20]))
    log(f"LEAKTEST_OK (max abs diff {np.nanmax(dif) if dif.size else 0:.2e})")


def run_cols():
    if LIN not in ADAPTERS:
        raise SystemExit(f"unknown LIN {LIN}; known {sorted(ADAPTERS)}")
    DAYI = int(os.environ["DAY"]); assert 1 <= DAYI <= TEST_DAY, f"DAY {DAYI} out of range for {HMODE}"
    cut = T0 + DAYI * DAY
    A = ADAPTERS[LIN](HMODE == "final"); M = A.mod; nEt, nRt = A.nEt, A.nRt
    if DAYI == TEST_DAY:
        if HMODE == "val":
            keys = np.load(f"{CACHE}/{PRE}Rva.npy").astype(np.int64); gidx = keys; end = C7
        else:
            keys = np.load(f"{CACHE}/final_Rev.npy").astype(np.int64); gidx = keys + nRt; end = np.inf
            assert len(keys) == NEV_ROWS and keys.max() < NEV_ROWS
        assert len(np.unique(keys)) == len(keys)
        log(f"{HMODE} test rows: {len(keys):,} (cutoff day {DAYI})")
    else:
        Rtr = np.load(f"{CACHE}/{PRE}Rtr.npy").astype(np.int64)
        blk = cache_blocks(M.e_ts[M.r_ev[Rtr]])
        keys = Rtr[blk == DAYI]; gidx = keys; end = END_TR
        assert len(np.unique(keys)) == len(keys), "a training row repeats inside one block"
        bev = np.unique(M.r_ev[keys]); fev = frame_events(M, cut, END_TR, nEt)
        inb = np.isin(bev, fev); cov = len(bev) / max(len(fev), 1)
        late = int((M.e_ts[bev] >= cut + DAY).sum())
        log(f"{HMODE} training block day {DAYI}: {len(keys):,} rows / {len(bev):,} events of {len(Rtr):,} rows; "
            f"later-first events {late:,}; TARGETS=all frame {len(fev):,} events, block covers {cov:.4f}")
        assert inb.all(), f"{int((~inb).sum())} block events are not in the TARGETS=all frame of c_{DAYI}"
        assert cov >= float(os.environ.get("FRAME_MIN", 0.95)), f"block covers only {cov:.4f} of the frame"
        del Rtr, blk
    evs = np.unique(M.r_ev[gidx])
    assert len(gidx) == 10 * len(evs) and np.array_equal(np.sort(gidx), np.sort(M.ev_rows[evs].ravel())), \
        "cache rows are not whole 10-row events"
    assert (M.e_ts[evs] >= cut).all() and (M.e_ts[evs] < end).all(), "a scored event lies outside [cutoff, end)"
    assert (evs >= nEt).all() if (HMODE == "final" and DAYI == TEST_DAY) else (evs < nEt).all()
    if SMOKE:
        evs = evs[:int(os.environ.get("SMOKE_EV", 2000))]
        sel = np.isin(M.r_ev[gidx], evs); keys, gidx = keys[sel], gidx[sel]
        log(f"SMOKE: {len(evs)} events, {len(keys)} rows")
    X, names, rows = A.columns(cut, evs)
    rows = np.asarray(rows, np.int64)
    assert X.shape == (len(rows), len(names)) and np.array_equal(np.sort(rows), np.sort(M.ev_rows[evs].ravel())), \
        "the adapter scored rows other than the requested events"
    if int(os.environ.get("LEAKTEST", 0)):
        leak_test(A, cut, evs, X, names, rows)
    kc = [j for j, n in enumerate(names) if n not in A.drop]
    o = np.argsort(rows); p = np.minimum(np.searchsorted(rows[o], gidx), len(rows) - 1)
    assert (rows[o][p] == gidx).all(), "row join failed"
    Xs = np.ascontiguousarray(X[o[p]][:, kc], dtype=F32); nm = [A.prefix + names[j] for j in kc]
    del X
    log(f"{len(nm)} columns, {len(keys):,} rows, non-finite cells {int((~np.isfinite(Xs)).sum())}")
    if not (HMODE == "final" and DAYI == TEST_DAY):     # train rows: label sanity lines only, nothing is fitted on them
        from sklearn.metrics import roc_auc_score
        yy = M.r_click[gidx]
        for c in nm[:3] + [n for n in nm if n.endswith("cosf")][:1]:
            if 0 < yy.mean() < 1:
                log(f"  sanity AUC {c}: {roc_auc_score(yy, np.nan_to_num(Xs[:, nm.index(c)])):.4f}")
    os.makedirs(CD, exist_ok=True)
    path = f"{CD}/mg_head_{LIN}_{HMODE}_c{DAYI}.npz"
    np.savez(path + ".tmp.npz", rows=keys, X=Xs, names=np.array(nm), cut=np.int64(cut), mode=HMODE, day=DAYI, lin=LIN,
             cfg=A.cfg(), smoke=SMOKE)
    os.replace(path + ".tmp.npz", path)
    log(f"saved {path} ({A.cfg()})")


# ====================================================================== STEP=head
def rk(v):
    from scipy.stats import rankdata
    return rankdata(v) / len(v)


def within_auc(s, yy):
    S = s.reshape(-1, 10); Y = yy.reshape(-1, 10); has = Y.sum(1) == 1
    S, Y = S[has], Y[has]; pos = (S * Y).sum(1, keepdims=True)
    return float(((S < pos).sum(1) + 0.5 * ((S == pos).sum(1) - 1)).mean() / 9)


def within_spearman(a, b):
    from scipy.stats import rankdata
    Ar = rankdata(a.reshape(-1, 10), axis=1); Br = rankdata(b.reshape(-1, 10), axis=1)
    Ar -= Ar.mean(1, keepdims=True); Br -= Br.mean(1, keepdims=True)
    den = np.sqrt((Ar * Ar).sum(1) * (Br * Br).sum(1)); ok = den > 0
    return float(((Ar * Br).sum(1)[ok] / den[ok]).mean())


def take_cols(Xmm, idx):
    out = np.empty((len(Xmm), len(idx)), F32)
    for s in range(0, len(Xmm), 500000):
        out[s:s + 500000] = np.asarray(Xmm[s:s + 500000])[:, idx]
    return out


def join_lineage(blk, Rtr, Rte):
    if int(os.environ.get("NOLIN", 0)):
        return np.zeros((len(Rtr), 0), F32), np.zeros((len(Rte), 0), F32), []
    meta = {}

    def one(day, keys):
        z = np.load(f"{CD}/mg_head_{LIN}_{HMODE}_c{day}.npz")
        assert int(z["cut"]) == T0 + day * DAY and str(z["mode"]) == HMODE and str(z["lin"]) == LIN, f"col file day {day}"
        nm, cf = [str(x) for x in z["names"]], str(z["cfg"])
        meta.setdefault("names", nm); meta.setdefault("cfg", cf)
        assert nm == meta["names"] and cf == meta["cfg"], f"column names / config differ in day {day}"
        assert SMOKE or not int(z["smoke"]), f"day {day} column file is a SMOKE file"
        rows_, X_ = z["rows"].astype(np.int64), z["X"]
        o = np.argsort(rows_); p = np.minimum(np.searchsorted(rows_[o], keys), len(rows_) - 1)
        ok = rows_[o][p] == keys
        log(f"  {LIN} day {day}: {int(ok.sum()):,}/{len(keys):,} rows joined ({cf})")
        if not SMOKE:
            assert ok.all() and len(rows_) == len(keys), f"lineage join incomplete for day {day}"
        out = np.full((len(keys), X_.shape[1]), np.nan, F32); out[ok] = X_[o[p[ok]]]
        return out

    Ltr = None
    for d in range(1, NTR_DAYS + 1):
        m = np.flatnonzero(blk == d)
        Xd = one(d, Rtr[m].astype(np.int64))
        if Ltr is None:
            Ltr = np.full((len(Rtr), Xd.shape[1]), np.nan, F32)
        Ltr[m] = Xd
    Lte = one(TEST_DAY, Rte.astype(np.int64))
    names = meta["names"]; LDROP = os.environ.get("LDROP", "")
    kl = [j for j, n in enumerate(names) if not (LDROP and re.search(LDROP, n))]
    return Ltr[:, kl], Lte[:, kl], [names[j] for j in kl]


def lgb_bag(Xtr, ytr, Xte, FN, yte, NR):
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    NSEED = int(os.environ.get("NSEED", 1 if SMOKE else 4))
    prm = dict(objective="binary", learning_rate=float(os.environ.get("LR", 0.03)),
               num_leaves=int(os.environ.get("LEAVES", 63)), min_data_in_leaf=int(os.environ.get("MINDATA", 300)),
               feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=NT)
    ds = lgb.Dataset(Xtr, ytr, feature_name=FN, free_raw_data=False, params={"num_threads": NT, "verbose": -1})
    ds.construct()
    preds, CH = [], 300
    for sd in range(NSEED):
        prm["seed"] = sd
        bst = lgb.train(prm, ds, NR)
        acc = np.zeros(len(Xte)); msg = []
        for n0 in range(0, NR, CH):
            k = min(CH, NR - n0)
            acc += bst.predict(Xte, raw_score=True, start_iteration=n0, num_iteration=k)
            if yte is not None:
                msg.append(f"{n0 + k}: {roc_auc_score(yte, acc):.5f}")
        log(f"  LightGBM seed {sd} ({NR} rounds)" + (" test AUC at " + " ".join(msg) if msg else ""))
        assert np.isfinite(acc).all()
        preds.append(rk(acc))
        if sd == 0:
            gain_report(bst, FN)
    return np.mean(preds, 0)


EXPO_NAMES = set()
EXTRA_NAMES = []        # L28: EXPO_EXTRA columns (their gain ranks are logged)


def gain_report(bst, FN):
    g = bst.feature_importance("gain"); assert len(g) == len(FN)
    o = np.argsort(-g); rank = np.empty(len(g), int); rank[o] = np.arange(1, len(g) + 1); tot = g.sum() + 1e-12
    log("  top 30 by gain: " + ", ".join(f"{FN[j]} {g[j] / tot:.3f}" for j in o[:30]))
    if EXPO_NAMES:
        je = [j for j, n in enumerate(FN) if n in EXPO_NAMES]
        best = min(rank[j] for j in je); share = sum(g[j] for j in je) / tot
        log(f"  SANITY exposure best gain rank {best} of {len(g)}, exposure gain share {share:.3f} -> "
            + ("OK" if best <= 20 else "STOP-CHECK (no exposure column in the top 20: join wrong?)"))
    if EXTRA_NAMES:
        jx = [FN.index(n) for n in EXTRA_NAMES]
        log("  EXTRA gain ranks: " + ", ".join(f"{FN[j]} #{rank[j]} {g[j] / tot:.4f}" for j in jx)
            + f" | in top 30: {sum(rank[j] <= 30 for j in jx)} of {len(jx)}, extra gain share {sum(g[j] for j in jx) / tot:.3f}")


def mnl_head(Xtr, ytr, Xte):
    """11-way slate MNL (10 shown rows + no-click), rows grouped by event: 10 consecutive rows = one slate."""
    import torch
    import torch.nn as nn
    torch.set_num_threads(NT)
    MNL_SEEDS = int(os.environ.get("MNL_SEEDS", 1)); MNL_EP = int(os.environ.get("MNL_EP", 1 if SMOKE else 6))
    MNL_H = int(os.environ.get("MNL_H", 128)); MNL_LR = float(os.environ.get("MNL_LR", 1e-3))
    MNL_BS = int(os.environ.get("MNL_BS", 1024))
    nf = Xtr.shape[1]
    assert Xtr.shape[0] % 10 == 0 and Xte.shape[0] % 10 == 0 and Xte.shape[1] == nf

    def slog(X):
        return (np.sign(X) * np.log1p(np.abs(X))).astype(F32)

    Z = slog(Xtr)
    with np.errstate(all="ignore"):
        mu = np.nan_to_num(np.nanmean(Z, 0)); sd = np.nan_to_num(np.nanstd(Z, 0), nan=1.0) + 1e-6   # training frame only

    def std(Zx):
        Zx = (Zx - mu) / sd; np.nan_to_num(Zx, copy=False, nan=0.0, posinf=5.0, neginf=-5.0)
        return torch.from_numpy(np.clip(Zx, -5, 5).astype(F32)).view(-1, 10, nf)

    Ttr = std(Z); del Z
    Tte = std(slog(Xte))
    Y = ytr.reshape(-1, 10).astype(np.float32)
    tg = np.concatenate([Y, (Y.sum(1, keepdims=True) == 0).astype(np.float32)], 1)
    tg /= tg.sum(1, keepdims=True)          # soft target: a multi-click slate splits its mass
    tgt = torch.from_numpy(tg); nEv = len(tgt); assert Ttr.shape[0] == nEv
    log(f"  MNL: {nEv:,} training slates ({float(Y.sum(1).clip(0, 1).mean()):.4f} with a click, "
        f"{int((Y.sum(1) > 1).sum())} with > 1), {nf} columns")

    def logits(f, g, x):
        return torch.cat([f(x).squeeze(-1), g(torch.cat([x.mean(1), x.max(1).values], 1))], 1)

    outs = []
    for seed in range(MNL_SEEDS):
        torch.manual_seed(seed)
        f = nn.Sequential(nn.Linear(nf, MNL_H), nn.ReLU(), nn.Linear(MNL_H, MNL_H), nn.ReLU(), nn.Linear(MNL_H, 1))
        g = nn.Sequential(nn.Linear(2 * nf, MNL_H), nn.ReLU(), nn.Linear(MNL_H, 1))
        opt = torch.optim.Adam(list(f.parameters()) + list(g.parameters()), lr=MNL_LR)
        for ep in range(MNL_EP):
            perm = torch.randperm(nEv); tot = 0.0
            for b in range(0, nEv, MNL_BS):
                j = perm[b:b + MNL_BS]
                loss = -(tgt[j] * torch.log_softmax(logits(f, g, Ttr[j]), 1)).sum(1).mean()
                opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss.detach()) * len(j)
            log(f"  MNL seed {seed} epoch {ep} train CE {tot / nEv:.4f}")
        with torch.no_grad():
            lp = torch.cat([torch.log_softmax(logits(f, g, Tte[a:a + 65536]), 1)[:, :10]
                            for a in range(0, Tte.shape[0], 65536)]).reshape(-1).numpy().astype(np.float64)
        assert lp.shape == (Xte.shape[0],) and np.isfinite(lp).all()
        outs.append(rk(lp))
    return np.mean(outs, 0)


def pool_report(Rte, yte, S):
    """Extra lines on the 479,090 pool rows (subset of Rva): AUC, within-AUC, within Spearman vs the r6_rg blend / rglgb."""
    from sklearn.metrics import roc_auc_score
    PZ = np.load(os.environ["POOL"]); ri = PZ["va_rowidx"].astype(np.int64)
    W0 = {'tsfx24g': 1, 'mnlx_lsf_k24_seed0': 4, 'mnlx_tsf_k16_seed0': 5, 'mnlx_tsf_k20_seed0': 3,
          'mnlx_warm_k12_seed0': 2, 'tsfxw14g': 1, 'tsfx20g': 2, 'tsfx16g': 8, 'lsfx24g': 6, 'rglgb': 16}
    blend = rk(sum(W0[n] * rk(PZ[f"va_{n}"]) for n in W0)); rg = PZ["va_rglgb"]
    o = np.argsort(Rte); p = np.minimum(np.searchsorted(Rte[o], ri), len(Rte) - 1)
    ok = Rte[o][p] == ri
    if not ok.all():
        log(f"  pool report skipped: {int((~ok).sum())} pool rows not in Rva"); return
    yp = PZ["y_va"].astype(np.int8); assert np.array_equal(yp, yte[o[p]].astype(np.int8)), "pool labels differ"
    for k, s in S.items():
        v = s[o[p]]
        log(f"  POOL {NAME}{k:2s} AUC {roc_auc_score(yp, v):.5f} within-AUC {within_auc(v, yp):.4f} within Spearman "
            f"vs blend {within_spearman(v, blend):.4f} vs rglgb {within_spearman(v, rg):.4f}")


def xprod_cols(Xtr, Xte, FN):
    """L25 (XPROD=1): for taste columns T (regex XPROD_T) and exposure columns E (regex XPROD_E) already in the frame:
    T*E and T-E after per-column robust standardisation (median / IQR of the TRAINING frame rows only, NaN-safe), each
    with its within-event _dmax and _rk over the row's own 10-row slate; plus raw l1_cosf * xp_ex_nimp (ex_nimp is
    already log1p(count)) and l1_pvar * xp_ex_nimp. Pure functions of the same row's / own slate's columns: no new data,
    leak status = the inputs'. Both frames are whole 10-row events (asserted in run_head)."""
    XT = os.environ.get("XPROD_T", r"^l1_(cosf|dotf|cosf_sm|hmean_cos)$")
    XE = os.environ.get("XPROD_E", r"^(xp_ex_cos|xp_ex1_17|xp_ex_nimp|ui_imp)$")
    ti = [j for j, n in enumerate(FN) if re.search(XT, n)]; ei = [j for j, n in enumerate(FN) if re.search(XE, n)]
    log(f"XPROD: taste {[FN[j] for j in ti]} x exposure {[FN[j] for j in ei]} (XPROD_T {XT!r}, XPROD_E {XE!r})")
    assert ti and ei, "XPROD: no taste or no exposure column matched (check names in the frame line)"
    assert Xtr.shape[0] % 10 == 0 and Xte.shape[0] % 10 == 0

    def robust(j):
        with np.errstate(all="ignore"):
            q1, md, q3 = np.nanpercentile(Xtr[:, j].astype(np.float64), [25, 50, 75])
        iqr = q3 - q1 if np.isfinite(q3 - q1) and q3 - q1 > 1e-9 else 1.0
        md = md if np.isfinite(md) else 0.0
        return [((X[:, j].astype(np.float64) - md) / iqr) for X in (Xtr, Xte)]

    def slate(v):
        from scipy.stats import rankdata
        M = v.reshape(-1, 10)
        with np.errstate(all="ignore"):
            dmax = (M - np.fmax.reduce(M, axis=1, keepdims=True)).ravel()
        return [v, dmax, (rankdata(M, axis=1) / 10).ravel()]

    Z = {j: robust(j) for j in ti + ei}
    out_tr, out_te, names = [], [], []
    for a in ti:
        for b in ei:
            for op, f in (("mul", np.multiply), ("sub", np.subtract)):
                base = f"xx_{FN[a]}_{op}_{FN[b]}"
                for s, (vtr, vte) in zip(("", "_dmax", "_rk"),
                                         zip(slate(f(Z[a][0], Z[b][0])), slate(f(Z[a][1], Z[b][1])))):
                    out_tr.append(vtr.astype(F32)); out_te.append(vte.astype(F32)); names.append(base + s)
    for t, e in (("l1_cosf", "xp_ex_nimp"), ("l1_pvar", "xp_ex_nimp")):
        if t in FN and e in FN:
            a, b = FN.index(t), FN.index(e)
            out_tr.append((Xtr[:, a] * Xtr[:, b]).astype(F32)); out_te.append((Xte[:, a] * Xte[:, b]).astype(F32))
            names.append(f"xx_{t}_raw_{e}")
    del Z
    Ptr = np.column_stack(out_tr); del out_tr
    Pte = np.column_stack(out_te); del out_te
    log(f"XPROD: {len(names)} columns, non-finite train cells {int((~np.isfinite(Ptr)).sum())}")
    return Ptr, Pte, names


def run_head():
    global EXPO_NAMES
    from scipy.stats import norm
    from sklearn.metrics import roc_auc_score
    T = np.load(f"{D}/train.npz")
    r_ev, e_ts, r_click = T["r_ev"], T["e_ts"], T["r_click"]
    Xtr_c = np.load(f"{CACHE}/{PRE}Xtr.npy", mmap_mode="r"); ytr = np.load(f"{CACHE}/{PRE}ytr.npy")
    Rtr = np.load(f"{CACHE}/{PRE}Rtr.npy").astype(np.int64)
    if HMODE == "val":
        Xte_c = np.load(f"{CACHE}/{PRE}Xva.npy", mmap_mode="r"); Rte = np.load(f"{CACHE}/{PRE}Rva.npy").astype(np.int64)
        yte = np.load(f"{CACHE}/{PRE}yva.npy").astype(np.int8); cols = open(f"{CACHE}/{PRE}cols.txt").read().split()
        assert np.array_equal(yte, r_click[Rte].astype(np.int8)), "cache yva != train labels of Rva"
        ev_te = r_ev[Rte]
        assert (e_ts[ev_te] >= C4).all()
    else:
        Xte_c = np.load(f"{CACHE}/final_Xev.npy", mmap_mode="r"); Rte = np.load(f"{CACHE}/final_Rev.npy").astype(np.int64)
        yte = None; cols = open(f"{CACHE}/final_cols.txt").read().split()
        ev_te = np.load(f"{D}/eval.npz")["r_ev"][Rte]
        assert len(Rte) == NEV_ROWS and len(np.unique(Rte)) == NEV_ROWS
    assert len(cols) == Xtr_c.shape[1] == Xte_c.shape[1] and len(Xte_c) == len(Rte) and len(ytr) == len(Rtr) == len(Xtr_c)
    assert np.array_equal(ytr.astype(np.int8), r_click[Rtr].astype(np.int8)), "cache ytr != train labels of Rtr"
    et = r_ev[Rtr].reshape(-1, 10); assert (et == et[:, :1]).all(), "cache training rows are not 10-row events"
    et = ev_te.reshape(-1, 10); assert (et == et[:, :1]).all(), "cache test rows are not 10-row events"
    blk = cache_blocks(e_ts[r_ev[Rtr]])
    late = np.array([int(((e_ts[r_ev[Rtr[blk == d]]] >= T0 + (d + 1) * DAY)).sum() // 10) for d in range(1, NTR_DAYS + 1)])
    log(f"{HMODE} {NAME}: train rows {len(Rtr):,} in blocks {[(d, int((blk == d).sum())) for d in range(1, NTR_DAYS + 1)]}, "
        f"later-first events per block {late.tolist()}; test rows {len(Rte):,}")
    # ---- lineage block
    Ltr, Lte, lnames = join_lineage(blk, Rtr, Rte)
    log(f"lineage block {LIN}: {len(lnames)} columns {lnames[:8]}...")
    # ---- exposure block: cache columns by regex + production expo (Q11 + Q23), row-aligned with Rtr / Rte
    NOEXPO = int(os.environ.get("NOEXPO", 0))
    XCOLS = os.environ.get("XCOLS", r"^(ex_|ui_imp|u_exp_|i_imp$|u_imp$|u_since_last_imp)")
    xi = [] if NOEXPO else [j for j, c in enumerate(cols) if re.search(XCOLS, c)]
    xnames = [cols[j] for j in xi]
    log(f"cache exposure columns (XCOLS {XCOLS!r}): {xnames}")
    Ctr, Cte = take_cols(Xtr_c, xi), take_cols(Xte_c, xi)
    del Xtr_c, Xte_c
    if NOEXPO:
        Etr, Ete, enames = np.zeros((len(Rtr), 0), F32), np.zeros((len(Rte), 0), F32), []
    else:
        z = np.load(os.environ["EXPO"])
        Etr, Ete, enames = z["Ftr"].astype(F32), z["Ate"].astype(F32), [str(x) for x in z["names"]]
        assert Etr.shape == (len(Rtr), len(enames)) and Ete.shape == (len(Rte), len(enames)), \
            f"expo block {Etr.shape}/{Ete.shape} does not match the cache rows ({len(Rtr)}, {len(Rte)})"
        enames = ["xp_" + n for n in enames]
        log(f"production exposure block {os.environ['EXPO']}: {len(enames)} columns, non-finite train cells "
            f"{int((~np.isfinite(Etr)).sum())}")
    XE = os.environ.get("EXPO_EXTRA", "")      # L28: extra expo columns (mg_l28_expoB.py), keyed by the same cache rows
    if XE:
        assert not NOEXPO, "EXPO_EXTRA with NOEXPO=1"
        z = np.load(XE)
        assert str(z["mode"]) == HMODE, f"EXPO_EXTRA {XE} is a {z['mode']} file, head is {HMODE}"
        assert np.array_equal(z["Rtr"], Rtr) and np.array_equal(z["Rte"], Rte), f"EXPO_EXTRA {XE} rows != cache rows"
        xn = ["xp_" + str(x) for x in z["names"]]
        Etr = np.hstack([Etr, z["Ftr"].astype(F32)]); Ete = np.hstack([Ete, z["Ate"].astype(F32)]); enames = enames + xn
        EXTRA_NAMES[:] = xn
        log(f"extra exposure block {XE}: {len(xn)} columns {xn}")
    EXPO_NAMES = set(xnames) | set(enames)
    FN = lnames + xnames + enames
    assert len(set(FN)) == len(FN), "duplicate feature names"
    Xtr = np.hstack([Ltr, Ctr, Etr]); Xte = np.hstack([Lte, Cte, Ete]); del Ltr, Ctr, Etr, Lte, Cte, Ete
    assert Xtr.shape[1] == Xte.shape[1] == len(FN) and Xtr.shape[1] > 0
    ytr = ytr.astype(np.int8); tr = np.arange(len(Rtr))
    if SMOKE and lnames:      # partial column files: train on whole events that have every lineage column
        okr = ~np.isnan(Xtr[:, :len(lnames)]).any(1); oke = np.repeat(okr.reshape(-1, 10).all(1), 10)
        tr = np.flatnonzero(oke); log(f"SMOKE: {len(tr):,} training rows with lineage columns")
        assert len(tr) > 0
    Xtr, ytr = Xtr[tr], ytr[tr]
    nxx = 0
    if int(os.environ.get("XPROD", 0)):        # L25: explicit taste x exposure columns from columns already in the row
        Ptr, Pte, pnames = xprod_cols(Xtr, Xte, FN)
        nxx = len(pnames); FN = FN + pnames; EXPO_NAMES |= set(pnames)
        assert len(set(FN)) == len(FN), "duplicate feature names after XPROD"
        Xtr = np.hstack([Xtr, Ptr]); Xte = np.hstack([Xte, Pte]); del Ptr, Pte
    log(f"frame: {len(ytr):,} rows ctr {ytr.mean():.4f}, {len(FN)} columns "
        f"({len(lnames)} lineage + {len(xnames)} cache exposure + {len(enames)} expo + {nxx} XPROD)")
    NR = int(os.environ.get("NR", 20 if SMOKE else 900))
    if HMODE == "final":
        NR = int(os.environ.get("NR_FINAL", NR))
    S = {"x": lgb_bag(Xtr, ytr, Xte, FN, yte, NR)}
    if int(os.environ.get("MNL", 1)):
        S["m"] = mnl_head(Xtr, ytr, Xte)
        pr = lambda v: norm.ppf(rk(v) * len(v) / (len(v) + 1))
        S["xm"] = rk(pr(S["x"]) + pr(S["m"]))
    sm = "_smoke" if SMOKE else ""
    os.makedirs(OUT, exist_ok=True)
    if HMODE == "val":
        for k, s in S.items():
            np.save(f"{OUT}/{NAME}{k}{sm}_va.npy", s)
            log(f"VAL {NAME}{k}: AUC {roc_auc_score(yte, s):.5f} within-AUC {within_auc(s, yte):.4f}"
                + (" (SMOKE: not gateable)" if SMOKE else ""))
        np.save(f"{OUT}/{NAME}{sm}_Rva.npy", Rte)
        if "m" in S:
            log(f"  within Spearman GBDT vs MNL {within_spearman(S['x'], S['m']):.4f}")
        if os.environ.get("POOL") and not SMOKE:
            try:
                pool_report(Rte, yte, S)
            except Exception as ex:      # report lines only; outputs are already written
                log(f"  pool report failed: {ex!r}")
        log(f"wrote {OUT}/{NAME}{{{','.join(S)}}}{sm}_va.npy + {OUT}/{NAME}{sm}_Rva.npy (train-row indices)")
        if not SMOKE:
            open(f"{OUT}/{NAME}_VAL_DONE", "w").close()
    else:
        os.makedirs(f"{OUT}/l1", exist_ok=True)
        for k, s in S.items():
            assert len(s) == NEV_ROWS and np.isfinite(s).all()
            np.save(f"{OUT}/l1/{NAME}{k}{sm}_ev.npy", s)
        np.save(f"{OUT}/{NAME}{sm}_Rev.npy", Rte)
        log(f"wrote {OUT}/l1/{NAME}{{{','.join(S)}}}{sm}_ev.npy + {OUT}/{NAME}{sm}_Rev.npy (eval.npz row indices)")
        if not SMOKE:
            open(f"{OUT}/{NAME}_FINAL_DONE", "w").close()


if STEP == "cols":
    run_cols()
else:
    NT = int(os.environ.get("NT", 16)); OUT = os.environ.get("OUT", "box/work/l15"); NAME = os.environ["NAME"]
    run_head()
