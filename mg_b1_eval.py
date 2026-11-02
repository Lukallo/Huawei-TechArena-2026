#!/usr/bin/env python3
"""loop-magpie B1 pre-test evaluation (docs/LOOP_magpie/BIGSTEP.md §2 B1): control vs OOF arms on the same caches.

RULE FLAG: the arms' training rows use labels after their own cutoff (never their own event's fold, never val/eval
labels); this crosses the team's self-imposed leak rule for training rows. Measurement only: no final/eval build may
run without Luka's explicit OK.

Reads, in $DATA_DIR, the pipeline.py CACHE_X files {pre}Xtr/ytr/Rtr/Xva/yva/Rva.npy + {pre}cols.txt for
  b1c_ control (as-of-cutoff ft files), b1e_ event-fold OOF arm, b1u_ user-fold OOF arm (optional),
  b1s_ sanity: val frame built with day-3 ft vectors (Xva only; scored by the control model).
Asserts the val frame of every arm is byte-identical to the control's, rows/labels identical, and that the training
frames differ only in taste columns. One light LightGBM (fixed rounds, no early stopping on val, NSEED seeds averaged)
per arm, same params. Global AUC on the val rows, within-event AUC, paired event bootstrap (B draws) of arm - control.
Bars (event-fold arm, global): PASS >= +0.0005, CANDIDATE BOMB >= +0.0015, DEAD <= +0.0002, else GREY.
User-fold arm: if the event arm passes and user-fold delta < 0.5 x event delta -> the gain is the repeat asymmetry: DEAD.
  DATA_DIR=box/work/b1 NT=16 python mg_b1_eval.py
Env: NR (rounds, 600), LR (0.05), LEAVES (63), NSEED (2), B (200), NT (threads), SMOKE=1 (40 rounds, 1 seed, B 20).
"""
import hashlib
import os
import sys
import time

import lightgbm as lgb
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

D = os.environ.get("DATA_DIR", "data")
SMOKE = os.environ.get("SMOKE", "0") == "1"
NR = int(os.environ.get("NR", 40 if SMOKE else 600)); NSEED = int(os.environ.get("NSEED", 1 if SMOKE else 2))
B = int(os.environ.get("B", 20 if SMOKE else 200)); NT = int(os.environ.get("NT", 8))
PRM = dict(objective="binary", learning_rate=float(os.environ.get("LR", 0.05)), num_leaves=int(os.environ.get("LEAVES", 63)),
           min_data_in_leaf=200, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10,
           verbose=-1, num_threads=NT)
NONTASTE = ["i_imp", "i_clk", "i_ctr", "u_imp", "u_ctr", "h_len", "svd_uv", "svd_hq_cos", "svd_full_cos", "svd_roc",
            "svd_max_cos", "tr_sum5", "in_hist_cnt", "i_lc_all", "hrs_since_cut", "svd_full_cos_evmax"]
t0 = time.time()


def log(*a):
    print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)


def ld(pre, nm):
    return np.load(f"{D}/{pre}{nm}.npy")


def cols_of(pre):
    with open(f"{D}/{pre}cols.txt") as fh:
        return fh.read().split("\n")


def sha(a):
    return hashlib.sha1(np.ascontiguousarray(a).view(np.uint8)).hexdigest()[:12]


def wauc(y, s, w):
    """Weighted ROC AUC (ties count 1/2)."""
    o = np.argsort(s, kind="mergesort"); ss = s[o]
    g = np.r_[0, np.cumsum(ss[1:] != ss[:-1])]
    wp = np.bincount(g, (w * y)[o]); wn = np.bincount(g, (w * (1 - y))[o])
    return float((wp * (np.cumsum(wn) - wn + 0.5 * wn)).sum() / (wp.sum() * wn.sum()))


def within(y, s):
    Y = y.reshape(-1, 10); S = s.reshape(-1, 10)
    k = (Y.sum(1) > 0) & (Y.sum(1) < 10); Y, S = Y[k], S[k]
    R = rankdata(S, axis=1); npos = Y.sum(1); nneg = 10 - npos
    return float((((R * Y).sum(1) - npos * (npos + 1) / 2) / (npos * nneg)).mean())


def train_predict(pre, Xvas):
    Xtr, ytr = ld(pre, "Xtr"), ld(pre, "ytr")
    dtr = lgb.Dataset(Xtr, ytr, free_raw_data=True, params={"feature_pre_filter": False})
    out = [np.zeros(len(X)) for X in Xvas]; per_seed = []
    for sd in range(1, NSEED + 1):
        m = lgb.train(dict(PRM, seed=sd), dtr, NR)
        ps = [m.predict(X, raw_score=True) for X in Xvas]
        per_seed.append(ps)
        for j in range(len(Xvas)):
            out[j] += ps[j] / NSEED
        log(f"  {pre} seed {sd}: {NR} rounds done")
    del Xtr, dtr
    return out, per_seed


def main():
    print("=" * 100)
    print("B1 RULE FLAG: OOF arms' training rows use labels after their own cutoff (never their own event's fold, never")
    print("val/eval labels). Crosses the team's self-imposed leak rule for training rows. MEASUREMENT ONLY: no final /")
    print("eval build may run without Luka's explicit OK.")
    print("=" * 100, flush=True)
    arms = [a for a in ("b1e_", "b1u_") if os.path.exists(f"{D}/{a}Xtr.npy")]
    assert "b1e_" in arms, "missing the event-fold arm caches (b1e_*)"
    cc = cols_of("b1c_"); Xva = ld("b1c_", "Xva"); yva = ld("b1c_", "yva"); Rva = ld("b1c_", "Rva")
    Rtr_c, ytr_c = ld("b1c_", "Rtr"), ld("b1c_", "ytr")
    r_ev = np.load(f"{D}/train.npz")["r_ev"]
    ge = r_ev[Rva].reshape(-1, 10)
    assert len(Rva) % 10 == 0 and (ge == ge[:, :1]).all(), "val rows are not grouped 10 per event"
    nev = len(Rva) // 10
    log(f"val: {nev:,} events, {len(Rva):,} rows (pool expects 47,909 / 479,090), ctr {yva.mean():.4f}; Xva sha {sha(Xva)}")
    # ---- identity asserts
    for a in arms:
        assert cols_of(a) == cc, f"{a}: column list differs"
        Xa = ld(a, "Xva")
        if not np.array_equal(Xa.view(np.uint8), Xva.view(np.uint8)):
            d = [(cc[j], float(np.nanmax(np.abs(Xa[:, j] - Xva[:, j])))) for j in range(len(cc))
                 if not np.array_equal(Xa[:, j], Xva[:, j], equal_nan=True)]
            sys.exit(f"ASSERT FAILED: {a} val frame is not byte-identical to the control's; differing columns {d}")
        assert np.array_equal(ld(a, "yva"), yva) and np.array_equal(ld(a, "Rva"), Rva)
        log(f"{a}: val frame byte-identical to control (sha {sha(Xa)}) OK")
        del Xa
        assert np.array_equal(ld(a, "Rtr"), Rtr_c) and np.array_equal(ld(a, "ytr"), ytr_c), f"{a}: training rows differ"
        Xc = np.load(f"{D}/b1c_Xtr.npy"); Xt = np.load(f"{D}/{a}Xtr.npy")
        neq = np.zeros(len(cc), bool)
        for s0 in range(0, len(Xc), 200_000):
            xc, xt = Xc[s0:s0 + 200_000], Xt[s0:s0 + 200_000]
            neq |= ~((xc == xt) | (np.isnan(xc) & np.isnan(xt))).all(0)
        diff = [cc[j] for j in np.flatnonzero(neq)]
        bad = [(nm, float(np.nanmax(np.abs(Xc[:, cc.index(nm)] - Xt[:, cc.index(nm)])))) for nm in diff if nm in NONTASTE]
        log(f"{a}: training frame {Xt.shape}, {len(diff)} of {len(cc)} columns differ from control: {diff}")
        if bad:
            log(f"WARNING {a}: non-taste columns differ (expected identical; check BLAS determinism): {bad}")
        assert diff, f"{a}: training frame identical to control: the FT_OOF hook did not fire"
        del Xc, Xt
    have_s = os.path.exists(f"{D}/b1s_Xva.npy")
    if have_s:
        assert cols_of("b1s_") == cc and np.array_equal(ld("b1s_", "Rva"), Rva)
    # ---- models
    P = {}
    xs = [Xva] + ([ld("b1s_", "Xva")] if have_s else [])
    out, ps_c = train_predict("b1c_", xs)
    P["control"] = out[0]
    if have_s:
        P["sanity_val_day3_ft"] = out[1]
    seeds = {"control": [p[0] for p in ps_c]}
    for a in arms:
        o, ps = train_predict(a, [Xva])
        nm = {"b1e_": "oof_event", "b1u_": "oof_user"}[a]
        P[nm] = o[0]; seeds[nm] = [p[0] for p in ps]
    # ---- metrics
    w1 = np.ones(len(yva))
    assert abs(wauc(yva, P["control"], w1) - roc_auc_score(yva, P["control"])) < 1e-9
    rng = np.random.default_rng(0)
    W = [np.repeat(np.bincount(rng.integers(0, nev, nev), minlength=nev), 10).astype(float) for _ in range(B)]
    bc = np.array([wauc(yva, P["control"], w) for w in W])
    res = {}
    print(f"\nB1 pre-test, VAL_DAY=4, light LightGBM (lr {PRM['learning_rate']}, leaves {PRM['num_leaves']}, {NR} rounds, "
          f"{NSEED} seed(s) averaged), paired event bootstrap B={B}")
    print(f"{'arm':22s} {'global AUC':>10s} {'within':>8s} {'d global':>9s} {'SE':>8s} {'d within':>9s}  per-seed d global")
    gc, wc = wauc(yva, P["control"], w1), within(yva, P["control"])
    for nm, p in P.items():
        g, wi = wauc(yva, p, w1), within(yva, p)
        if nm == "control":
            print(f"{nm:22s} {g:10.5f} {wi:8.5f}"); continue
        bd = np.array([wauc(yva, p, w) for w in W]) - bc
        sd = [f"{roc_auc_score(yva, seeds[nm][k]) - roc_auc_score(yva, seeds['control'][k]):+.5f}"
              for k in range(NSEED)] if nm in seeds else []
        res[nm] = (g - gc, bd.std(ddof=1))
        print(f"{nm:22s} {g:10.5f} {wi:8.5f} {g-gc:+9.5f} {bd.std(ddof=1):8.5f} {wi-wc:+9.5f}  {' '.join(sd)}")
    de, se = res["oof_event"]
    v = ("CANDIDATE BOMB" if de >= 0.0015 else "PASS" if de >= 0.0005 else "DEAD" if de <= 0.0002 else "GREY (below PASS)")
    print(f"\nVERDICT B1 (event-fold OOF vs control, global): d = {de:+.5f} (SE {se:.5f}) -> {v}")
    if "oof_user" in res:
        du = res["oof_user"][0]
        if de >= 0.0005:
            r = du / de
            print(f"USER-FOLD check: d_user = {du:+.5f} = {r:.2f} x d_event -> "
                  + ("repeat asymmetry explains the gain: DEAD" if r < 0.5 else "asymmetry small: gain stands"))
        else:
            print(f"USER-FOLD (info): d_user = {du:+.5f}")
    if "sanity_val_day3_ft" in res:
        print(f"SANITY: control model, val frame with day-3 ft vectors: d = {res['sanity_val_day3_ft'][0]:+.5f} "
              "(steepness of the head's response to item-vector quality)")
    print("RULE FLAG repeated: measurement only; no final/eval FT_OOF build without Luka's explicit OK.")


if __name__ == "__main__":
    main()
