#!/usr/bin/env python3
"""L24: cross-fitted JOINT head over the team pool, gated honestly inside the house folds.

Run from the BOX repo root (reads adx/pool_rg/, box/kept.json or box_pool.npz, data/{train,eval}.npz like box/gate.py):

  python tools/loop/mg_l24_joint.py --vdir <K24 val cache dir> [--vpre v_] --fdir <K24 final cache dir>
         --expo-val <expo_val.npz> --expo-final <expo_final.npz>
         --l1-val <mg_head_l1_val_c4.npz> --l1-final <mg_head_l1_final_c7.npz>
         [--box-pool box_pool.npz | --kept box/kept.json] [--a1 VA[@ROWS]] [--mnl] [--reps 4] [--jobs 8 --threads 6]
         [--final] [--smoke] [--out-dir box/work/l24]

Rows = the r6_rg pool's val rows (pool_r6_rg.npz va_rowidx, 47,909 events x 10). Features per row:
  family block : for each r6_rg pool family (10) and each box kept family (kept.json, or box_pool.npz va_/ev_ columns):
                 probit of its rank WITHIN THE SET (val rows / eval rows), its event mean and within-event centred value;
                 the same three for the fixed-weight pool + kept rank blend; f_sd = per-row SD of the family probits.
  exposure     : the K24 cache's exposure columns (regex --xcols, as mg_head.py XCOLS) + the production exposure block
                 (expo_{val,final}.npz "Ate", row-aligned with the cache's Rva / final_Rev, names prefixed xp_).
  L1           : JOB-magpie-15's L1 column files (mg_head_l1_val_c4.npz rows = Rva train-row indices,
                 mg_head_l1_final_c7.npz rows = final_Rev eval.npz row indices), minus --ldrop.
  Every block is joined by row index (train-row index for val, eval.npz row index for eval) with an asserted complete join.
Model (fixed, chosen before any run: no hyperparameter, column or arm choice uses any held-out label):
  x  = LightGBM binary, 31 leaves, min_data 500, lr 0.03, 300 rounds, feature_fraction 0.7, 2 seeds (rank average);
  m  = (--mnl) the 11-way slate MNL of mg_head.py (copied: mg_head runs at import), 3 epochs;
  xm = probit-rank average of x and m.
Honest gate (house folds: rng default_rng(seed), event halves drawn sequentially, so reps 0-1 = box/gate.py's 2x2 folds;
--reps adds more): for each (rep, half) the stacker is fitted ONLY on the train half's events. Its train-half values for
the Caruana refit come from an inner 2-fold cross-fit inside the train half (model fitted on inner half A scores inner
half B and vice versa); its test-half values come from the model fitted on the whole train half. Caruana (48 steps, as
box/gate.py) is refit on the train half for base (pool + kept) and base + candidate, both scored on the test half.
Asserted in every fit: no scored event id is in the fitting set of the model that scores it.
Reported: per-fold delta vs base, mean, folds > 0, SE over reps, candidate steps/48; house 2x2 (reps 0-1) separately;
W0 artefact = the fixed-weight r6_rg rank blend (and the pool + kept fixed blend) as a candidate in the same folds
(their weights were fitted on full val by their owners); net = candidate - W0 per fold. Fixed-weight line: the stacker
cross-fitted over the 4 hash folds of box/gate.py ((ev * 2654435761 % 2^32) % 4), gate.py's fixed-w fold deltas
(clean for fixed w only). Optional --a1: the same house gate with A1's columns added to the base.
--final: the stacker trained on ALL pool val rows (val labels are legitimate training labels for the 27 Jan eval rows)
applied to the eval-side inputs (pool ev_<fam>, kept families' ev files, final cache exposure columns, expo_final, L1 c7
columns), written as <out-dir>/l1/l24{arm}_ev.npy + l24_Rev.npy (eval.npz row indices, pool ev_rowid order) and
--csv (the stacker alone) + --csv-blend (pool + kept + stacker with the train-half Caruana weights averaged over the
house folds), rowid order of adx/pool_rg/submission_r6_rg.csv, values rank/(n+1) in (0,1).
Val files (always): <out-dir>/l24{arm}_va.npy = the hash-fold cross-fitted stacker (pool va_rowidx order) + l24_Rva.npy.
They are NOT valid input for a plain `box/gate.py gate` (a hash-fold stacker leaks across house halves); quote the L24
house numbers for any keep. Nothing here writes box/kept.json or box/gate_log.tsv.
CPU-parallel: one fork-pool task per house fold / hash fold (LightGBM --threads each). --smoke: first --smoke-ev pool
events, 1 rep, 50 rounds, 1 seed, 16 Caruana steps, MNL 1 epoch (if --mnl), outputs suffixed _smoke.
Leak: inputs are the families' val/eval scores (each family leak-checked by its own job), the exposure block (impressions
before each row's cutoff + own slate) and L1 c4/c7 columns (fits with e_ts < cutoff); val labels enter only fits whose
scored events are disjoint from their training events (asserted); no eval labels are read.
"""
import os

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import json
import math
import multiprocessing as mp
import re
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

ap = argparse.ArgumentParser()
ap.add_argument("--pool", default="adx/pool_rg/pool_r6_rg.npz")
ap.add_argument("--pool-json", help="default: --pool with .json")
ap.add_argument("--ref-csv", default="adx/pool_rg/submission_r6_rg.csv")
ap.add_argument("--kept", default="box/kept.json")
ap.add_argument("--box-pool", help="box_pool.npz (export_pool.py format) instead of --kept; weights from box_pool.json")
ap.add_argument("--no-kept", action="store_true")
ap.add_argument("--train", default="data/train.npz")
ap.add_argument("--eval", default="data/eval.npz")
ap.add_argument("--vdir", help="K24 val cache dir ({vpre}Rva.npy, {vpre}Xva.npy, {vpre}cols.txt)")
ap.add_argument("--vpre", default="v_")
ap.add_argument("--fdir", help="K24 final cache dir (final_Rev.npy, final_Xev.npy, final_cols.txt); needed for --final")
ap.add_argument("--expo-val"); ap.add_argument("--expo-final")
ap.add_argument("--l1-val"); ap.add_argument("--l1-final")
ap.add_argument("--xcols", default=r"^(ex_|ui_imp|u_exp_|i_imp$|u_imp$|u_since_last_imp)")
ap.add_argument("--ldrop", default=r"^l1_(e_tb|e_dt|u_clk|u_skip)$")
ap.add_argument("--no-expo", action="store_true", help="control: no exposure columns")
ap.add_argument("--no-l1", action="store_true", help="control: no L1 columns")
ap.add_argument("--a1", action="append", default=[], help="extra BASE columns VA[@ROWS] (e.g. fm_exporesid_va.npy); "
                "2-D files give one column each; without @ROWS the file must be in pool va_rowidx order")
ap.add_argument("--reps", type=int, default=4)
ap.add_argument("--steps", type=int, default=48)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--rounds", type=int, default=300)
ap.add_argument("--leaves", type=int, default=31)
ap.add_argument("--min-data", type=int, default=500)
ap.add_argument("--lr", type=float, default=0.03)
ap.add_argument("--ff", type=float, default=0.7)
ap.add_argument("--seeds", type=int, default=2)
ap.add_argument("--mnl", action="store_true")
ap.add_argument("--mnl-ep", type=int, default=3)
ap.add_argument("--mnl-h", type=int, default=128)
ap.add_argument("--weights", default="1,2,4,8", help="fixed weights for the hash-fold line")
ap.add_argument("--jobs", type=int, default=8)
ap.add_argument("--threads", type=int, help="threads per fold task (default cpu_count // jobs)")
ap.add_argument("--final", action="store_true")
ap.add_argument("--final-threads", type=int, default=os.cpu_count() or 1)
ap.add_argument("--out-dir", default="box/work/l24")
ap.add_argument("--name", default="l24")
ap.add_argument("--csv", default="box_l24_joint.csv")
ap.add_argument("--csv-blend", default="box_l24_blend.csv")
ap.add_argument("--csv-arm", help="arm for the CSVs (default xm with --mnl, else x)")
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--smoke-ev", type=int, default=3000)
A = ap.parse_args()
if A.smoke:
    A.reps, A.rounds, A.seeds, A.steps, A.mnl_ep = 1, 50, 1, 16, 1
SM = "_smoke" if A.smoke else ""
NT = A.threads or max(1, (os.cpu_count() or 1) // max(1, A.jobs))
ARMS = ["x"] + (["m", "xm"] if A.mnl else [])
CSV_ARM = A.csv_arm or ("xm" if A.mnl else "x")
assert CSV_ARM in ARMS, f"--csv-arm {CSV_ARM} not in {ARMS}"
if not A.no_expo:
    assert A.vdir and A.expo_val, "--vdir and --expo-val are required (or --no-expo)"
if not A.no_l1:
    assert A.l1_val, "--l1-val is required (or --no-l1)"
if A.final:
    assert A.no_expo or (A.fdir and A.expo_final), "--final needs --fdir and --expo-final"
    assert A.no_l1 or A.l1_final, "--final needs --l1-final"
DAY, T0 = 86400, 1737331200
C4, C7 = T0 + 4 * DAY, T0 + 7 * DAY
F32 = np.float32
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def rk(v):
    return rankdata(v) / len(v)


def pr(v):
    return norm.ppf(rankdata(v) / (len(v) + 1))


def auc(s, yb):
    yb = np.asarray(yb, bool); n1 = int(yb.sum()); n0 = len(yb) - n1
    return float((rankdata(s)[yb].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def grouped(code):
    """Permutation that groups rows by event (10 consecutive rows per event), asserted."""
    o = np.argsort(code, kind="stable"); c = code[o].reshape(-1, 10)
    assert (c == c[:, :1]).all(), "rows are not whole 10-row events"
    return o


def within_spearman(a, b, o):
    Ar = rankdata(a[o].reshape(-1, 10), axis=1); Br = rankdata(b[o].reshape(-1, 10), axis=1)
    Ar -= Ar.mean(1, keepdims=True); Br -= Br.mean(1, keepdims=True)
    den = np.sqrt((Ar * Ar).sum(1) * (Br * Br).sum(1)); ok = den > 0
    return float(((Ar * Br).sum(1)[ok] / den[ok]).mean())


def within_auc(s, yy):
    S = s.reshape(-1, 10); Y_ = yy.reshape(-1, 10).astype(float); has = Y_.sum(1) == 1
    S, Y_ = S[has], Y_[has]; pos = (S * Y_).sum(1, keepdims=True)
    return float(((S < pos).sum(1) + 0.5 * ((S == pos).sum(1) - 1)).mean() / 9)


def locate(R, keys, what):
    R = np.asarray(R, np.int64); keys = np.asarray(keys, np.int64)
    assert len(np.unique(R)) == len(R), f"{what}: duplicate row indices"
    o = np.argsort(R); p = np.minimum(np.searchsorted(R[o], keys), len(R) - 1)
    ok = R[o][p] == keys
    if not ok.all():
        raise SystemExit(f"{what}: {int((~ok).sum())} of {len(keys):,} rows not found (row alignment)")
    return o[p]


def ev_mean(x, code):
    n = int(code.max()) + 1
    return (np.bincount(code, x, n) / np.bincount(code, None, n))[code]


def se_rep(D):
    m = np.asarray(D, float).mean(1)
    return float(m.std(ddof=1) / math.sqrt(len(m))) if len(m) > 1 else float("nan")


# ====================================================================== pool, labels, events, families
Z = np.load(A.pool)
W = json.load(open(A.pool_json or re.sub(r"\.npz$", ".json", A.pool)))["weights"]
Y = Z["y_va"].astype(bool); vri = Z["va_rowidx"].astype(np.int64); erid = Z["ev_rowid"]
T = np.load(A.train)
assert np.array_equal(Y, T["r_click"][vri].astype(bool)), "pool y_va != train labels of va_rowidx"
ev_va = T["r_ev"][vri].astype(np.int64)
assert len(Y) % 10 == 0 and (ev_va.reshape(-1, 10) == ev_va.reshape(-1, 10)[:, :1]).all(), "pool val rows not in events of 10"
assert (T["e_ts"][ev_va] >= C4).all(), "a pool val row lies before the val cutoff"
EV = np.load(A.eval)
e_rowid = EV["r_rowid"]
eidx = pd.Index(e_rowid).get_indexer(erid)
assert (eidx >= 0).all() and len(np.unique(eidx)) == len(eidx), "pool ev_rowid not found / not unique in eval.npz"
ev_ev = EV["r_ev"][eidx].astype(np.int64)
code_va = np.unique(ev_va, return_inverse=True)[1]; code_ev = np.unique(ev_ev, return_inverse=True)[1]
o_ev = grouped(code_ev)                         # eval rows: event-grouping permutation (val rows are contiguous, asserted)


def load_va(path, rows):
    v = np.load(path).ravel(); r = np.load(rows).ravel()
    assert len(v) == len(r), f"{path}: {len(v)} scores vs {len(r)} rows in {rows}"
    v = v[locate(r, vri, f"{path} vs pool val rows")].astype(np.float64)
    assert np.isfinite(v).all() and np.ptp(v) > 0, f"{path}: non-finite or constant"
    return v


def load_ev(paths, rows):
    rid = e_rowid[np.load(rows).ravel()]
    out = []
    for p in paths.split(","):
        v = np.load(p).ravel(); assert len(v) == len(rid), f"{p}: {len(v)} scores vs {len(rid)} eval rows"
        s = pd.Series(v, index=rid).reindex(erid).values
        assert np.isfinite(s).all(), f"{p}: misses pool eval rows / non-finite"
        out.append(rk(s))
    return np.mean(out, 0)


FAM = {k: dict(w=float(w), va=Z[f"va_{k}"].astype(np.float64), ev=None, src="pool") for k, w in W.items()}
if A.box_pool and not A.no_kept:
    BP = np.load(A.box_pool); meta = json.load(open(re.sub(r"\.npz$", ".json", A.box_pool)))
    assert np.array_equal(BP["va_rowidx"], vri) and np.array_equal(BP["ev_rowid"], erid), "box_pool rows != pool rows"
    assert np.array_equal(BP["y_va"].astype(bool), Y), "box_pool y_va != pool y_va"
    for nm, m in meta["families"].items():
        assert nm not in FAM, f"{nm} twice"
        FAM[nm] = dict(w=float(m["weight_on_r6_rg"]), va=BP[f"va_{nm}"].astype(np.float64), ev=None, src="box_pool")
elif not A.no_kept and os.path.exists(A.kept):
    for f in json.load(open(A.kept)):
        assert f["name"] not in FAM, f"{f['name']} twice"
        FAM[f["name"]] = dict(w=float(f["w"]), va=load_va(f["val"], f["val_rows"]), ev=None, src="kept", spec=f)
FNAMES = list(FAM)
for k in FNAMES:
    assert len(FAM[k]["va"]) == len(Y) and np.isfinite(FAM[k]["va"]).all(), f"family {k}: bad val column"
WSUM = sum(FAM[k]["w"] for k in FNAMES)
BASE = np.column_stack([rk(FAM[k]["va"]) for k in FNAMES]).astype(F32)          # Caruana columns, as box/gate.py
FIXED = BASE.astype(np.float64) @ np.array([FAM[k]["w"] for k in FNAMES]) / WSUM
POOLW = [k for k in FNAMES if FAM[k]["src"] == "pool"]
W0COL = rk(sum(FAM[k]["w"] * rk(FAM[k]["va"]) for k in POOLW))                  # fixed r6_rg blend (W0 artefact)
W0KCOL = rk(FIXED)                                                                # fixed pool + kept blend
A1 = []
for sp in A.a1:
    va, rows = (sp.split("@", 1) + [None])[:2]
    v = np.load(va)
    v = v.reshape(len(v), -1) if v.ndim > 1 else v[:, None]
    if rows:
        r = np.load(rows).ravel(); assert len(r) == len(v), f"{va}: rows mismatch"
        v = v[locate(r, vri, f"{va} vs pool val rows")]
    assert len(v) == len(Y) and np.isfinite(v).all(), f"{va}: {len(v)} rows / non-finite (need pool order or @ROWS)"
    A1 += [rk(v[:, j]) for j in range(v.shape[1])]
A1 = np.column_stack(A1).astype(F32) if A1 else None
log(f"families: {[(k, FAM[k]['w'], FAM[k]['src']) for k in FNAMES]}; fixed pool+kept val {auc(FIXED, Y):.5f}, "
    f"r6_rg fixed {auc(W0COL, Y):.5f}; {len(Y):,} rows / {len(Y) // 10:,} events" + (f"; A1 base columns {A1.shape[1]}" if A1 is not None else ""))


# ====================================================================== feature blocks
def fam_block(S, code):
    """S: name -> raw scores on one side (val or eval rows). Probit of the rank within that side's set."""
    P = {k: pr(S[k]) for k in FNAMES}
    P["blend"] = pr(sum(FAM[k]["w"] * rk(S[k]) for k in FNAMES) / WSUM)
    cols, names = [], []
    for k, p in P.items():
        m = ev_mean(p, code); cols += [p, m, p - m]; names += [f"f_{k}", f"fm_{k}", f"fc_{k}"]
    cols.append(np.column_stack([P[k] for k in FNAMES]).std(1)); names.append("f_sd")
    return np.column_stack(cols).astype(F32), names


def side_block(mode, keys):
    """Exposure + L1 columns for the rows `keys` (val: train-row indices; final: eval.npz row indices)."""
    blocks, names = [], []
    if not A.no_expo:
        if mode == "val":
            d, pre, ep = A.vdir, A.vpre, A.expo_val
            R = np.load(f"{d}/{pre}Rva.npy"); Xm = np.load(f"{d}/{pre}Xva.npy", mmap_mode="r")
            cols = open(f"{d}/{pre}cols.txt").read().split()
        else:
            d, ep = A.fdir, A.expo_final
            R = np.load(f"{d}/final_Rev.npy"); Xm = np.load(f"{d}/final_Xev.npy", mmap_mode="r")
            cols = open(f"{d}/final_cols.txt").read().split()
        assert len(cols) == Xm.shape[1] and len(Xm) == len(R), f"{mode} cache: cols / rows mismatch"
        pos = locate(R, keys, f"{mode} cache rows")
        xi = [j for j, c in enumerate(cols) if re.search(A.xcols, c)]
        assert xi, f"no cache column matches --xcols in {mode}"
        C = np.empty((len(pos), len(xi)), F32)
        for s in range(0, len(pos), 200000):
            C[s:s + 200000] = np.asarray(Xm[pos[s:s + 200000]])[:, xi]
        z = np.load(ep); Ate = z["Ate"]; en = [str(x) for x in z["names"]]
        assert Ate.shape == (len(R), len(en)), f"{ep}: Ate {Ate.shape} not row-aligned with the {mode} cache ({len(R)})"
        blocks += [C, Ate[pos].astype(F32)]; names += [cols[j] for j in xi] + ["xp_" + n for n in en]
        log(f"  {mode} exposure: {len(xi)} cache columns {[cols[j] for j in xi]} + {len(en)} expo columns from {ep}")
    if not A.no_l1:
        path, day = (A.l1_val, 4) if mode == "val" else (A.l1_final, 7)
        z = np.load(path)
        assert int(z["cut"]) == T0 + day * DAY and str(z["mode"]) == mode and str(z["lin"]) == "l1", f"{path}: wrong file"
        assert A.smoke or not int(z["smoke"]), f"{path} is a SMOKE column file"
        pos = locate(z["rows"], keys, f"{path} rows")
        nm = [str(x) for x in z["names"]]; kl = [j for j, n in enumerate(nm) if not (A.ldrop and re.search(A.ldrop, n))]
        blocks.append(z["X"][pos][:, kl].astype(F32)); names += [nm[j] for j in kl]
        log(f"  {mode} L1: {len(kl)} columns ({str(z['cfg'])}), dropped {[n for n in nm if n not in names]}")
    return blocks, names


log("building val features")
Fv, FN = fam_block({k: FAM[k]["va"] for k in FNAMES}, code_va)
NFAM = len(FN)
sb, sn = side_block("val", vri)
XF = np.hstack([Fv] + sb).astype(F32); FN = FN + sn
assert len(set(FN)) == len(FN), "duplicate feature names"
assert XF.shape == (len(Y), len(FN))
NEXPO = sum(1 for n in sn if not n.startswith("l1_"))
log(f"val features: {XF.shape[1]} columns ({NFAM} family + {NEXPO} exposure + {XF.shape[1] - NFAM - NEXPO} L1), "
    f"non-finite cells {int((~np.isfinite(XF)).sum())}")
del Fv, sb

if A.smoke:
    nk = 10 * min(A.smoke_ev, len(Y) // 10)
    XF, Y, BASE, FIXED, W0COL, W0KCOL, ev_va = XF[:nk], Y[:nk], BASE[:nk], FIXED[:nk], W0COL[:nk], W0KCOL[:nk], ev_va[:nk]
    A1 = A1[:nk] if A1 is not None else None
    log(f"SMOKE: first {nk // 10:,} events ({nk:,} rows)")
N = len(Y); NE = N // 10
HFOLD = (ev_va.astype(np.int64) * np.int64(2654435761) % 2**32) % 4
rng = np.random.default_rng(A.seed)                                  # sequential draws: reps 0-1 == box/gate.py
HALVES = np.array([rng.random(NE) < 0.5 for _ in range(A.reps)])
INNER = {(r, h): np.random.default_rng([A.seed, 7919, r, h]).random(NE) < 0.5 for r in range(A.reps) for h in (0, 1)}
rows_of = lambda m: np.flatnonzero(np.repeat(m, 10))


# ====================================================================== models
def lgb_fit(Xtr, ytr, Xtes, nthr):
    import lightgbm as lgb
    prm = dict(objective="binary", learning_rate=A.lr, num_leaves=A.leaves, min_data_in_leaf=A.min_data,
               feature_fraction=A.ff, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=nthr)
    ds = lgb.Dataset(Xtr, ytr.astype(np.float32), feature_name=FN, free_raw_data=False,
                     params={"num_threads": nthr, "verbose": -1})
    outs = [np.zeros(len(x)) for x in Xtes]; gain = np.zeros(len(FN))
    for sd in range(A.seeds):
        prm["seed"] = sd
        bst = lgb.train(prm, ds, A.rounds)
        for i, x in enumerate(Xtes):
            p = bst.predict(x, raw_score=True); assert np.isfinite(p).all()
            outs[i] += rk(p)
        gain += bst.feature_importance("gain")
    return [o / A.seeds for o in outs], gain


def mnl_fit(Xtr, ytr, Xtes, nthr):
    """mg_head.mnl_head (copied; mg_head runs at import): 11-way slate MNL, 10 consecutive rows = one slate.
    Standardisation constants from the training rows only."""
    import torch
    import torch.nn as nn
    torch.set_num_threads(nthr)
    nf = Xtr.shape[1]
    assert Xtr.shape[0] % 10 == 0 and all(x.shape[0] % 10 == 0 and x.shape[1] == nf for x in Xtes)

    def slog(X):
        return (np.sign(X) * np.log1p(np.abs(X))).astype(F32)

    Zt = slog(Xtr)
    with np.errstate(all="ignore"):
        mu = np.nan_to_num(np.nanmean(Zt, 0)); sd = np.nan_to_num(np.nanstd(Zt, 0), nan=1.0) + 1e-6

    def std(Zx):
        Zx = (Zx - mu) / sd; np.nan_to_num(Zx, copy=False, nan=0.0, posinf=5.0, neginf=-5.0)
        return torch.from_numpy(np.clip(Zx, -5, 5).astype(F32)).view(-1, 10, nf)

    Ttr = std(Zt); del Zt
    Yt = ytr.reshape(-1, 10).astype(np.float32)
    tg = np.concatenate([Yt, (Yt.sum(1, keepdims=True) == 0).astype(np.float32)], 1); tg /= tg.sum(1, keepdims=True)
    tgt = torch.from_numpy(tg); nEv = len(tgt)

    def logits(f, g, x):
        return torch.cat([f(x).squeeze(-1), g(torch.cat([x.mean(1), x.max(1).values], 1))], 1)

    torch.manual_seed(0)
    f = nn.Sequential(nn.Linear(nf, A.mnl_h), nn.ReLU(), nn.Linear(A.mnl_h, A.mnl_h), nn.ReLU(), nn.Linear(A.mnl_h, 1))
    g = nn.Sequential(nn.Linear(2 * nf, A.mnl_h), nn.ReLU(), nn.Linear(A.mnl_h, 1))
    opt = torch.optim.Adam(list(f.parameters()) + list(g.parameters()), lr=1e-3)
    for ep in range(A.mnl_ep):
        perm = torch.randperm(nEv)
        for b in range(0, nEv, 1024):
            j = perm[b:b + 1024]
            loss = -(tgt[j] * torch.log_softmax(logits(f, g, Ttr[j]), 1)).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    outs = []
    with torch.no_grad():
        for x in Xtes:
            Te = std(slog(x))
            lp = torch.cat([torch.log_softmax(logits(f, g, Te[a:a + 65536]), 1)[:, :10]
                            for a in range(0, Te.shape[0], 65536)]).reshape(-1).numpy().astype(np.float64)
            assert lp.shape == (x.shape[0],) and np.isfinite(lp).all()
            outs.append(rk(lp))
    return outs


def fit_arms(Xtr, ytr, Xtes, nthr, ev_tr=None, ev_tes=None):
    """Fit on (Xtr, ytr), score each X in Xtes. Returns ([{arm: rank scores}], gain). Leak assert: scored events are
    disjoint from the training events."""
    if ev_tr is not None:
        for e in ev_tes:
            assert np.intersect1d(ev_tr, e).size == 0, "LEAK: a scored event is in the stacker's training set"
    px, gain = lgb_fit(Xtr, ytr, Xtes, nthr)
    out = [{"x": p} for p in px]
    if A.mnl:
        for o, p in zip(out, mnl_fit(Xtr, ytr, Xtes, nthr)):
            o["m"] = p; o["xm"] = rk(pr(o["x"]) + pr(p))
    return out, gain


def caruana(Xs, yb, steps):
    """box/gate.py's Caruana (running mean, first column on ties), as mg_gate_nested.py."""
    n, m = Xs.shape; n1 = int(yb.sum()); n0 = n - n1; c0 = n1 * (n1 + 1) / 2
    cnt = np.zeros(m, np.int64); acc = np.zeros(n)
    for _ in range(steps):
        R = rankdata(acc[:, None] + Xs, axis=0)
        a = (R[yb].sum(0) - c0) / (n1 * n0)
        j = int(np.argmax(a)); cnt[j] += 1; acc += Xs[:, j]
    return cnt


_BASE_AUC = {}


def gate_pair(Btr, Bte, ytr, yte, ctr, cte, bkey):
    """Caruana refit on the train half: base vs base + candidate column; test-half AUCs and the candidate's steps.
    The base fit is cached per (fold, base set) key."""
    if bkey not in _BASE_AUC:
        cb = caruana(Btr, ytr, A.steps); _BASE_AUC[bkey] = auc(Bte.astype(np.float64) @ cb, yte)
    ab = _BASE_AUC[bkey]
    cc = caruana(np.column_stack([Btr, ctr]), ytr, A.steps)
    ac = auc(np.column_stack([Bte, cte]).astype(np.float64) @ cc, yte)
    return ab, ac, int(cc[-1]), cc


def task(t):
    if t[0] == "hash":
        f = t[1]; itr = np.flatnonzero(HFOLD != f); ite = np.flatnonzero(HFOLD == f)
        (o,), gain = fit_arms(XF[itr], Y[itr], [XF[ite]], NT, ev_va[itr], [ev_va[ite]])
        return t, dict(ite=ite, pred=o, gain=gain)
    _, r, h = t
    trm = HALVES[r] if h == 0 else ~HALVES[r]; tem = ~trm
    am, bm = trm & INNER[(r, h)], trm & ~INNER[(r, h)]
    assert not (trm & tem).any() and not (am & bm).any() and ((am | bm) == trm).all()
    itr, ite, ia, ib = rows_of(trm), rows_of(tem), rows_of(am), rows_of(bm)
    (oa,), _ = fit_arms(XF[ib], Y[ib], [XF[ia]], NT, ev_va[ib], [ev_va[ia]])     # inner: B -> A
    (ob,), _ = fit_arms(XF[ia], Y[ia], [XF[ib]], NT, ev_va[ia], [ev_va[ib]])     # inner: A -> B
    (ot,), gain = fit_arms(XF[itr], Y[itr], [XF[ite]], NT, ev_va[itr], [ev_va[ite]])  # whole train half -> test half
    pa, pb = np.searchsorted(itr, ia), np.searchsorted(itr, ib)
    ytr, yte = Y[itr], Y[ite]
    res = dict(base={}, cand={}, steps={}, alone={}, cnt={}, w0={}, a1={})
    for arm in ARMS:
        ctr = np.empty(len(itr)); ctr[pa] = oa[arm]; ctr[pb] = ob[arm]
        ab, ac, st, cc = gate_pair(BASE[itr], BASE[ite], ytr, yte, ctr, ot[arm], (t, "base"))
        res["base"] = ab; res["cand"][arm] = ac; res["steps"][arm] = st; res["cnt"][arm] = cc
        res["alone"][arm] = auc(ot[arm], yte)
        if A1 is not None:
            B2tr, B2te = np.column_stack([BASE[itr], A1[itr]]), np.column_stack([BASE[ite], A1[ite]])
            b2, c2, s2, _ = gate_pair(B2tr, B2te, ytr, yte, ctr, ot[arm], (t, "a1"))
            res["a1"][arm] = (b2, c2, s2)
    for nm, col in (("r6_rg_fixed", W0COL), ("poolkept_fixed", W0KCOL)):
        ab, ac, st, _ = gate_pair(BASE[itr], BASE[ite], ytr, yte, col[itr], col[ite], (t, "base"))
        res["w0"][nm] = (ac - ab, st)
    res["gain"] = gain
    return t, res


# ====================================================================== run
if __name__ == "__main__":
    os.makedirs(A.out_dir, exist_ok=True)
    tasks = [("house", r, h) for r in range(A.reps) for h in (0, 1)] + [("hash", f) for f in range(4)]
    log(f"{len(tasks)} fold tasks ({2 * A.reps} house + 4 hash) on {min(A.jobs, len(tasks))} processes x {NT} threads; "
        f"arms {ARMS}; LightGBM {A.leaves} leaves, min_data {A.min_data}, lr {A.lr}, {A.rounds} rounds, ff {A.ff}, "
        f"{A.seeds} seeds" + (f"; MNL {A.mnl_ep} epochs" if A.mnl else ""))
    R = {}
    pool = mp.get_context("fork").Pool(min(A.jobs, len(tasks))) if A.jobs > 1 else None
    it = pool.imap_unordered(task, tasks, chunksize=1) if pool else map(task, tasks)
    for i, (t, res) in enumerate(it, 1):
        R[t] = res; log(f"  done {t} ({i}/{len(tasks)})")
    if pool:
        pool.close(); pool.join()

    # ---- house gate table
    OF = [("house", r, h) for r in range(A.reps) for h in (0, 1)]
    base_o = np.array([[R[("house", r, h)]["base"] for h in (0, 1)] for r in range(A.reps)])
    W0D = {nm: np.array([[R[("house", r, h)]["w0"][nm][0] for h in (0, 1)] for r in range(A.reps)])
           for nm in ("r6_rg_fixed", "poolkept_fixed")}
    summ, frows = [], []

    def line(label, Dm, extra=""):
        Dm = np.asarray(Dm, float); hd = Dm[:min(2, A.reps)].ravel()
        summ.append(dict(metric=label, mean=Dm.mean(), se=se_rep(Dm), pos=int((Dm > 0).sum()), n=Dm.size,
                         house2x2=hd.mean(), house_pos=int((hd > 0).sum()), note=extra))
        print(f"  {label:44s} {Dm.mean():+9.5f}  SE {se_rep(Dm):.5f}  {int((Dm > 0).sum())}/{Dm.size} > 0 | house 2x2 "
              f"{hd.mean():+9.5f} ({int((hd > 0).sum())}/{hd.size})  folds {np.round(Dm.ravel(), 5).tolist()} {extra}", flush=True)

    print(f"\nL24 house gate: base = pool + kept ({len(FNAMES)} columns), base test-half AUC mean {base_o.mean():.5f}, "
          f"{2 * A.reps} folds ({A.reps} reps x 2 halves; reps 0-1 = box/gate.py folds), Caruana {A.steps} steps")
    for nm, Dm in W0D.items():
        st = np.mean([R[t]["w0"][nm][1] for t in OF])
        line(f"W0 artefact: {nm} as candidate", Dm, f"steps {st:.1f}/{A.steps}")
    for arm in ARMS:
        D = np.array([[R[("house", r, h)]["cand"][arm] for h in (0, 1)] for r in range(A.reps)]) - base_o
        st = np.mean([R[t]["steps"][arm] for t in OF]); al = np.mean([R[t]["alone"][arm] for t in OF])
        line(f"{A.name}{arm} vs pool + kept", D, f"steps {st:.1f}/{A.steps}, test-half alone {al:.5f}")
        line(f"{A.name}{arm} net of W0 (r6_rg_fixed)", D - W0D["r6_rg_fixed"])
        hd = D[:min(2, A.reps)].ravel()
        print(f"L24 house: {A.name}{arm} vs base {hd.mean():+.5f} folds {np.round(hd, 5).tolist()} ({int((hd > 0).sum())}/"
              f"{hd.size}), steps {st:.1f}/{A.steps}; all {2 * A.reps} folds {D.mean():+.5f} SE {se_rep(D):.5f} "
              f"({int((D > 0).sum())}/{D.size}); net of W0 {(D - W0D['r6_rg_fixed']).mean():+.5f}", flush=True)
        if A1 is not None:
            D2 = np.array([[R[("house", r, h)]["a1"][arm][1] - R[("house", r, h)]["a1"][arm][0] for h in (0, 1)]
                           for r in range(A.reps)])
            line(f"{A.name}{arm} vs pool + kept + A1", D2,
                 f"steps {np.mean([R[t]['a1'][arm][2] for t in OF]):.1f}/{A.steps}")
        for r in range(A.reps):
            for h in (0, 1):
                frows.append(dict(arm=arm, rep=r, half=h, base_auc=base_o[r, h], delta=D[r, h],
                                  w0=W0D["r6_rg_fixed"][r, h], net=D[r, h] - W0D["r6_rg_fixed"][r, h],
                                  steps=R[("house", r, h)]["steps"][arm], alone=R[("house", r, h)]["alone"][arm]))
    bar = 1e-4
    for arm in ARMS:
        D = np.array([[R[("house", r, h)]["cand"][arm] for h in (0, 1)] for r in range(A.reps)]) - base_o
        net = D - W0D["r6_rg_fixed"]
        ok = net.mean() >= bar and (net > 0).mean() >= 0.75
        print(f"VERDICT {A.name}{arm}: net {net.mean():+.5f} ({int((net > 0).sum())}/{net.size}) vs keep bar +0.00010 -> "
              + ("PASS (quote these house numbers for any keep)" if ok else "FAIL"), flush=True)

    # ---- hash-fold cross-fit: fixed-weight line, standalone, rho
    OOF = {arm: np.zeros(N) for arm in ARMS}
    for f in range(4):
        rr = R[("hash", f)]
        for arm in ARMS:
            OOF[arm][rr["ite"]] = rr["pred"][arm]
    bfold = np.array([auc(FIXED[HFOLD == f], Y[HFOLD == f]) for f in range(4)]); b0 = auc(FIXED, Y)
    jr = FNAMES.index("rglgb") if "rglgb" in FNAMES else None
    oN = np.arange(N)
    print(f"\nhash-fold cross-fitted stacker (fold = (ev * 2654435761 % 2^32) % 4; clean for FIXED weights only):")
    for arm in ARMS:
        v = OOF[arm]
        print(f"  {A.name}{arm}: standalone {auc(v, Y):.5f} within-AUC {within_auc(v, Y):.4f} folds "
              f"{np.round([auc(v[HFOLD == f], Y[HFOLD == f]) for f in range(4)], 5).tolist()}; within Spearman vs blend "
              f"{within_spearman(v, FIXED, oN):.4f}" + (f" vs rglgb {within_spearman(v, BASE[:, jr], oN):.4f}" if jr is not None else ""))
        for w in map(float, A.weights.split(",")):
            p = (FIXED * WSUM + w * v) / (WSUM + w)
            df = np.array([auc(p[HFOLD == f], Y[HFOLD == f]) for f in range(4)]) - bfold
            print(f"  L24 fixed w {w:g}: {A.name}{arm} {auc(p, Y) - b0:+.5f} folds {np.round(df, 5).tolist()} "
                  f"({int((df > 0).sum())}/4)")
            summ.append(dict(metric=f"fixed w{w:g} {A.name}{arm}", mean=auc(p, Y) - b0, se=np.nan,
                             pos=int((df > 0).sum()), n=4, house2x2=np.nan, house_pos=np.nan, note=""))
    print(f"  fixed pool + kept blend: val {b0:.5f}, r6_rg fixed {auc(W0COL, Y):.5f}")

    # ---- gain report (house whole-train-half models + hash models, summed)
    G = sum(R[t]["gain"] for t in R); tot = G.sum() + 1e-12; o = np.argsort(-G)
    rank = np.empty(len(G), int); rank[o] = np.arange(1, len(G) + 1)
    print("\ngain (LightGBM arm, summed over all fold models): top 30: "
          + ", ".join(f"{FN[j]} {G[j] / tot:.3f}" for j in o[:30]))
    blk = {"family": range(0, NFAM), "exposure": range(NFAM, NFAM + NEXPO), "L1": range(NFAM + NEXPO, len(FN))}
    print("  gain share by block: " + ", ".join(f"{b} {G[list(ix)].sum() / tot:.3f} (best rank "
                                                  f"{min(rank[list(ix)]) if len(ix) else '-'})" for b, ix in blk.items()))
    if jr is not None:
        print("  rglgb columns (L27 proxy): " + ", ".join(f"{FN[j]} rank {rank[j]}" for j, n in enumerate(FN)
                                                          if n in ("f_rglgb", "fm_rglgb", "fc_rglgb")))

    # ---- val files (hash-fold cross-fitted) + tables
    for arm in ARMS:
        np.save(f"{A.out_dir}/{A.name}{arm}{SM}_va.npy", OOF[arm])
    np.save(f"{A.out_dir}/{A.name}{SM}_Rva.npy", vri[:N])
    pd.DataFrame(summ).to_csv(f"{A.out_dir}/{A.name}{SM}_summary.tsv", sep="\t", index=False, float_format="%.6g")
    pd.DataFrame(frows).to_csv(f"{A.out_dir}/{A.name}{SM}_folds.tsv", sep="\t", index=False, float_format="%.6g")
    log(f"wrote {A.out_dir}/{A.name}{{{','.join(ARMS)}}}{SM}_va.npy + {A.name}{SM}_Rva.npy (hash-fold cross-fitted; NOT for a "
        f"plain gate.py gate), {A.name}{SM}_summary.tsv, {A.name}{SM}_folds.tsv")

    # ====================================================================== final: fit on all val rows, score eval
    if A.final:
        print("\nFINAL: NOTE val-trained stacking assumes each family's EVAL scores are distributed like its VAL scores "
              "(inputs are probit ranks WITHIN each set to limit this; the exposure / L1 columns are raw and come from the "
              "final cache / c7 fit, see the shift lines below).", flush=True)
        Sev = {}
        for k in FNAMES:
            fm = FAM[k]
            if fm["src"] == "pool":
                Sev[k] = Z[f"ev_{k}"].astype(np.float64)
            elif fm["src"] == "box_pool":
                Sev[k] = BP[f"ev_{k}"].astype(np.float64)
            else:
                Sev[k] = load_ev(fm["spec"]["ev"], fm["spec"]["ev_rows"])
            assert len(Sev[k]) == len(erid) and np.isfinite(Sev[k]).all(), f"family {k}: bad eval column"
        Fe, FNe = fam_block(Sev, code_ev)
        sbe, sne = side_block("final", eidx)
        XE = np.hstack([Fe] + sbe).astype(F32); FNe = FNe + sne
        assert FNe == FN, "eval feature names differ from val"
        del Fe, sbe
        with np.errstate(all="ignore"):
            mv, sv = np.nanmean(XF, 0), np.nanstd(XF, 0) + 1e-9; me = np.nanmean(XE, 0)
        sh = (me - mv) / sv; js = [j for j in np.argsort(-np.abs(np.nan_to_num(sh))) if j >= NFAM][:12]
        print("  val -> eval mean shift (in val SDs), largest exposure / L1 columns: "
              + ", ".join(f"{FN[j]} {sh[j]:+.2f} (gain rank {rank[j]})" for j in js))
        NT = A.final_threads
        XEg = XE[o_ev]                                              # event-contiguous for the MNL
        (oe,), _ = fit_arms(XF, Y, [XEg], NT)
        EVS = {}
        for arm in ARMS:
            v = np.empty(len(erid)); v[o_ev] = oe[arm]; EVS[arm] = v
        os.makedirs(f"{A.out_dir}/l1", exist_ok=True)
        for arm in ARMS:
            np.save(f"{A.out_dir}/l1/{A.name}{arm}{SM}_ev.npy", EVS[arm])
        np.save(f"{A.out_dir}/{A.name}{SM}_Rev.npy", eidx)
        log(f"wrote {A.out_dir}/l1/{A.name}{{{','.join(ARMS)}}}{SM}_ev.npy + {A.name}{SM}_Rev.npy (eval.npz row indices)")
        BE = np.column_stack([rk(Sev[k]) for k in FNAMES])
        fixed_ev = BE @ np.array([FAM[k]["w"] for k in FNAMES]) / WSUM
        for arm in ARMS:
            print(f"  eval mapping check {A.name}{arm}: Spearman vs fixed pool+kept blend (eval) "
                  f"{np.corrcoef(rk(EVS[arm]), rk(fixed_ev))[0, 1]:.4f} (want > 0.99), within-event "
                  f"{within_spearman(EVS[arm], fixed_ev, o_ev):.4f}; val (hash OOF) {np.corrcoef(rk(OOF[arm]), rk(FIXED))[0, 1]:.4f}")
        ref = pd.read_csv(A.ref_csv)
        assert np.array_equal(ref["rowid"].values, erid), "pool rowid order differs from submission_r6_rg.csv"
        n = len(erid)
        out = rankdata(EVS[CSV_ARM]) / (n + 1)
        csv = re.sub(r"\.csv$", f"{SM}.csv", A.csv)
        pd.DataFrame({"rowid": erid, "predicted_probability": np.round(out, 7)}).to_csv(csv, index=False)
        assert 0 < out.min() and out.max() < 1
        print(f"  wrote {csv}: stacker {A.name}{CSV_ARM} alone, {n:,} rows, rank corr vs r6_rg "
              f"{np.corrcoef(rankdata(ref['predicted_probability']), out)[0, 1]:.4f}")
        cnt = np.mean([R[t]["cnt"][CSV_ARM] for t in OF], 0)              # train-half Caruana weights, house folds
        pb = np.column_stack([BE, rk(EVS[CSV_ARM])]) @ cnt / cnt.sum()
        outb = rankdata(pb) / (n + 1)
        csvb = re.sub(r"\.csv$", f"{SM}.csv", A.csv_blend)
        pd.DataFrame({"rowid": erid, "predicted_probability": np.round(outb, 7)}).to_csv(csvb, index=False)
        print(f"  wrote {csvb}: pool + kept + {A.name}{CSV_ARM}, weights = train-half Caruana steps averaged over the "
              f"{len(OF)} house folds {dict(zip(FNAMES + [A.name + CSV_ARM], np.round(cnt, 2).tolist()))}; rank corr vs "
              f"r6_rg {np.corrcoef(rankdata(ref['predicted_probability']), outb)[0, 1]:.4f}")
    print("L24_DONE" + (" (SMOKE)" if A.smoke else ""), flush=True)
