#!/usr/bin/env python3
"""L10: honest selection over the magpie sibling pool. Nested many-rep house gate + one joint Caruana over all candidates.

Run from the BOX repo root (it reads adx/pool_rg/, box/kept.json, data/train.npz like box/gate.py):

  python tools/loop/mg_gate_nested.py --cand '<dir>/data/mg_*_va.npy' [--cand 'VA[@ROWS]' | 'NAME=VA@ROWS' ...]
         [--cands list.txt] [--reps 20] [--nested-reps 10] [--inner-reps 2] [--null] [--nested-mode best|greedy]
         [--jobs N] [--out box/gate_nested.tsv] [--gate-log box/gate_log.tsv] [--smoke]

Base = the r6_rg pool columns (pool_r6_rg.npz va_<fam>, weights from pool_r6_rg.json) + every family in box/kept.json
(same loading and rank-normalisation as box/gate.py). Candidates: any number of VAL_DAY=4 score files; rows aligned to
the pool by train-row index (va_rowidx). Row files are resolved automatically when not given: <dir>/<name>_Rva.npy,
then shorter stems (raw/mnl suffixes, trailing _tokens, mg_l<n>), then --rows-default. Raw-column files (*_raw*) are
skipped unless --include-raw; *smoke* files and files with non-finite values are always skipped.

House rule as box/gate.py: Caruana 48 steps (ties -> first column) refit on the train half of random event halves,
scored on the other half; candidate set vs base. Outer splits: rng = default_rng(seed) drawn sequentially, so reps 0-1
are exactly box/gate.py's 2x2 folds ("house" columns).
  (a) single  : base + cand_j vs base on every outer half (2R folds): mean delta, SE (across reps), folds > 0.
      --null  : the same for each candidate with its values permuted WITHIN each event (no within-event signal);
                max_j(null mean) estimates the selection optimism of picking the best of N by chance.
  (b) nested  : on each outer train half (first --nested-reps reps), run the inner house gate for every candidate on
                inner event halves drawn inside the train half (--inner-reps x 2 inner folds); select the best passing
                candidate (mean >= bar, >= 3/4 folds > 0) ["best-pass"], or the best regardless ["best-any"]; with
                --nested-mode greedy, also add candidates one by one while the inner delta passes. The selected set
                is refit on the whole train half and scored on the test half (honest), next to its inner delta
                (optimistic). optimism = inner - outer.
  (c) joint   : Caruana over base + ALL candidates vs base on the same outer halves; joint delta, each candidate's
                mean steps out of 48 and fraction of folds where it gets weight; also joint - nested single.
  (d) --bag-weights (L18 rider): on each nested outer fold, the BASE set's Caruana step counts averaged over the inner
                halves (--inner-reps x 2; already fitted for (b)) scored on the outer test half, vs the one fit-on-train
                base and vs the fixed pool/kept weights; <out stem>.bagw.json = mean step counts over the outer train
                halves / inner halves per base column. With --bag-weights, zero candidates are allowed (base only).
Outputs: table on stdout, <out> (one row per candidate), <out stem>.summary.tsv, <out stem>.folds.tsv.
CPU-parallel (fork pool, one Caruana per task, 1 BLAS thread each). --smoke: 2 candidates, 2 reps, 16 steps.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import glob
import json
import math
import multiprocessing as mp
import re
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ap = argparse.ArgumentParser()
ap.add_argument("--cand", action="append", default=[], help="VA glob, optionally VA@ROWS or NAME=VA@ROWS; repeatable")
ap.add_argument("--cands", help="file with lines 'name va_path [rows_path]' (# comments allowed)")
ap.add_argument("--rows-default", help="row file used when none can be resolved next to a val file")
ap.add_argument("--include-raw", action="store_true", help="also take *_raw* val files")
ap.add_argument("--exclude", action="append", default=[], help="regex on candidate names to skip; repeatable")
ap.add_argument("--pool", default="adx/pool_rg/pool_r6_rg.npz")
ap.add_argument("--pool-json", help="default: --pool with .json")
ap.add_argument("--kept", default="box/kept.json")
ap.add_argument("--no-kept", action="store_true")
ap.add_argument("--train", default="data/train.npz")
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--nested-reps", type=int, help="outer reps used for the nested selection (default min(reps, 10))")
ap.add_argument("--inner-reps", type=int, default=2)
ap.add_argument("--steps", type=int, default=48)
ap.add_argument("--bar", type=float, default=5e-5)
ap.add_argument("--nested-mode", choices=["best", "greedy"], default="best")
ap.add_argument("--greedy-max", type=int, default=4)
ap.add_argument("--null", action="store_true", help="within-event permuted null per candidate")
ap.add_argument("--no-joint", action="store_true")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
ap.add_argument("--out", default="box/gate_nested.tsv")
ap.add_argument("--gate-log", help="append one NESTED line per candidate to this gate log (e.g. box/gate_log.tsv)")
ap.add_argument("--bag-weights", action="store_true", help="(d) bag-of-inner-halves Caruana weights for the base set")
ap.add_argument("--weights", help="B10: row-weight .npy in pool va_rowidx order; every AUC (Caruana fits and scoring) "
                "becomes the weighted Mann-Whitney AUC (default off = unchanged)")
ap.add_argument("--smoke", action="store_true")
A = ap.parse_args()
if A.smoke:
    A.reps, A.nested_reps, A.inner_reps, A.steps = 2, 2, 2, 16
    A.null, A.nested_mode, A.greedy_max, A.gate_log = True, "greedy", 2, None
    A.out = re.sub(r"(\.tsv)?$", "_smoke.tsv", A.out, count=1)
RN = min(A.reps, A.nested_reps if A.nested_reps is not None else 10)
assert A.reps >= 1 and RN >= 1 and A.inner_reps >= 1
nrm = lambda x: rankdata(x) / len(x)

# ---------------------------------------------------------------- base: pool + kept (as box/gate.py)
Z = np.load(A.pool)
W = json.load(open(A.pool_json or re.sub(r"\.npz$", ".json", A.pool)))["weights"]
Y = Z["y_va"].astype(bool); vri = Z["va_rowidx"]; N_ROWS = len(Y)
assert N_ROWS % 10 == 0, "pool val rows are not a multiple of 10"
NE = N_ROWS // 10
ev_of = np.load(A.train)["r_ev"][vri]
assert (ev_of.reshape(-1, 10) == ev_of.reshape(-1, 10)[:, :1]).all(), "pool val rows are not in events of 10"
kept = [] if A.no_kept or not os.path.exists(A.kept) else json.load(open(A.kept))
WV = None
if A.weights:                                  # B10 row weights (shared helpers in mg_l18_kept_honest.py)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from mg_l18_kept_honest import load_row_weights, wauc_cols  # noqa: E402
    WV = load_row_weights(A.weights, N_ROWS)
    print(f"ROW-WEIGHTED AUC (B10): {A.weights}, mean {WV.mean():.4f}, min {WV.min():.4f}, max {WV.max():.4f}", flush=True)


def wsub(ix):
    return None if WV is None else WV[ix]


def align(path, rows):
    v = np.load(path).ravel(); r = np.load(rows).ravel()
    if len(v) != len(r):
        raise ValueError(f"{len(v)} scores vs {len(r)} rows in {rows}")
    if not pd.Index(r).is_unique:
        raise ValueError(f"duplicate row indices in {rows}")
    pos = pd.Series(np.arange(len(r)), index=r).reindex(vri).values
    if np.isnan(pos).any():
        raise ValueError(f"misses {int(np.isnan(pos).sum())} pool val rows (rows {rows})")
    v = v[pos.astype(np.int64)].astype(np.float64)
    if not np.isfinite(v).all():
        raise ValueError("non-finite val scores")
    if np.ptp(v) == 0:
        raise ValueError("constant val scores")
    return v


base_names, base_cols, base_w = [], [], []
for k, w in W.items():
    base_names.append(k); base_cols.append(nrm(Z[f"va_{k}"])); base_w.append(float(w))
for f in kept:
    base_names.append(f["name"]); base_cols.append(nrm(align(f["val"], f["val_rows"]))); base_w.append(float(f["w"]))
NB = len(base_cols)
fixed_blend = sum(c * w for c, w in zip(base_cols, base_w)) / sum(base_w)


def auc(s, yb, w=None):
    if w is not None:
        return float(wauc_cols(s, yb, w))
    n1 = int(yb.sum()); n0 = len(yb) - n1
    return float((rankdata(s)[yb].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def within_spearman(a, b):
    Ra = rankdata(a.reshape(-1, 10), axis=1); Rb = rankdata(b.reshape(-1, 10), axis=1)
    Ra -= Ra.mean(1, keepdims=True); Rb -= Rb.mean(1, keepdims=True)
    den = np.sqrt((Ra * Ra).sum(1) * (Rb * Rb).sum(1)); ok = den > 0
    return float(((Ra * Rb).sum(1)[ok] / den[ok]).mean())


pool_val = auc(fixed_blend, Y, WV)
print(f"base: pool {list(W)} + kept {[f['name'] for f in kept]} ({NB} columns), fixed-weight val {pool_val:.5f}, "
      f"{N_ROWS:,} rows / {NE:,} events", flush=True)

# ---------------------------------------------------------------- candidates


def name_of(p):
    b = os.path.basename(p)
    for suf in ("_pva_bag.npy", "_va.npy", ".npy"):
        if b.endswith(suf):
            b = b[: -len(suf)]; break
    return b[3:] if b.startswith("va_") else b


def resolve_rows(p, nm):
    d = os.path.dirname(p) or "."
    stems, s = [nm], nm
    while True:
        s2 = re.sub(r"_raw[a-z]*$", "", s)
        if s2 == s:
            s2 = re.sub(r"mnl$", "", s)
        if s2 == s:
            s2 = re.sub(r"_[^_]*$", "", s)
        if s2 == s or not s2:
            break
        stems.append(s2); s = s2
    m = re.match(r"(mg_l\d+)", nm)
    if m:
        stems.append(m.group(1))
    for st in list(stems):   # mg_head arms <N>x / <N>m / <N>xm share <N>_Rva.npy
        for sfx in ("xm", "x", "m"):
            if st.endswith(sfx) and len(st) > len(sfx) and st[: -len(sfx)] not in stems:
                stems.append(st[: -len(sfx)])
    for st in stems:
        f = os.path.join(d, f"{st}_Rva.npy")
        if os.path.exists(f):
            return f
    return A.rows_default


specs = []  # (name or None, va path, rows or None)
for sp in A.cand:
    nm = None
    if "=" in sp.split("@")[0] and not os.path.exists(sp):
        nm, sp = sp.split("=", 1)
    va, rows = (sp.split("@", 1) + [None])[:2]
    hits = sorted(glob.glob(va))
    if not hits:
        print(f"  [skip] no file matches {va}", flush=True)
    for h in hits:
        specs.append((nm if len(hits) == 1 else None, h, rows))
if A.cands:
    for line in open(A.cands):
        t = line.split("#")[0].split()
        if t:
            specs.append((t[0], t[1], t[2] if len(t) > 2 else None))

cnames, cpaths, crows, ccols, seen = [], [], [], [], set()
kept_names = set(base_names)
for nm, va, rows in specs:
    real = os.path.realpath(va)
    nm = nm or name_of(va)
    if real in seen:
        continue
    if nm.endswith("Rva") or nm.endswith("_yva") or "smoke" in nm:
        continue
    if not A.include_raw and re.search(r"_raw", nm):
        continue
    if any(re.search(x, nm) for x in A.exclude):
        print(f"  [skip] {nm}: --exclude", flush=True); continue
    if nm in kept_names:
        print(f"  [skip] {nm}: already in base (pool/kept)", flush=True); continue
    rows = rows or resolve_rows(va, nm)
    if rows is None:
        print(f"  [skip] {nm}: no row file found next to {va} (give VA@ROWS or --rows-default)", flush=True); continue
    try:
        v = nrm(align(va, rows))
    except Exception as e:  # noqa: BLE001
        print(f"  [skip] {nm}: {e}", flush=True); continue
    base_nm, k = nm, 2
    while nm in cnames:
        nm = f"{base_nm}#{k}"; k += 1
    seen.add(real); cnames.append(nm); cpaths.append(va); crows.append(rows); ccols.append(v)
if A.smoke:
    cnames, cpaths, crows, ccols = cnames[:2], cpaths[:2], crows[:2], ccols[:2]
NC = len(ccols)
if NC == 0 and not A.bag_weights:
    sys.exit("no usable candidates")
print(f"{NC} candidates: {cnames}", flush=True)

nulls = []
if A.null:
    for j, v in enumerate(ccols):
        g = np.random.default_rng([A.seed, 4242, j])
        nulls.append(g.permuted(v.reshape(-1, 10), axis=1).ravel())

X = np.column_stack(base_cols + ccols + nulls).astype(np.float32)
B = tuple(range(NB))
CI = lambda j: NB + j               # column index of candidate j
NI = lambda j: NB + NC + j          # column index of null j
JOINT = tuple(range(NB + NC))

rng = np.random.default_rng(A.seed)  # sequential draws: reps 0-1 == box/gate.py's folds
HALVES = np.array([rng.random(NE) < 0.5 for _ in range(A.reps)])
INNER = {}  # inner event halves per outer fold (applied inside that fold's train half), one generator per outer fold
for _r in range(RN):
    for _h in (0, 1):
        _g = np.random.default_rng([A.seed, 7919, _r, _h])
        INNER[(_r, _h)] = [_g.random(NE) < 0.5 for _ in range(A.inner_reps)]


def ev_masks(mk):
    if mk[0] == "all":
        t = np.ones(NE, bool); return t, t
    r, h = mk[1], mk[2]
    otr = HALVES[r] if h == 0 else ~HALVES[r]
    if mk[0] == "o":
        return otr, ~otr
    ih = INNER[(r, h)][mk[3]]
    ih = ih if mk[4] == 0 else ~ih
    return otr & ih, otr & ~ih


def caruana(Xs, yb, steps, w=None):
    """box/gate.py's Caruana: each step adds the column that maximises the AUC of the running mean (first on ties).
    acc = running sum of picked columns (the mean up to a positive factor, so the same ranks). w: B10 row weights."""
    n, m = Xs.shape; n1 = int(yb.sum()); n0 = n - n1; c0 = n1 * (n1 + 1) / 2
    cnt = np.zeros(m, np.int64); acc = np.zeros(n)
    for _ in range(steps):
        if w is not None:
            a = wauc_cols(acc[:, None] + Xs, yb, w)
        else:
            R = rankdata(acc[:, None] + Xs, axis=0)
            a = (R[yb].sum(0) - c0) / (n1 * n0)
        j = int(np.argmax(a)); cnt[j] += 1; acc += Xs[:, j]
    return cnt


def work(task):
    cols, mk = task
    tr, te = ev_masks(mk)
    itr = np.flatnonzero(np.repeat(tr, 10)); ite = np.flatnonzero(np.repeat(te, 10)); c = list(cols)
    cnt = caruana(X[np.ix_(itr, c)], Y[itr], A.steps, wsub(itr))
    s = X[np.ix_(ite, c)].astype(np.float64) @ cnt.astype(np.float64)
    return task, cnt, auc(s, Y[ite], wsub(ite))


CACHE = {}
POOL = None


def key(cols, mk):
    return (tuple(sorted(set(cols))), mk)


def run(keys, label):
    todo = [k for k in dict.fromkeys(keys) if k not in CACHE]
    if not todo:
        return
    frac = {"all": 1.0, "o": 0.5, "i": 0.25}
    todo.sort(key=lambda k: -len(k[0]) * frac[k[1][0]])
    t0 = time.time(); n = len(todo); step = max(1, n // 20)
    print(f"[{label}] {n} Caruana fits on {min(A.jobs, n)} processes", flush=True)
    it = POOL.imap_unordered(work, todo, chunksize=1) if POOL else map(work, todo)
    for i, (k, cnt, a) in enumerate(it, 1):
        CACHE[k] = (cnt, a)
        if i % step == 0 or i == n:
            el = time.time() - t0
            print(f"  {i}/{n}  {el / 60:.1f} min elapsed, ~{el / i * (n - i) / 60:.1f} min left", flush=True)


def A_(cols, mk):
    return CACHE[key(cols, mk)][1]


def steps_of(cols, mk, col):
    k = key(cols, mk); return int(CACHE[k][0][k[0].index(col)])


def se_rep(D):  # D: (reps, 2) fold values; SE of the mean from the spread of per-rep means
    m = np.asarray(D, float).mean(1)
    return float(m.std(ddof=1) / math.sqrt(len(m))) if len(m) > 1 else float("nan")


def passes(d):
    return d.mean() >= A.bar and (d > 0).sum() >= math.ceil(0.75 * len(d))


if __name__ == "__main__":
    if A.jobs > 1:
        POOL = mp.get_context("fork").Pool(A.jobs)
    OF = [("o", r, h) for r in range(A.reps) for h in (0, 1)]
    IFs = {(r, h): [("i", r, h, i, g) for i in range(A.inner_reps) for g in (0, 1)] for r in range(RN) for h in (0, 1)}

    # ---- phase 1: everything that does not depend on a selection
    keys = []
    for mk in OF:
        keys.append(key(B, mk)); keys += [key(B + (CI(j),), mk) for j in range(NC)]
        if A.null:
            keys += [key(B + (NI(j),), mk) for j in range(NC)]
        if not A.no_joint:
            keys.append(key(JOINT, mk))
    for fl in IFs.values():
        for mk in fl:
            keys.append(key(B, mk)); keys += [key(B + (CI(j),), mk) for j in range(NC)]
    if not A.no_joint:
        keys.append(key(JOINT, ("all",)))
    run(keys, "phase 1: single, null, joint, inner gates")

    # ---- (a) single paired gates
    base_o = np.array([[A_(B, ("o", r, h)) for h in (0, 1)] for r in range(A.reps)])

    # ---- (d) bag-of-inner-halves weights for the base set (no extra fits: the inner base fits exist from phase 1)
    BAG, bag_summ = None, []
    if A.bag_weights:
        bagD, fixD = np.zeros((RN, 2)), np.zeros((RN, 2))
        for r in range(RN):
            for h in (0, 1):
                _, te = ev_masks(("o", r, h)); ite = np.flatnonzero(np.repeat(te, 10))
                wi = np.mean([CACHE[key(B, mk)][0] for mk in IFs[(r, h)]], 0)
                bagD[r, h] = auc(X[np.ix_(ite, list(B))].astype(np.float64) @ wi, Y[ite], wsub(ite)) - base_o[r, h]
                fixD[r, h] = auc(fixed_blend[ite], Y[ite], wsub(ite)) - base_o[r, h]
        w_out = np.mean([CACHE[key(B, mk)][0] for mk in OF], 0)
        w_in = np.mean([CACHE[key(B, mk)][0] for fl in IFs.values() for mk in fl], 0)
        BAG = (bagD, fixD)
        print("\n(d) base-set weights, scored on the outer test halves (reps 0-%d):" % (RN - 1))
        for nm_, Dm in (("bag-of-inner weights minus fit-on-train (base)", bagD),
                        ("fixed pool/kept weights minus fit-on-train (base)", fixD),
                        ("bag-of-inner minus fixed weights (base)", bagD - fixD)):
            bag_summ.append(dict(metric=nm_, mean=Dm.mean(), se=se_rep(Dm), pos=int((Dm > 0).sum()), n=Dm.size, note=""))
            print(f"  {nm_:50s} {Dm.mean():+9.5f}  SE {se_rep(Dm):.5f}  {int((Dm > 0).sum())}/{Dm.size} > 0")
        tot_w = sum(base_w)
        bagw = {base_names[i]: dict(outer_train_mean_steps=round(float(w_out[i]), 3),
                                    inner_mean_steps=round(float(w_in[i]), 3),
                                    fixed_share_x48=round(float(base_w[i] / tot_w * A.steps), 3)) for i in range(NB)}
        print("  mean steps/%d over the outer train halves: %s" % (A.steps, {k: v["outer_train_mean_steps"]
                                                                      for k, v in bagw.items() if v["outer_train_mean_steps"]}))
        stem_ = re.sub(r"\.tsv$", "", A.out)
        os.makedirs(os.path.dirname(A.out) or ".", exist_ok=True)
        json.dump(dict(steps=A.steps, outer_folds=len(OF), inner_folds_per_outer=2 * A.inner_reps, columns=bagw),
                  open(f"{stem_}.bagw.json", "w"), indent=1)
        print(f"  wrote {stem_}.bagw.json")
        if NC == 0:
            pd.DataFrame(bag_summ).to_csv(f"{stem_}.summary.tsv", sep="\t", index=False, float_format="%.6g")
            print(f"no candidates: wrote {stem_}.summary.tsv (bag rider only)")
            if POOL:
                POOL.close(); POOL.join()
            sys.exit(0)

    D =np.array([[[A_(B + (CI(j),), ("o", r, h)) for h in (0, 1)] for r in range(A.reps)] for j in range(NC)]) - base_o
    WS = np.array([np.mean([steps_of(B + (CI(j),), mk, CI(j)) for mk in OF]) for j in range(NC)])
    ND = (np.array([[[A_(B + (NI(j),), ("o", r, h)) for h in (0, 1)] for r in range(A.reps)] for j in range(NC)])
          - base_o) if A.null else None

    # ---- (b) nested selection
    nf = [(r, h) for r in range(RN) for h in (0, 1)]
    inner_d = {}  # (fold, j) -> inner deltas over the inner folds
    for fo in nf:
        for j in range(NC):
            inner_d[fo, j] = np.array([A_(B + (CI(j),), mk) - A_(B, mk) for mk in IFs[fo]])
    sel_any, sel_pass = {}, {}
    for fo in nf:
        means = np.array([inner_d[fo, j].mean() for j in range(NC)])
        sel_any[fo] = int(np.argmax(means))
        ok = [j for j in range(NC) if passes(inner_d[fo, j])]
        sel_pass[fo] = max(ok, key=lambda j: means[j]) if ok else None
    NA_out = np.array([[D[sel_any[(r, h)], r, h] for h in (0, 1)] for r in range(RN)])
    NA_in = np.array([[inner_d[(r, h), sel_any[(r, h)]].mean() for h in (0, 1)] for r in range(RN)])
    NP_out = np.array([[D[sel_pass[(r, h)], r, h] if sel_pass[(r, h)] is not None else 0.0 for h in (0, 1)]
                       for r in range(RN)])
    NP_in = np.array([[inner_d[(r, h), sel_pass[(r, h)]].mean() if sel_pass[(r, h)] is not None else 0.0
                       for h in (0, 1)] for r in range(RN)])

    greedy = None
    if A.nested_mode == "greedy":
        S = {fo: [] for fo in nf}; gain = {fo: 0.0 for fo in nf}; active = set(nf)
        for rnd in range(A.greedy_max):
            if not active:
                break
            ks = []
            for fo in active:
                cur = B + tuple(CI(j) for j in S[fo])
                for mk in IFs[fo]:
                    ks.append(key(cur, mk)); ks += [key(cur + (CI(j),), mk) for j in range(NC) if j not in S[fo]]
            run(ks, f"greedy round {rnd + 1} ({len(active)} outer folds active)")
            for fo in list(active):
                cur = B + tuple(CI(j) for j in S[fo]); best = None
                for j in range(NC):
                    if j in S[fo]:
                        continue
                    d = np.array([A_(cur + (CI(j),), mk) - A_(cur, mk) for mk in IFs[fo]])
                    if passes(d) and (best is None or d.mean() > best[1]):
                        best = (j, d.mean())
                if best is None:
                    active.discard(fo)
                else:
                    S[fo].append(best[0]); gain[fo] += best[1]
        ks = [key(B + tuple(CI(j) for j in S[fo]), ("o",) + fo) for fo in nf if S[fo]]
        run(ks, "greedy outer refits")
        G_out = np.array([[A_(B + tuple(CI(j) for j in S[(r, h)]), ("o", r, h)) - base_o[r, h] if S[(r, h)] else 0.0
                           for h in (0, 1)] for r in range(RN)])
        G_in = np.array([[gain[(r, h)] for h in (0, 1)] for r in range(RN)])
        greedy = (S, G_out, G_in)

    # ---- (c) joint
    if not A.no_joint:
        JD = np.array([[A_(JOINT, ("o", r, h)) for h in (0, 1)] for r in range(A.reps)]) - base_o
        JS = np.array([[steps_of(JOINT, mk, CI(j)) for mk in OF] for j in range(NC)])  # (NC, 2R)
        JB = np.array([[steps_of(JOINT, mk, c) for mk in OF] for c in B])
        full_w = CACHE[key(JOINT, ("all",))][0]

    # ---------------------------------------------------------------- report
    nF = 2 * A.reps; hr = min(2, A.reps)
    alone = [auc(v, Y, WV) for v in ccols]; rho = [within_spearman(v, fixed_blend) for v in ccols]
    order = np.argsort(-D.reshape(NC, -1).mean(1))
    hdr = (f"{'candidate':30s} {'alone':>7s} {'rho':>6s} | {'single d':>9s} {'SE':>8s} {'>0':>6s} | {'house2x2':>9s} {'k':>3s}"
           f" {'w/48':>5s} |" + (f" {'null d':>9s} |" if A.null else "")
           + f" {'inner d':>9s} {'sel':>5s} {'selP':>5s}" + (f" {'grdy':>5s}" if greedy else "")
           + (f" | {'joint w':>7s} {'nz':>5s} {'full':>4s}" if not A.no_joint else ""))
    print("\n" + hdr + "\n" + "-" * len(hdr))
    rows_out = []
    for j in order:
        d = D[j]; hd = d[:hr].ravel()
        nin = np.mean([inner_d[fo, j].mean() for fo in nf])
        s_any = sum(sel_any[fo] == j for fo in nf); s_pass = sum(sel_pass[fo] == j for fo in nf)
        s_g = sum(j in greedy[0][fo] for fo in nf) if greedy else None
        rec = dict(name=cnames[j], va=cpaths[j], rows=crows[j], alone=alone[j], rho_within=rho[j],
                   single_d=d.mean(), single_se=se_rep(d), single_pos=int((d > 0).sum()), n_folds=nF,
                   house_d=hd.mean(), house_k=int((hd > 0).sum()), house_n=len(hd), cand_steps=WS[j],
                   null_d=ND[j].mean() if A.null else np.nan, nest_inner_d=nin, nest_sel_any=s_any,
                   nest_sel_pass=s_pass, nest_folds=len(nf), greedy_sel=s_g if greedy else np.nan)
        if not A.no_joint:
            rec.update(joint_steps=JS[j].mean(), joint_nz=float((JS[j] > 0).mean()), fullval_joint_steps=int(full_w[NB + j]))
        rows_out.append(rec)
        line = (f"{cnames[j][:30]:30s} {alone[j]:7.5f} {rho[j]:6.3f} | {d.mean():+9.5f} {se_rep(d):8.5f} "
                f"{int((d > 0).sum()):>3d}/{nF:<2d} | {hd.mean():+9.5f} {int((hd > 0).sum())}/{len(hd)} {WS[j]:5.1f} |"
                + (f" {ND[j].mean():+9.5f} |" if A.null else "")
                + f" {nin:+9.5f} {s_any:>2d}/{len(nf):<2d} {s_pass:>2d}/{len(nf):<2d}" + (f" {s_g:>2d}/{len(nf):<2d}" if greedy else "")
                + (f" | {JS[j].mean():7.2f} {(JS[j] > 0).mean():5.2f} {int(full_w[NB + j]):4d}" if not A.no_joint else ""))
        print(line)
    print("  single d = base+cand vs base over %d outer halves (%d reps x 2), SE across reps; house2x2 = reps 0-1 "
          "(= box/gate.py folds); inner d = mean inner delta on outer train halves; sel/selP = outer folds where the "
          "nested rule picked it (best-any / best-passing); joint w = mean Caruana steps/%d in the joint fit, nz = share "
          "of folds with weight, full = in-sample full-val joint steps." % (nF, A.reps, A.steps))

    summ = list(bag_summ)

    def srow(name, Dm, extra=""):
        Dm = np.asarray(Dm, float)
        summ.append(dict(metric=name, mean=Dm.mean(), se=se_rep(Dm), pos=int((Dm > 0).sum()), n=Dm.size, note=extra))
        print(f"  {name:42s} {Dm.mean():+9.5f}  SE {se_rep(Dm):.5f}  {int((Dm > 0).sum())}/{Dm.size} > 0  {extra}")

    print(f"\nsummary (base outer-half AUC mean {base_o.mean():.5f}; nested on reps 0-{RN - 1}, {len(nf)} outer folds, "
          f"{2 * A.inner_reps} inner folds each)")
    jb = int(order[0])
    srow("best single by (a), optimistic", D[jb], cnames[jb])
    srow("nested best-any: outer (honest)", NA_out)
    srow("nested best-any: inner (optimistic)", NA_in)
    srow("nested best-any: optimism inner-outer", NA_in - NA_out)
    srow("nested best-pass: outer (honest)", NP_out, f"{sum(v is not None for v in sel_pass.values())}/{len(nf)} folds selected")
    srow("nested best-pass: inner (optimistic)", NP_in)
    srow("nested best-pass: optimism inner-outer", NP_in - NP_out)
    srow("best-of-(a) minus nested best-pass outer", D[jb][:RN] - NP_out)
    if greedy:
        S, G_out, G_in = greedy
        sz = np.mean([len(S[fo]) for fo in nf])
        srow("nested greedy: outer (honest)", G_out, f"mean set size {sz:.2f}")
        srow("nested greedy: inner summed (optimistic)", G_in)
        srow("nested greedy: optimism inner-outer", G_in - G_out)
    if A.null:
        srow("null: max_j of null mean (chance best-of-N)", np.full((1, 2), ND.reshape(NC, -1).mean(1).max()),
             cnames[int(np.argmax(ND.reshape(NC, -1).mean(1)))])
        srow("null: per-fold max_j null delta", ND.max(0))
    if not A.no_joint:
        srow("joint (base + all candidates) vs base", JD)
        srow("joint minus nested best-pass outer", JD[:RN] - NP_out)
        srow("joint minus nested best-any outer", JD[:RN] - NA_out)
        print("  joint mean steps/%d, base columns: %s" % (A.steps, {base_names[c]: round(float(JB[i].mean()), 2)
                                                             for i, c in enumerate(B) if JB[i].mean() > 0}))
        print("  joint mean steps/%d, candidates: %s" % (A.steps, {cnames[j]: round(float(JS[j].mean()), 2)
                                                             for j in range(NC) if JS[j].mean() > 0}))
        print("  full-val joint weights (in-sample, for reference only): %s"
              % {([*base_names, *cnames])[i]: int(w) for i, w in enumerate(full_w) if w})

    # ---------------------------------------------------------------- files
    stem = re.sub(r"\.tsv$", "", A.out)
    os.makedirs(os.path.dirname(A.out) or ".", exist_ok=True)
    pd.DataFrame(rows_out).to_csv(A.out, sep="\t", index=False, float_format="%.6g")
    pd.DataFrame(summ).to_csv(f"{stem}.summary.tsv", sep="\t", index=False, float_format="%.6g")
    fr = []
    for r in range(A.reps):
        for h in (0, 1):
            rec = dict(rep=r, half=h, base_auc=base_o[r, h])
            for j in range(NC):
                rec[f"d_{cnames[j]}"] = D[j, r, h]
            if A.null:
                rec["null_max"] = ND[:, r, h].max()
            if not A.no_joint:
                rec["joint_d"] = JD[r, h]
            if r < RN:
                rec["nest_any"] = cnames[sel_any[(r, h)]]; rec["nest_any_out"] = NA_out[r, h]; rec["nest_any_in"] = NA_in[r, h]
                rec["nest_pass"] = cnames[sel_pass[(r, h)]] if sel_pass[(r, h)] is not None else ""
                rec["nest_pass_out"] = NP_out[r, h]; rec["nest_pass_in"] = NP_in[r, h]
                if BAG is not None:
                    rec["bag_minus_fit"] = BAG[0][r, h]; rec["fixed_minus_fit"] = BAG[1][r, h]
                if greedy:
                    rec["greedy_set"] = ",".join(cnames[j] for j in greedy[0][(r, h)])
                    rec["greedy_out"] = greedy[1][r, h]; rec["greedy_in"] = greedy[2][r, h]
            fr.append(rec)
    pd.DataFrame(fr).to_csv(f"{stem}.folds.tsv", sep="\t", index=False, float_format="%.6g")
    print(f"\nwrote {A.out}, {stem}.summary.tsv, {stem}.folds.tsv")

    if A.gate_log:
        new = not os.path.exists(A.gate_log)
        with open(A.gate_log, "a") as fh:
            if new:
                fh.write("time\tname\tval\talone\trho_within\tpool_val\tverdict\n")
            for rec in rows_out:
                v = ("WEIGHTED(B10) " if WV is not None else "") + (f"NESTED single {rec['single_d']:+.5f} SE {rec['single_se']:.5f} ({rec['single_pos']}/{nF}), "
                     f"selP {rec['nest_sel_pass']}/{len(nf)}" + (f", joint w {rec['joint_steps']:.1f}" if not A.no_joint else ""))
                fh.write(f"{time.strftime('%m-%d %H:%M')}\t{rec['name']}\t{rec['va']}\t{rec['alone']:.5f}\t"
                         f"{rec['rho_within']:.3f}\t{pool_val:.5f}\t{v}\n")
        print(f"appended {len(rows_out)} NESTED lines to {A.gate_log}")
    if POOL:
        POOL.close(); POOL.join()
