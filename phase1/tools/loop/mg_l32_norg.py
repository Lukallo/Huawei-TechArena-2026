#!/usr/bin/env python3
"""L32: licence-safe fallback FOR LUKA'S DECISION ONLY (not for autokeep, not for upload by the box, not a team file).

r6_rg pool MINUS every Russ-YANG-derived column + box/kept.json MINUS the Russ-YANG-derived kept families, refit honestly
(Caruana on outer train halves, scored on the test halves), plus a nested greedy over every box/gate_log.tsv val file
against that base to re-admit families that were absorbed while rglgb / rgxe were present. Weights only, no model fitting.

Run from the BOX repo root (reads adx/pool_rg/, box/kept.json, box/gate_log.tsv, data/train.npz, data/eval.npz):

  python tools/loop/mg_l32_norg.py [--lenient] [--reps 20] [--nested-reps 10] [--greedy-max 6] [--jobs 48] [--smoke]

Drop lists (regex, re.search on column / family / candidate names):
  strict (default) : rglgb, tsfx24g (README: carries rglgb columns), rgxe, rggen
  --lenient        : rglgb, rgxe, rggen                  (--drop overrides both)
  (mg_l19_pick.py --norg-drop already matches KEPT names too: its keep_idx filter runs over pool + kept names.)
Candidates for re-admission: every gate_log line (PASS and FAIL), dedup by real val path, minus kept files, minus names
matching the drop list or --exclude-cands (default: other teams' J6 code riaz_/atu/h1di_), minus *_raw* / smoke files,
minus files without a resolvable eval file (they could not enter the CSV; listed in the report; --allow-no-ev keeps them).
Steps:
  1. <work>/pool_norg.json (pool weights minus drops) + <work>/kept_norg.json (kept minus drops); box/kept.json is only read.
  2. mg_gate_nested.py --nested-mode greedy, base = pool_norg + kept_norg, candidates as above -> <work>/nested_readmit.tsv.
     Re-admitted = families the nested greedy picked in >= --adopt-frac of the nested outer folds (default 0.75 = 15/20).
  3. Honest held-out (same outer event halves as mg_gate_nested: default_rng(seed), sequential; reps 0-1 = box/gate.py's):
     Caruana-S fit on each outer train half, AUC on the test half, for: r7 (pool + all kept = the r7joint refit set),
     norg (base), norg_adm (base + re-admitted), poolfit (pool refit); r6_rg = fixed pool weights (the uploaded file).
     Paired deltas per fold, mean +- SE across reps, folds > 0. norg_adm carries the (small) optimism of choosing the
     re-admitted set on all folds; the honest re-admission value is the nested greedy outer delta (step 2).
  4. Full-val Caruana-S over norg_adm -> eval columns -> box_norg[_lenient]_LUKA_DECISION_ONLY.csv (rowid order of
     submission_r6_rg.csv, values rank/(n+1) in (0,1)). Eval-mapping guard for every re-admitted family: rank corr with
     the base fixed blend on eval vs on val; |diff| > --ev-tol = STOP (no CSV unless --force-ev).
  5. Paired public/private SE (L19 formulas, B row masks at 30%) of the full-val refit blends: norg_adm vs r7 refit and vs
     r6_rg fixed, so Luka sees whether the board can resolve the licence cost.
Outputs: box/l32_norg[_lenient]_LUKA_DECISION_ONLY.md, the CSV + a .NOTICE.txt next to it, <work>/ (jsons, lists, TSVs).
--smoke: mg_gate_nested --smoke (2 candidates, 2 reps, 16 steps), 2 reps / 16 steps here, B = 20, every output under
<work>_smoke/ with _smoke names (the smoke CSV is written there, to exercise the eval mapping).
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mg_l18_kept_honest import (EVAL_PRIVATE, EVAL_PUBLIC, NESTED, Box, auc, caruana, name_of,  # noqa: E402
                                read_gate_log, real, resolve_rows, run_logged, smoke_name, summary_of)

BANNER = ("FOR LUKA'S DECISION ONLY -- licence-safe fallback (no Russ-YANG-derived columns). NOT for autokeep, NOT for "
          "box/kept.json, NOT to be uploaded by the box or any agent, not a team file.")
STRICT, LENIENT = "rglgb,tsfx24g,rgxe,rggen", "rglgb,rgxe,rggen"

ap = argparse.ArgumentParser()
ap.add_argument("--pool", default="adx/pool_rg/pool_r6_rg.npz")
ap.add_argument("--kept", default="box/kept.json")
ap.add_argument("--gate-log", default="box/gate_log.tsv")
ap.add_argument("--train", default="data/train.npz")
ap.add_argument("--eval", default="data/eval.npz")
ap.add_argument("--rows-default", default="data/s4_Rva.npy")
ap.add_argument("--ev-rows-default", default="data/final_Rev.npy")
ap.add_argument("--lenient", action="store_true")
ap.add_argument("--drop", help=f"comma list of regexes (default strict {STRICT}; --lenient {LENIENT})")
ap.add_argument("--exclude-cands", default="^riaz_,^atu,^h1di_", help="comma regexes on candidate names to skip")
ap.add_argument("--ev-map", help="file with lines 'name ev_path[,more] ev_rows' overriding the eval-file lookup")
ap.add_argument("--allow-no-ev", action="store_true")
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--nested-reps", type=int, default=10)
ap.add_argument("--inner-reps", type=int, default=2)
ap.add_argument("--greedy-max", type=int, default=6)
ap.add_argument("--adopt-frac", type=float, default=0.75)
ap.add_argument("--steps", type=int, default=48)
ap.add_argument("--bar", type=float, default=5e-5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--B", type=int, default=400)
ap.add_argument("--ev-tol", type=float, default=0.03)
ap.add_argument("--force-ev", action="store_true")
ap.add_argument("--skip-nested", action="store_true", help="reuse an existing <work>/nested_readmit.tsv")
ap.add_argument("--r7-csv", default="box_r7joint_refit.csv")
ap.add_argument("--work", default="box/work/l32")
ap.add_argument("--out-csv")
ap.add_argument("--out-md")
ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
ap.add_argument("--python", default=sys.executable)
ap.add_argument("--smoke", action="store_true")
A = ap.parse_args()
TAG = "_lenient" if A.lenient else ""
DROPS = [d for d in (A.drop or (LENIENT if A.lenient else STRICT)).split(",") if d]
EXCL = [x for x in A.exclude_cands.split(",") if x]
A.work = A.work.rstrip("/") + TAG
A.out_csv = A.out_csv or f"box_norg{TAG}_LUKA_DECISION_ONLY.csv"
A.out_md = A.out_md or f"box/l32_norg{TAG}_LUKA_DECISION_ONLY.md"
if A.smoke:
    A.work += "_smoke"; A.reps, A.steps, A.B = 2, 16, 20
    A.out_csv = os.path.join(A.work, os.path.basename(A.out_csv).replace(".csv", "_smoke.csv"))
    A.out_md = os.path.join(A.work, os.path.basename(A.out_md).replace(".md", "_smoke.md"))
W = A.work
os.makedirs(W, exist_ok=True)
for p in (A.out_csv, A.out_md, f"{W}/kept_norg.json", f"{W}/pool_norg.json"):
    assert real(p) != real(A.kept), "refusing to write over box/kept.json"
dropped_by = lambda nm: any(re.search(d, nm) for d in DROPS)
print("=" * 100 + "\n" + BANNER + "\n" + "=" * 100, flush=True)
print(f"drop list ({'lenient' if A.lenient else 'strict'}): {DROPS}", flush=True)

# ================================================================ 1. norg base files
box = Box(A.pool, train=A.train, eval_npz=A.eval)
Y, N = box.Y, box.N
kept = json.load(open(A.kept)) if os.path.exists(A.kept) else []
pool_norg = {k: w for k, w in box.W.items() if not dropped_by(k)}
kept_norg = [f for f in kept if not dropped_by(f["name"])]
drop_pool = [k for k in box.W if k not in pool_norg]; drop_kept = [f["name"] for f in kept if f not in kept_norg]
for d in DROPS:
    if not any(re.search(d, k) for k in list(box.W) + [f["name"] for f in kept]):
        print(f"  [warn] drop token {d!r} matches no pool column or kept family", flush=True)
json.dump({"weights": pool_norg, "note": BANNER, "dropped": drop_pool}, open(f"{W}/pool_norg.json", "w"), indent=1)
json.dump(kept_norg, open(f"{W}/kept_norg.json", "w"), indent=1)
print(f"pool columns dropped {drop_pool}, kept families dropped {drop_kept}; base = {list(pool_norg)} + "
      f"{[f['name'] for f in kept_norg]} (box/kept.json only read)", flush=True)


# ================================================================ 2. candidates from the gate log (+ eval-file lookup)
def ev_rows_for(ev, d0, stem):
    n = np.load(ev.split(",")[0], mmap_mode="r").size
    dirs = list(dict.fromkeys([os.path.dirname(ev), d0, os.path.dirname(os.path.dirname(ev))]))
    tries = [resolve_rows(ev, stem, suffix="_Rev.npy", dirs=dirs)]
    tries += [os.path.join(d, f) for d in dirs for f in ("final_Rev.npy", "pool_Rev.npy")]
    for d in dirs:                                       # a lone *_Rev.npy in the eval dir (e.g. mg_l1_Rev.npy)
        g = sorted(glob.glob(os.path.join(d, "*_Rev.npy")))
        if len(g) == 1:
            tries.append(g[0])
    tries.append(A.ev_rows_default)
    for t in dict.fromkeys(x for x in tries if x):
        if os.path.exists(t) and np.load(t, mmap_mode="r").size == n:
            return t
    return None


EVMAP = {}
if A.ev_map:
    for line in open(A.ev_map):
        t = line.split("#")[0].split()
        if len(t) >= 3:
            EVMAP[t[0]] = (t[1], t[2])


def find_ev(nm, va):
    if nm in EVMAP:
        return EVMAP[nm]
    d0, st = os.path.dirname(va) or ".", name_of(va)
    bases = list(dict.fromkeys([st, nm, re.sub(r"_re\d*$", "", nm)]))
    pats = [p for b in bases for p in (os.path.join(d0, "l1", f"{b}_ev.npy"), os.path.join(d0, f"{b}_ev.npy"),
                                       os.path.join(d0, f"ev_{b}.npy"))]
    hits = [p for p in pats if os.path.exists(p)]
    rv = real(va)
    if not hits and "/jobs/" in rv:                       # finals written by a sibling worktree (mg_l1b: m1 val, m2 ev)
        pre, post = rv.split("/jobs/", 1)
        rel = os.path.dirname(post.split("/", 1)[1]) if "/" in post else ""
        for b in bases:
            hits += sorted(glob.glob(os.path.join(pre, "jobs", "*", rel, "l1", f"{b}_ev.npy")))
    for ev in dict.fromkeys(hits):
        rows = ev_rows_for(ev, d0, st)
        if rows:
            return ev, rows
    return None


glog = read_gate_log(A.gate_log)
kept_real = {real(f["val"]) for f in kept}
cands, skipped, seen, used = [], [], set(), {f["name"] for f in kept} | set(box.W)
for _, r in glog.iterrows():
    va, nm = str(r["val"]), re.sub(r"_re\d*$", "", str(r["name"]))
    if not os.path.exists(va):
        skipped.append((nm, "val file missing")); continue
    rp = real(va)
    if rp in seen:
        continue
    seen.add(rp)
    why = ("kept" if rp in kept_real else "drop list (Russ-YANG)" if dropped_by(nm) or dropped_by(name_of(va))
           else "--exclude-cands" if any(re.search(x, nm) for x in EXCL) else "raw/smoke" if re.search(r"_raw|smoke", nm)
           else None)
    if why:
        skipped.append((nm, why)); continue
    rows = resolve_rows(va, name_of(va)) or resolve_rows(va, nm) or A.rows_default
    try:
        n_rows = np.load(rows, mmap_mode="r").size
        assert n_rows == np.load(va, mmap_mode="r").size, f"{n_rows} rows vs val length"
    except Exception as e:  # noqa: BLE001
        skipped.append((nm, f"row file {rows}: {e}")); continue
    ev = find_ev(nm, va)
    if ev is None and not A.allow_no_ev:
        skipped.append((nm, "no eval file found (would not enter the CSV; give --ev-map)")); continue
    k, b0 = 2, nm
    while nm in used:
        nm = f"{b0}_dup{k}"; k += 1   # no "#": cands.txt treats it as a comment (box smoke IndexError)
    used.add(nm)
    cands.append(dict(name=nm, val=va, val_rows=rows, ev=ev[0] if ev else "", ev_rows=ev[1] if ev else ""))
with open(f"{W}/cands.txt", "w") as fh:
    fh.write("# name va rows  (L32: gate_log val files vs the norg base; LUKA_DECISION_ONLY)\n")
    fh.writelines(f"{c['name']} {c['val']} {c['val_rows']}\n" for c in cands)
pd.DataFrame(cands).to_csv(f"{W}/cands_ev.tsv", sep="\t", index=False)
pd.DataFrame(skipped, columns=["name", "why"]).to_csv(f"{W}/cands_skipped.tsv", sep="\t", index=False)
print(f"{len(cands)} candidates (eval files resolved: {sum(bool(c['ev']) for c in cands)}); skipped {len(skipped)} "
      f"(see {W}/cands_skipped.tsv)", flush=True)
CANDD = {c["name"]: c for c in cands}

# ================================================================ 3. nested greedy re-admission vs the norg base
out_n = f"{W}/nested_readmit.tsv"
if cands and not A.skip_nested:
    run_logged([A.python, "-u", NESTED, "--pool", A.pool, "--pool-json", f"{W}/pool_norg.json", "--kept",
                f"{W}/kept_norg.json", "--cands", f"{W}/cands.txt", "--train", A.train, "--rows-default", A.rows_default,
                "--reps", str(A.reps), "--nested-reps", str(min(A.reps, A.nested_reps)), "--inner-reps",
                str(A.inner_reps), "--nested-mode", "greedy", "--greedy-max", str(A.greedy_max), "--bar", str(A.bar),
                "--steps", str(A.steps), "--jobs", str(A.jobs), "--out", out_n] + (["--smoke"] if A.smoke else []),
               f"{W}/nested_readmit.log")
nf = smoke_name(out_n) if A.smoke else out_n
TN = pd.read_csv(nf, sep="\t") if os.path.exists(nf) else pd.DataFrame()
SN = summary_of(re.sub(r"\.tsv$", "", nf))
adopted = []
if not TN.empty:
    TN["sel_frac"] = TN["greedy_sel"] / TN["nest_folds"]
    for _, r in TN.sort_values("sel_frac", ascending=False).iterrows():
        if r["sel_frac"] >= A.adopt_frac and r["name"] in CANDD:
            if CANDD[r["name"]]["ev"]:
                adopted.append(r["name"])
            else:
                print(f"  [warn] {r['name']} re-admitted but has no eval file: left out of the CSV", flush=True)
print(f"re-admitted (nested greedy >= {A.adopt_frac:.0%} of outer folds): {adopted or 'none'}", flush=True)

# ================================================================ 4. honest held-out comparison (same outer halves)
PC, KC = box.pool_cols("va"), box.kept_cols(kept, "va")
COLS = {**PC, **KC}
for nm in adopted:
    COLS[nm] = (box.va_col(CANDD[nm]["val"], CANDD[nm]["val_rows"]), 4.0)
NAMES = list(COLS)
X = np.column_stack([COLS[k][0] for k in NAMES]).astype(np.float32)
IX = {k: i for i, k in enumerate(NAMES)}
SETS = {"r7": list(PC) + list(KC), "poolfit": list(PC),
        "norg": [k for k in list(PC) + list(KC) if not dropped_by(k)]}
SETS["norg_adm"] = SETS["norg"] + adopted
FIX_R6 = Box.blend(PC)                                  # r6_rg as uploaded (fixed pool weights)
FIX_R7 = Box.blend({**PC, **KC})
FIX_NORG = Box.blend({k: COLS[k] for k in SETS["norg"]})
NE = N // 10
_rng = np.random.default_rng(A.seed)                     # = mg_gate_nested HALVES: reps 0-1 are box/gate.py's folds
HALVES = [_rng.random(NE) < 0.5 for _ in range(A.reps)]


def fit(task):
    s, r, h = task
    c = [IX[k] for k in SETS[s]]
    if r < 0:
        return task, caruana(X[:, c], Y, A.steps), float("nan")
    tr = np.repeat(HALVES[r] if h == 0 else ~HALVES[r], 10); itr, ite = np.flatnonzero(tr), np.flatnonzero(~tr)
    w = caruana(X[np.ix_(itr, c)], Y[itr], A.steps)
    return task, w, auc(X[np.ix_(ite, c)].astype(np.float64) @ w, Y[ite])


tasks = [(s, r, h) for s in SETS for r in range(A.reps) for h in (0, 1)] + [(s, -1, 0) for s in ("r7", "norg_adm")]
tasks.sort(key=lambda t: (t[1] >= 0, -len(SETS[t[0]])))  # full-val fits first (largest)
t0 = time.time()
print(f"[held-out] {len(tasks)} Caruana-{A.steps} fits on {min(A.jobs, len(tasks))} processes", flush=True)
if A.jobs > 1:
    with mp.get_context("fork").Pool(min(A.jobs, len(tasks))) as P:
        R = {t: (w, a) for t, w, a in P.imap_unordered(fit, tasks, chunksize=1)}
else:
    R = {t: (w, a) for t, w, a in map(fit, tasks)}
print(f"  done in {(time.time() - t0) / 60:.1f} min", flush=True)
F = {s: np.array([[R[(s, r, h)][1] for h in (0, 1)] for r in range(A.reps)]) for s in SETS}
te_masks = [[np.repeat(~HALVES[r] if h == 0 else HALVES[r], 10) for h in (0, 1)] for r in range(A.reps)]
F["r6_fixed"] = np.array([[auc(FIX_R6[m], Y[m]) for m in row] for row in te_masks])
F["r7_fixed"] = np.array([[auc(FIX_R7[m], Y[m]) for m in row] for row in te_masks])
F["norg_fixed"] = np.array([[auc(FIX_NORG[m], Y[m]) for m in row] for row in te_masks])


def se_rep(D):
    m = np.asarray(D, float).mean(1)
    return float(m.std(ddof=1) / math.sqrt(len(m))) if len(m) > 1 else float("nan")


PAIRS = [("norg_adm", "r7", "licence cost: norg + re-admitted vs r7joint refit set (both refit)"),
         ("norg", "r7", "licence cost without re-admission"),
         ("norg_adm", "norg", "re-admission (optimistic: set chosen on all folds; honest = nested outer)"),
         ("norg_adm", "r6_fixed", "norg + re-admitted (refit) vs r6_rg as uploaded"),
         ("r7", "r6_fixed", "r7joint refit set vs r6_rg as uploaded (reference)"),
         ("norg_fixed", "r7_fixed", "fixed weights: norg vs r7joint (L19 norg_fixed analogue)"),
         ("r7", "r7_fixed", "refit vs fixed, r7joint set (cf. refit_write +0.00021)")]
HO = []
for a, b, lab in PAIRS:
    D = F[a] - F[b]
    HO.append(dict(A=a, B=b, what=lab, mean=D.mean(), se=se_rep(D), pos=int((D > 0).sum()), n=D.size))
pd.DataFrame(HO).to_csv(f"{W}/heldout{'_smoke' if A.smoke else ''}.tsv", sep="\t", index=False, float_format="%.6g")
mean_ho = {s: float(F[s].mean()) for s in F}

# ================================================================ 5. full-val refit -> CSV (+ eval-mapping guard)
w_r7, w_n = R[("r7", -1, 0)][0], R[("norg_adm", -1, 0)][0]
P_R7 = X[:, [IX[k] for k in SETS["r7"]]].astype(np.float64) @ w_r7
P_N = X[:, [IX[k] for k in SETS["norg_adm"]]].astype(np.float64) @ w_n
wts = {k: int(c) for k, c in zip(SETS["norg_adm"], w_n) if c}
w7 = {k: int(c) for k, c in zip(SETS["r7"], w_r7) if c}
print(f"full-val Caruana-{A.steps}: norg_adm {auc(P_N, Y):.5f} {wts}; r7 {auc(P_R7, Y):.5f} {w7}", flush=True)
csv_note, guard, corr_r6, corr_r7 = "not written", [], float("nan"), float("nan")
try:
    EVC = {**box.pool_cols("ev"), **box.kept_cols(kept_norg, "ev")}
    for nm in adopted:
        EVC[nm] = (box.ev_col(CANDD[nm]["ev"], CANDD[nm]["ev_rows"]), 4.0)
    base_ev = Box.blend({k: EVC[k] for k in SETS["norg"]})
    stop = False
    for nm in adopted:
        rv = float(np.corrcoef(COLS[nm][0], FIX_NORG)[0, 1]); re_ = float(np.corrcoef(EVC[nm][0], base_ev)[0, 1])
        bad = abs(re_ - rv) > A.ev_tol or float(np.ptp(EVC[nm][0])) == 0
        stop |= bad
        guard.append(f"| {nm} | `{CANDD[nm]['ev']}` | `{CANDD[nm]['ev_rows']}` | {rv:.4f} | {re_:.4f} | "
                     f"{'STOP' if bad else 'PASS'} |")
    if stop and not A.force_ev:
        raise RuntimeError(f"eval-mapping guard STOP (|eval - val rank corr| > {A.ev_tol}); fix the ev/ev_rows "
                           "files (--ev-map) or rerun with --force-ev after checking by hand")
    pe = sum(EVC[k][0] * float(c) for k, c in zip(SETS["norg_adm"], w_n) if c) / float(w_n.sum())
    corr_r6 = box.write_csv(pe, A.out_csv)
    if os.path.exists(A.r7_csv):
        r7 = pd.read_csv(A.r7_csv)
        if np.array_equal(r7["rowid"].values, box.erid):
            corr_r7 = float(np.corrcoef(rankdata(r7["predicted_probability"]), rankdata(pe))[0, 1])
    open(A.out_csv + ".NOTICE.txt", "w").write(
        BANNER + f"\nWritten {time.strftime('%Y-%m-%d %H:%M')} by tools/loop/mg_l32_norg.py; drop list {DROPS}; "
        f"columns/weights (/{A.steps}): {wts}. Report: {A.out_md}\n")
    csv_note = f"`{A.out_csv}` (+ `.NOTICE.txt`), rank corr vs r6_rg {corr_r6:.4f}, vs `{A.r7_csv}` {corr_r7:.4f}"
except Exception as e:  # noqa: BLE001
    csv_note = f"NOT written: {e}"; print(f"  [csv] {csv_note}", flush=True)

# ================================================================ 6. paired public / private SE (L19 formulas)
FILES = {"norg_adm_refit": P_N, "r7_refit": P_R7, "r6_fixed": FIX_R6}
rng = np.random.default_rng(A.seed)
PUB = {f: np.zeros(A.B) for f in FILES}; PRI = {f: np.zeros(A.B) for f in FILES}; n30 = np.zeros(A.B)
for b in range(A.B):
    m = rng.random(N) < 0.3; n30[b] = m.sum()
    for f, s in FILES.items():
        PUB[f][b] = auc(s[m], Y[m]); PRI[f][b] = auc(s[~m], Y[~m])
N30 = float(n30.mean())
fpc_pub = math.sqrt(N30 / EVAL_PUBLIC) / math.sqrt(0.7); fpc_pri = math.sqrt((N - N30) / EVAL_PRIVATE) / math.sqrt(0.3)
SEP = []
for a, b in (("norg_adm_refit", "r7_refit"), ("norg_adm_refit", "r6_fixed")):
    dp, dq = PUB[a] - PUB[b], PRI[a] - PRI[b]
    SEP.append((a, b, auc(FILES[a], Y) - auc(FILES[b], Y), dp.std(ddof=1) * fpc_pub, dq.std(ddof=1) * fpc_pri))

# ================================================================ report
def g(metric, col="mean"):
    return float(SN.loc[metric, col]) if metric in SN.index else float("nan")


L = [f"# L32 licence-safe fallback ({time.strftime('%Y-%m-%d %H:%M')}{', SMOKE' if A.smoke else ''})", "",
     f"**{BANNER}**", "",
     f"Drop list ({'lenient' if A.lenient else 'strict'}): {DROPS}. Pool columns dropped: {drop_pool}; kept families "
     f"dropped: {drop_kept}. Base: pool {list(pool_norg)} + kept {[f['name'] for f in kept_norg]}.", "",
     "## Honest held-out (Caruana-%d fit on outer train halves, scored on the test halves; %d reps x 2; SE across reps)"
     % (A.steps, A.reps), "", "| A | B | what | mean d | SE | folds > 0 |", "|---|---|---|---|---|---|"]
for h in HO:
    L.append(f"| {h['A']} | {h['B']} | {h['what']} | {h['mean']:+.5f} | {h['se']:.5f} | {h['pos']}/{h['n']} |")
L += ["", "Mean test-half AUC: " + ", ".join(f"{s} {v:.5f}" for s, v in mean_ho.items()), "",
      "## Re-admission (nested greedy vs the norg base, mg_gate_nested.py)", "",
      f"- candidates: {len(cands)} (`{W}/cands.txt`); skipped {len(skipped)} (`{W}/cands_skipped.tsv`)",
      f"- nested greedy outer (HONEST value of re-admission): {g('nested greedy: outer (honest)'):+.5f} SE "
      f"{g('nested greedy: outer (honest)', 'se'):.5f} ({SN.loc['nested greedy: outer (honest)', 'note'] if 'nested greedy: outer (honest)' in SN.index else 'n/a'})",
      f"- nested greedy inner summed (optimistic): {g('nested greedy: inner summed (optimistic)'):+.5f}",
      f"- joint Caruana over base + all candidates vs base: {g('joint (base + all candidates) vs base'):+.5f} SE "
      f"{g('joint (base + all candidates) vs base', 'se'):.5f}",
      f"- **re-admitted (picked in >= {A.adopt_frac:.0%} of the nested outer folds): {adopted or 'none'}**", ""]
if not TN.empty:
    L += ["| candidate | greedy sel | single d vs norg base | SE | folds > 0 | joint w |", "|---|---|---|---|---|---|"]
    for _, r in TN.sort_values(["sel_frac", "single_d"], ascending=False).head(15).iterrows():
        L.append(f"| {r['name']} | {int(r['greedy_sel'])}/{int(r['nest_folds'])} | {r['single_d']:+.5f} | "
                 f"{r['single_se']:.5f} | {int(r['single_pos'])}/{int(r['n_folds'])} | "
                 f"{r.get('joint_steps', float('nan')):.2f} |")
L += ["", f"## File (full-val Caruana-{A.steps} over norg base + re-admitted, in-sample)", "",
      f"- in-sample val: norg_adm {auc(P_N, Y):.5f}, r7 refit {auc(P_R7, Y):.5f} (in-sample numbers carry selection "
      "optimism: quote the held-out table above, not these)",
      f"- weights (/{A.steps}): {wts}", f"- r7 refit weights (/{A.steps}): {w7}", f"- CSV: {csv_note}"]
if guard:
    L += ["", "Eval-mapping guard (rank corr with the norg fixed blend, val vs eval):", "",
          "| family | ev | ev rows | val corr | eval corr | verdict |", "|---|---|---|---|---|---|"] + guard
L += ["", f"## Paired public / private SE (B = {A.B} row masks at 30%; L19 formulas; full-val refit blends)", "",
      "| A | B | full-val d (in-sample) | SE public | SE private |", "|---|---|---|---|---|"]
L += [f"| {a} | {b} | {d:+.5f} | {sp:.5f} | {sq:.5f} |" for a, b, d, sp, sq in SEP]
L += ["", "Read: the licence cost is the norg_adm - r7 held-out line; the board resolves it only if it exceeds ~2 x SE "
      "public. Lenient list: rerun with --lenient; write it as a second file only if it beats strict by > +0.00005.", "",
      f"Leak: val labels only, event halves; re-admission selected inside outer train halves (nested) and scored on the "
      f"test halves; no eval labels; the CSV blends already-built eval columns of the listed families. {BANNER}"]
open(A.out_md, "w").write("\n".join(L) + "\n")
print("\n".join(L))
print(f"\nwrote {A.out_md}; work dir {W}/\n{BANNER}\nL32_DONE{' (SMOKE)' if A.smoke else ''}")
