#!/usr/bin/env python3
"""B10: eval-item-mix weighted selection. QUEUE.md B10 / BIGSTEP.md Round 3. Weights only, no model fitting.

Val rows sit on far colder items than eval rows (feinmaster F16): by the item's pre-cutoff clicks 0 / 1-4 / 5-19 / 20+
val is 3.2 / 37.7 / 51.0 / 8.1 % vs eval 0.7 / 18.4 / 58.9 / 22.0 %. The private board (70 % of eval) is an eval-mix
sample, so every selection step is re-run with val rows weighted to eval's item mix and compared, on the SAME folds,
with the unweighted step.

Run from the BOX repo root (reads adx/pool_rg/, box/kept.json, box/gate_log.tsv, data/train.npz, data/eval.npz):

  python tools/loop/mg_b10_evalmix.py [--reps 20] [--jobs 48] [--b5-only REGEXES | --b5-all]
         [--skip-l18] [--skip-b5] [--skip-l31] [--smoke]

1. Row weights (label-free; pool va_rowidx order; F16's fm_d4_evalmix.py lines 62-69 exactly): item clicks = sum of
   train r_click over rows with e_ts[r_ev] < C4 (val side) and < C7 (eval side = all train rows); bins 0 / 1-4 / 5-19 /
   20+; w = eval share / val share of the bin of the row's item (eval shares over data/eval.npz r_item). Asserts: val
   rows all >= C4 (so no scored label enters the counts), length = pool rows, finite > 0, bin weights within --f16-tol
   (relative) of F16's 0.219 / 0.485 / 1.157 / 2.718. Saved to <work>/b10_evalmix_w.npy. Checks: weighted AUC at w = 1
   equals the plain rank AUC; equals sklearn roc_auc_score(sample_weight) on a subsample.
2. (c) 2x2 nested Caruana (mg_gate_nested / L31 folds: default_rng(seed) event halves, --reps x 2 = 40 outer halves):
   base = r6_rg pool + every box/kept.json family (the a2 set + whatever is kept by then), rank columns, Caruana
   --steps fitted on the outer train half UNWEIGHTED and WEIGHTED, each scored on the test half under the plain AND the
   weighted AUC. Full-val fits of both -> the weight vectors (in-sample, a list only).
3. (b) drop-one of the kept set: mg_l18_kept_honest.py --skip-a --no-write, unweighted and --weights (same folds);
   L18 rule (mean >= +0.00005 and >= 2 SE). Decision changes listed.
4. (a)+(d) house gate and B5 re-admission: mg_b5_readmit.py on the near-bar FAIL lines (--b5-only, QUEUE B10 (e)),
   unweighted and --weights (same folds, seed): per candidate house 2x2 (single d >= +0.00010, 4/4) and greedy
   re-admission (>= 70 % of outer folds) under each metric; flips listed.
5. Rider: mg_l31_blendbake.py --weights (fit48/bag48/shrink/fixed arms under the weighted metric; no write).
6. Resulting blend = current set (pool + kept) minus families dropped ONLY under weights plus families re-admitted ONLY
   under weights (with eval files), Caruana --steps fitted WEIGHTED on full val; current = pool + kept, unweighted
   full-val Caruana --steps (box/refit_write.py recipe). Paired full-val delta (weighted and plain AUC) with the L19
   30/70 row bootstrap SE (as mg_l31_blendbake.py). If the blend changes: CANDIDATE CSV --out-csv (rowid order of
   submission_r6_rg.csv, rank/(n+1) in (0,1)); NOT for upload by the box, Luka picks.
Verdict (QUEUE B10): PASS = weighted fit >= +0.00010 over the unweighted fit on the WEIGHTED held-out metric (>= 80 %
of outer halves, 32/40) AND >= -0.00005 on the plain one; or any weighted re-admission >= +0.00010 (4/4 house) on the
weighted metric. DEAD = both < +0.00005. BAND otherwise.
Outputs: --out-md, --out-tsv, <work>/ (weights, 2x2 folds, l18u/l18w, b5u/b5w, l31w). Never writes box/kept.json.
--smoke: 2 reps, 16 steps, B 20, every subprocess with --smoke, everything under <work>_smoke/.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import json
import math
import multiprocessing as mp
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mg_l18_kept_honest import (EVAL_PRIVATE, EVAL_PUBLIC, Box, auc, caruana, load_row_weights,  # noqa: E402
                                nrm, real, smoke_name, summary_of, wauc_cols)

L18 = os.path.join(HERE, "mg_l18_kept_honest.py")
B5 = os.path.join(HERE, "mg_b5_readmit.py")
BAKE = os.path.join(HERE, "mg_l31_blendbake.py")
DAY, T0D = 86400, 1737331200
C4, C7 = T0D + 4 * DAY, T0D + 7 * DAY
IB = [1, 5, 20]
F16 = np.array([0.219, 0.485, 1.157, 2.718])
NEAR_BAR = "k24g,k20lw6g,k20r5lw10g,^B_,k14r5g,rgch,atu40_lgb,mg_l14_a0,fm_exporesid,rgxl1,rgx"
PASS_BAR, DEAD_BAR, PLAIN_FLOOR, POS_FRAC = 1.0e-4, 5.0e-5, -5.0e-5, 0.8
L18_BAR, L18_SEK, ADOPT = 5.0e-5, 2.0, 0.7

ap = argparse.ArgumentParser()
ap.add_argument("--pool", default="adx/pool_rg/pool_r6_rg.npz")
ap.add_argument("--kept", default="box/kept.json")
ap.add_argument("--gate-log", default="box/gate_log.tsv")
ap.add_argument("--train", default="data/train.npz")
ap.add_argument("--eval", default="data/eval.npz")
ap.add_argument("--rows-default", default="data/s4_Rva.npy")
ap.add_argument("--work", default="box/work/b10")
ap.add_argument("--f16-tol", type=float, default=0.03, help="max relative deviation of the bin weights from F16's")
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--steps", type=int, default=48)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--B", type=int, default=400, help="L19 bootstrap reps")
ap.add_argument("--frac", type=float, default=0.3)
ap.add_argument("--b5-only", default=NEAR_BAR, help="comma regexes: B5 candidates (QUEUE B10 (e) near-bar FAIL lines)")
ap.add_argument("--b5-all", action="store_true", help="B5 over every gate_log candidate (slow: ~2 x 40-60 min)")
ap.add_argument("--skip-l18", action="store_true")
ap.add_argument("--skip-b5", action="store_true")
ap.add_argument("--skip-l31", action="store_true")
ap.add_argument("--ref-csv", default="box2_r7joint_a2.csv", help="current shipped file, rank corr only (if present)")
ap.add_argument("--out-csv", default="box_b10_evw.csv")
ap.add_argument("--out-md", default="box/b10_evalmix.md")
ap.add_argument("--out-tsv", default="box/b10_evalmix.tsv")
ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
ap.add_argument("--python", default=sys.executable)
ap.add_argument("--smoke", action="store_true")
A = ap.parse_args()
A.work = A.work.rstrip("/")
if A.smoke:
    A.reps, A.steps, A.B = 2, 16, 20
    A.work += "_smoke"
    A.out_md = os.path.join(A.work, "b10_evalmix_smoke.md")
    A.out_tsv = os.path.join(A.work, "b10_evalmix_smoke.tsv")
    A.out_csv = os.path.join(A.work, "box_b10_evw_smoke.csv")
W = A.work
os.makedirs(W, exist_ok=True)
for p in (A.out_csv, A.out_md, A.out_tsv):
    assert real(p) != real(A.kept), "refusing to write over box/kept.json"
SMK = ["--smoke"] if A.smoke else []
T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


def run_soft(cmd, logf):
    """run_logged without sys.exit: a failed step is reported and the rest of B10 goes on."""
    print("$ " + " ".join(cmd) + f"   > {logf}", flush=True)
    t0 = time.time()
    with open(logf, "w") as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        print("\n".join(open(logf).read().splitlines()[-25:]))
        log(f"STEP FAILED (rc {rc}); log {logf}; continuing")
        return False
    log(f"done in {(time.time() - t0) / 60:.1f} min")
    return True


# ================================================================ 1. row weights (label-free)
box = Box(A.pool, train=A.train, eval_npz=A.eval)
Y, N, NE = box.Y, box.N, box.N // 10
T = np.load(A.train)
r_ev, e_ts = T["r_ev"], T["e_ts"]
r_item = T["r_item"].astype(np.int64); r_click = T["r_click"].astype(np.float64)
r_ts = e_ts[r_ev]
del T
assert (r_ts[box.vri] >= C4).all(), "a pool val row lies before C4: its own label would enter the item counts"
ev_item = np.load(A.eval)["r_item"].astype(np.int64)
NI = int(max(r_item.max(), ev_item.max())) + 1
m4, m7 = r_ts < C4, r_ts < C7
log(f"train rows {len(r_ts):,}: < C4 {int(m4.sum()):,}, < C7 {int(m7.sum()):,} (rows >= C7 left out: {int((~m7).sum()):,})")
clk4 = np.bincount(r_item[m4], weights=r_click[m4], minlength=NI)
clk7 = np.bincount(r_item[m7], weights=r_click[m7], minlength=NI)
ib_va = np.digitize(clk4[r_item[box.vri]], IB)
ib_ev = np.digitize(clk7[ev_item], IB)
sh_va = np.bincount(ib_va, minlength=4) / len(ib_va)
sh_ev = np.bincount(ib_ev, minlength=4) / len(ib_ev)
assert (sh_va > 0).all(), f"an item-click bin is empty on val: {sh_va}"
w_bin = sh_ev / sh_va
WV = w_bin[ib_va]
WPATH = os.path.join(W, "b10_evalmix_w.npy")
np.save(WPATH, WV)
WV = load_row_weights(WPATH, N)                       # the asserts every consumer applies
assert len(WV) == len(box.vri), "weights not in pool va_rowidx order"
dev = np.abs(w_bin / F16 - 1)
BINS = ["0", "1-4", "5-19", "20+"]
wline = ", ".join(f"{b}: val {sv:.3f} eval {se:.3f} w {w:.3f}" for b, sv, se, w in zip(BINS, sh_va, sh_ev, w_bin))
log(f"item-bin shares and weights: {wline}; F16 {F16.tolist()}; max rel dev {dev.max():.4f}")
assert dev.max() <= A.f16_tol, (f"bin weights {np.round(w_bin, 3)} deviate from F16 {F16} by {dev.max():.3f} > "
                                f"--f16-tol {A.f16_tol}: check the click-count definition before trusting B10")
log(f"weighted val: effective n {WV.sum() ** 2 / (WV ** 2).sum():,.0f} of {N:,}; saved {WPATH}")

# ---------------------------------------------------------------- columns: pool + every kept family (rank)
kept = json.load(open(A.kept)) if os.path.exists(A.kept) else []
KD = {f["name"]: f for f in kept}
NAMES = list(box.W) + [f["name"] for f in kept]
COLS = {**box.pool_cols("va"), **box.kept_cols(kept, "va")}
XR = np.column_stack([COLS[k][0] for k in NAMES]).astype(np.float32)
WFIX = np.array([COLS[k][1] for k in NAMES])
M = len(NAMES)
del COLS
fx = XR.astype(np.float64) @ WFIX
a_plain, a_w = auc(fx, Y), auc(fx, Y, WV)
assert abs(float(wauc_cols(fx, Y, np.ones(N))) - a_plain) < 1e-9, "weighted AUC at w = 1 != plain AUC"
sk_note = "sklearn not importable"
try:
    from sklearn.metrics import roc_auc_score
    sub = np.random.default_rng([A.seed, 101]).random(N) < (0.05 if N > 200_000 else 0.5)
    a_sk = roc_auc_score(Y[sub], fx[sub], sample_weight=WV[sub])
    assert abs(a_sk - auc(fx[sub], Y[sub], WV[sub])) < 1e-9, f"weighted AUC {auc(fx[sub], Y[sub], WV[sub])} != sklearn {a_sk}"
    sk_note = f"= sklearn roc_auc_score(sample_weight) on {int(sub.sum()):,} rows: OK"
except ImportError:
    pass
log(f"base {M} columns: pool {list(box.W)} + kept {list(KD)}; fixed-weight val plain {a_plain:.5f}, eval-weighted "
    f"{a_w:.5f}; weighted AUC at w = 1 equals plain: OK; {sk_note}")

# ================================================================ 2. (c) 2x2 nested Caruana
_rng = np.random.default_rng(A.seed)                  # mg_gate_nested / L31 outer halves
HALVES = np.array([_rng.random(NE) < 0.5 for _ in range(A.reps)])
FOLDS = [(r, h) for r in range(A.reps) for h in (0, 1)]


def rows_of(ev_mask):
    return np.flatnonzero(np.repeat(ev_mask, 10))


def train_ev(fo):
    if fo == "all":
        return np.ones(NE, bool)
    return HALVES[fo[0]] if fo[1] == 0 else ~HALVES[fo[0]]


def fit_task(task):
    mode, fo = task
    itr = rows_of(train_ev(fo))
    return task, caruana(XR[itr], Y[itr], A.steps, WV[itr] if mode == "w" else None)


def pmap(fn, items):
    if A.jobs > 1 and len(items) > 1:
        with mp.get_context("fork").Pool(min(A.jobs, len(items))) as P:
            yield from P.imap_unordered(fn, items, chunksize=1)
    else:
        yield from map(fn, items)


tasks = [(m, fo) for m in ("u", "w") for fo in FOLDS] + [("u", "all"), ("w", "all")]
log(f"2x2: {len(tasks)} Caruana-{A.steps} fits ({len(FOLDS)} outer halves x unweighted/weighted + 2 full-val)")
CNT = dict(pmap(fit_task, tasks))


def se_rep(D):
    m = np.asarray(D, float).reshape(A.reps, -1).mean(1)
    return float(m.std(ddof=1) / math.sqrt(len(m))) if len(m) > 1 else float("nan")


TE = {(f, mt): np.zeros((A.reps, 2)) for f in ("u", "w", "fixed") for mt in ("p", "w")}
for (r, h) in FOLDS:
    ite = rows_of(~train_ev((r, h))); Xte = XR[ite].astype(np.float64)
    for f in ("u", "w", "fixed"):
        s = Xte @ (WFIX if f == "fixed" else CNT[(f, (r, h))].astype(np.float64))
        TE[(f, "p")][r, h] = auc(s, Y[ite]); TE[(f, "w")][r, h] = auc(s, Y[ite], WV[ite])
st = lambda D: (float(np.mean(D)), se_rep(D), int((np.asarray(D) > 0).sum()))        # noqa: E731
nF = len(FOLDS)
D_W, D_P = TE[("w", "w")] - TE[("u", "w")], TE[("w", "p")] - TE[("u", "p")]
c_rows = []
for lab, D in (("weighted fit - unweighted fit | WEIGHTED metric", D_W),
               ("weighted fit - unweighted fit | plain metric", D_P),
               ("unweighted fit - fixed | weighted metric", TE[("u", "w")] - TE[("fixed", "w")]),
               ("weighted fit - fixed | weighted metric", TE[("w", "w")] - TE[("fixed", "w")]),
               ("unweighted fit - fixed | plain metric", TE[("u", "p")] - TE[("fixed", "p")]),
               ("weighted fit - fixed | plain metric", TE[("w", "p")] - TE[("fixed", "p")])):
    m, s, p = st(D); c_rows.append((lab, m, s, p))
    log(f"  {lab:50s} {m:+.5f} SE {s:.5f} {p}/{nF} > 0")
pd.DataFrame([dict(rep=r, half=h, **{f"{f}_{mt}": TE[(f, mt)][r, h] for f in ("u", "w", "fixed") for mt in ("p", "w")})
              for r, h in FOLDS]).to_csv(f"{W}/b10_2x2_folds.tsv", sep="\t", index=False, float_format="%.7g")
dW, dWse, dWpos = st(D_W); dP = st(D_P)[0]
fit_pass = dW >= PASS_BAR and dWpos >= math.ceil(POS_FRAC * nF) and dP >= PLAIN_FLOOR
CU, CW = CNT[("u", "all")], CNT[("w", "all")]
share = lambda c: {NAMES[i]: round(100 * float(c[i]) / c.sum(), 1) for i in range(M) if c[i]}  # noqa: E731
l1_full = float(np.abs(CU / CU.sum() - CW / CW.sum()).sum())
log(f"full-val Caruana-{A.steps} shares x100: unweighted {share(CU)}; weighted {share(CW)}; L1 {l1_full:.3f}")

# ================================================================ 3. (b) drop-one of the kept set, both metrics
base_args = ["--pool", A.pool, "--kept", A.kept, "--gate-log", A.gate_log, "--train", A.train,
             "--rows-default", A.rows_default, "--jobs", str(A.jobs)]
DROP = {}                                             # metric -> {family: dict(mean, se, pos, n, ok)}
if not A.skip_l18 and kept:
    for tag, wa in (("u", []), ("w", ["--weights", WPATH])):
        wd = f"{W}/l18{tag}"
        okrun = run_soft([A.python, "-u", L18] + base_args + ["--skip-a", "--no-write", "--reps", str(A.reps),
                         "--work", wd, "--out-md", f"{W}/l18{tag}.md"] + SMK + wa, f"{W}/l18{tag}.log")
        wdr = wd + ("_smoke" if A.smoke else "")
        res = {}
        for f in kept:
            tp = f"{wdr}/drop_{f['name']}.tsv"
            tp = smoke_name(tp) if A.smoke else tp
            if okrun and os.path.exists(tp):
                t = pd.read_csv(tp, sep="\t").iloc[0]
                mn, se = float(t["single_d"]), float(t["single_se"])
                res[f["name"]] = dict(mean=mn, se=se, pos=int(t["single_pos"]), n=int(t["n_folds"]),
                                      ok=bool(mn >= L18_BAR and math.isfinite(se) and mn >= L18_SEK * se))
        DROP[tag] = res
drop_u = {k for k, v in DROP.get("u", {}).items() if not v["ok"]}
drop_w = {k for k, v in DROP.get("w", {}).items() if not v["ok"]}
both_d = set(DROP.get("u", {})) & set(DROP.get("w", {}))
drop_only_w, keep_only_w = sorted((drop_w - drop_u) & both_d), sorted((drop_u - drop_w) & both_d)
log(f"drop-one: dropped unweighted {sorted(drop_u)}, weighted {sorted(drop_w)}; ONLY under weights {drop_only_w}; "
    f"rescued by weights {keep_only_w}")

# ================================================================ 4. (a)+(d) house gate + B5 re-admission, both metrics
B5R, B5S, CANDF = {}, {}, {}
if not A.skip_b5:
    for tag, wa in (("u", []), ("w", ["--weights", WPATH])):
        wd = f"{W}/b5{tag}"
        okrun = run_soft([A.python, "-u", B5] + base_args + ["--eval", A.eval, "--reps", str(A.reps), "--seed",
                         str(A.seed), "--work", wd, "--out-csv", f"{W}/b5{tag}_bag.csv", "--out-md", f"{W}/b5{tag}.md",
                         "--out-tsv", f"{W}/b5{tag}.tsv"] + ([] if A.b5_all else ["--only-cands", A.b5_only])
                         + SMK + wa, f"{W}/b5{tag}.log")
        wdr = wd + ("_smoke" if A.smoke else "")
        nf = f"{wdr}/nested_b5.tsv"
        nf = smoke_name(nf) if A.smoke else nf
        if okrun and os.path.exists(nf):
            t = pd.read_csv(nf, sep="\t").set_index("name")
            t["readmit"] = t["greedy_sel"] / t["nest_folds"] >= ADOPT
            t["house_pass"] = (t["house_d"] >= PASS_BAR) & (t["house_k"] == t["house_n"])
            B5R[tag] = t
            B5S[tag] = summary_of(re.sub(r"\.tsv$", "", nf))
            cf = f"{wdr}/cands_full.tsv"
            if os.path.exists(cf):
                CANDF.update({r["name"]: r for _, r in pd.read_csv(cf, sep="\t", keep_default_na=False).iterrows()})


def b5set(tag, col):
    return set(B5R[tag].index[B5R[tag][col]]) if tag in B5R else set()


common_c = sorted(set(B5R["u"].index) & set(B5R["w"].index)) if len(B5R) == 2 else []
adm_u, adm_w = b5set("u", "readmit"), b5set("w", "readmit")
hp_u, hp_w = b5set("u", "house_pass"), b5set("w", "house_pass")
adm_only_w = sorted((adm_w - adm_u) & set(common_c)); adm_lost_w = sorted((adm_u - adm_w) & set(common_c))
house_flip_up = sorted((hp_w - hp_u) & set(common_c)); house_flip_dn = sorted((hp_u - hp_w) & set(common_c))
re_pass = sorted(n for n in adm_w if n in B5R.get("w", pd.DataFrame()).index
                 and B5R["w"].loc[n, "single_d"] >= PASS_BAR and B5R["w"].loc[n, "house_k"] == B5R["w"].loc[n, "house_n"])
best_re = max([float(B5R["w"].loc[n, "single_d"]) for n in adm_w], default=float("-inf"))
log(f"B5 ({len(common_c)} candidates in both runs): re-admitted unweighted {sorted(adm_u)}, weighted {sorted(adm_w)}; "
    f"ONLY under weights {adm_only_w}, lost under weights {adm_lost_w}; house PASS flips up {house_flip_up}, "
    f"down {house_flip_dn}; weighted re-admissions >= +{PASS_BAR:.5f} (4/4): {re_pass}")

# ================================================================ 5. rider: L31 arms under the weighted metric
l31_note = "skipped (--skip-l31)"
if not A.skip_l31 and kept:
    ok31 = run_soft([A.python, "-u", BAKE, "--pool", A.pool, "--kept", A.kept, "--fams", "all", "--train", A.train,
                     "--eval", A.eval, "--steps", str(A.steps), "--ref-steps", str(A.steps),
                     "--no-probit", "--no-honest", "--no-stable", "--inner-reps", "2", "--reps", str(A.reps),
                     "--seed", str(A.seed), "--work", f"{W}/l31w", "--out-md", f"{W}/l31w.md", "--risk-md",
                     f"{W}/l33w.md", "--jobs", str(A.jobs), "--weights", WPATH] + SMK, f"{W}/l31w.log")
    md = (f"{W}/l31w_smoke/l31_blendbake_smoke.md" if A.smoke else f"{W}/l31w.md")
    pk = [x for x in open(md).read().splitlines() if "**Pick:" in x] if ok31 and os.path.exists(md) else []
    l31_note = (f"`{md}`: " + pk[0].strip()) if pk else f"failed or no pick line (log `{W}/l31w.log`)"

# ================================================================ 6. resulting blend vs current
new_names = [n for n in NAMES if n not in drop_only_w]
add = [n for n in adm_only_w if n in CANDF and str(CANDF[n].get("ev", ""))]
add_noev = [n for n in adm_only_w if n not in add]
XN = XR[:, [NAMES.index(n) for n in new_names]]
if add:
    XN = np.column_stack([XN] + [box.va_col(CANDF[n]["val"], CANDF[n]["val_rows"]) for n in add]).astype(np.float32)
new_names = new_names + add
CN = caruana(XN, Y, A.steps, WV)
CNf = CN.astype(np.float64)
s_cur, s_new = XR.astype(np.float64) @ CU.astype(np.float64), XN.astype(np.float64) @ CNf
wa_full = dict(zip(new_names, CN.tolist())); wu_full = dict(zip(NAMES, CU.tolist()))
changed = (set(new_names) != set(NAMES)) or any(wa_full.get(k, 0) != wu_full.get(k, 0) for k in set(NAMES) | set(new_names))
S2 = np.column_stack([s_cur, s_new])


def boot_one(b):
    m = np.random.default_rng([A.seed, 555, b]).random(N) < A.frac
    out = []
    for part in (m, ~m):
        out += [wauc_cols(S2[part], Y[part], WV[part]), wauc_cols(S2[part], Y[part], np.ones(int(part.sum())))]
    return b, int(m.sum()), out


full_w = auc(s_new, Y, WV) - auc(s_cur, Y, WV)
full_p = auc(s_new, Y) - auc(s_cur, Y)
res = list(pmap(boot_one, list(range(A.B))))
n30 = float(np.mean([x[1] for x in res])); n70 = N - n30
fpub = math.sqrt(n30 / EVAL_PUBLIC) / math.sqrt(1 - A.frac)              # as mg_l19_pick.py / mg_l31_blendbake.py
fpri = math.sqrt(n70 / EVAL_PRIVATE) / math.sqrt(A.frac)
dd = {k: np.array([x[2][i][1] - x[2][i][0] for x in res]) for i, k in enumerate(("pub_w", "pub_p", "pri_w", "pri_p"))}
se_pub_w, se_pri_w = float(dd["pub_w"].std(ddof=1)) * fpub, float(dd["pri_w"].std(ddof=1)) * fpri
se_pri_p = float(dd["pri_p"].std(ddof=1)) * fpri
log(f"resulting blend vs current (full val, IN-SAMPLE): weighted {full_w:+.5f} (SE_public {se_pub_w:.5f}, SE_private "
    f"{se_pri_w:.5f}), plain {full_p:+.5f} (SE_private {se_pri_p:.5f}); changed: {changed}")

csv_note = "not written: the weighted recipe does not change the blend"
if changed:
    try:
        P = box.pool_cols("ev")
        evc = []
        for n in new_names:
            if n in box.W:
                evc.append(P[n][0])
            elif n in KD:
                evc.append(box.ev_col(KD[n]["ev"], KD[n]["ev_rows"]))
            else:
                evc.append(box.ev_col(str(CANDF[n]["ev"]), str(CANDF[n]["ev_rows"])))
        p_ev = np.column_stack(evc) @ CNf
        corr_r6 = box.write_csv(p_ev, A.out_csv)
        cur_ev = np.column_stack([P[n][0] if n in box.W else box.ev_col(KD[n]["ev"], KD[n]["ev_rows"])
                                  for n in NAMES]) @ CU.astype(np.float64)
        c_cur = float(np.corrcoef(nrm(cur_ev), nrm(p_ev))[0, 1])
        csv_note = (f"`{A.out_csv}` (CANDIDATE, not for upload by the box): rank corr vs the current recipe on eval "
                    f"{c_cur:.5f}, vs submission_r6_rg {corr_r6:.4f}")
        if os.path.exists(A.ref_csv):
            ref = pd.read_csv(A.ref_csv).set_index("rowid")["predicted_probability"].reindex(box.erid).values
            if np.isfinite(ref).all():
                csv_note += f", vs {A.ref_csv} {float(np.corrcoef(nrm(ref), nrm(p_ev))[0, 1]):.5f}"
    except Exception as e:  # noqa: BLE001
        csv_note = f"NOT written: {e}"
        log(f"[csv] {csv_note}")

# ================================================================ verdict + report
if fit_pass or re_pass:
    verdict = "PASS"
elif dW < DEAD_BAR and best_re < DEAD_BAR:
    verdict = "DEAD"
else:
    verdict = "BAND"
dec = [f"kept set: {'drop ' + str(drop_only_w) if drop_only_w else 'no family dropped only under weights'}"
       + (f"; rescued by weights {keep_only_w}" if keep_only_w else ""),
       f"Caruana weights: full-val L1 share change {l1_full:.3f} ({'CHANGED' if not np.array_equal(CU, CW) else 'identical'})",
       f"re-admitted: {'add ' + str(adm_only_w) if adm_only_w else 'no family re-admitted only under weights'}"
       + (f"; lost under weights {adm_lost_w}" if adm_lost_w else "")
       + (f"; WITHOUT eval file (left out of the CSV): {add_noev}" if add_noev else ""),
       f"house gate flips: up {house_flip_up or 'none'}, down {house_flip_dn or 'none'}"]
L = [f"# B10 eval-item-mix weighted selection ({time.strftime('%Y-%m-%d %H:%M')}{', SMOKE' if A.smoke else ''})", "",
     f"## VERDICT: **{verdict}**", "",
     f"Bars: PASS = weighted fit >= +{PASS_BAR:.5f} over the unweighted fit on the weighted held-out metric "
     f"(>= {math.ceil(POS_FRAC * nF)}/{nF}) and >= {PLAIN_FLOOR:+.5f} plain, or a weighted re-admission >= "
     f"+{PASS_BAR:.5f} (4/4); DEAD = both < +{DEAD_BAR:.5f}.", "",
     "## Row weights (label-free, pool va_rowidx order)", "",
     f"Item pre-cutoff clicks (train r_click, e_ts < C4 for val, < C7 for eval) bins {BINS}: {wline}. F16: "
     f"{F16.tolist()} (max rel dev {dev.max():.4f}). Effective n {WV.sum() ** 2 / (WV ** 2).sum():,.0f} of {N:,}. "
     f"`{WPATH}`. Weighted AUC at w = 1 == plain; {sk_note}.",
     f"Fixed-weight base val: plain {a_plain:.5f}, eval-weighted {a_w:.5f}.", "",
     f"## (c) 2x2 nested Caruana-{A.steps} ({nF} outer halves, base = pool + kept, {M} columns)", "",
     "| comparison | mean | SE | > 0 |", "|---|---|---|---|"]
L += [f"| {lab} | {m:+.5f} | {s:.5f} | {p}/{nF} |" for lab, m, s, p in c_rows]
L += ["", f"Fit verdict: {'PASS' if fit_pass else 'no'} (weighted {dW:+.5f} SE {dWse:.5f} {dWpos}/{nF}; plain {dP:+.5f}).",
      f"Full-val shares x100: unweighted {share(CU)}; weighted {share(CW)}; L1 {l1_full:.3f}.", "",
      "## (b) drop-one of the kept set (mg_l18_kept_honest, rule mean >= +0.00005 and >= 2 SE)", "",
      "| family | unweighted d +- SE (>0) | rule | weighted d +- SE (>0) | rule |", "|---|---|---|---|---|"]
for f in kept:
    cu_, cw_ = DROP.get("u", {}).get(f["name"]), DROP.get("w", {}).get(f["name"])
    cell = lambda r: (f"{r['mean']:+.5f} +- {r['se']:.5f} ({r['pos']}/{r['n']}) | {'keep' if r['ok'] else 'DROP'}"  # noqa: E731
                      if r else "n/a | n/a")
    L.append(f"| {f['name']} | {cell(cu_)} | {cell(cw_)} |")
L += ["", f"## (a)+(d) house gate and B5 re-admission ({'every candidate' if A.b5_all else '--b5-only ' + A.b5_only})", ""]
if common_c:
    def outer_of(tag):
        s = B5S.get(tag, pd.DataFrame()); k = "nested greedy: outer (honest)"
        return f"{s.loc[k, 'mean']:+.5f} SE {s.loc[k, 'se']:.5f}" if k in s.index else "n/a"
    L += [f"Nested greedy outer: unweighted {outer_of('u')}, weighted {outer_of('w')}.", "",
          "| candidate | house d (u) | k (u) | readmit (u) | house d (w) | k (w) | readmit (w) | single d (w) +- SE |",
          "|---|---|---|---|---|---|---|---|"]
    for n in common_c:
        u, w = B5R["u"].loc[n], B5R["w"].loc[n]
        L.append(f"| {n} | {u['house_d']:+.5f} | {int(u['house_k'])}/{int(u['house_n'])} | "
                 f"{int(u['greedy_sel'])}/{int(u['nest_folds'])} | {w['house_d']:+.5f} | {int(w['house_k'])}/"
                 f"{int(w['house_n'])} | {int(w['greedy_sel'])}/{int(w['nest_folds'])} | {w['single_d']:+.5f} +- "
                 f"{w['single_se']:.5f} |")
else:
    L.append("B5 runs missing or failed (see logs under the work dir).")
L += ["", f"Rider (L31 arms under the weighted metric): {l31_note}", "",
      "## Decision changes under eval weights", ""] + [f"- {x}" for x in dec]
L += ["", "## Resulting blend vs current", "",
      f"Current = pool + kept, unweighted full-val Caruana-{A.steps}. New = current set "
      f"{'- ' + str(drop_only_w) if drop_only_w else ''}{' + ' + str(add) if add else ''}, WEIGHTED full-val "
      f"Caruana-{A.steps} steps: { {k: int(v) for k, v in wa_full.items() if v} }.",
      f"Paired full-val delta (IN-SAMPLE; the honest number for the weight change is (c)'s first row): weighted "
      f"{full_w:+.5f} SE_public {se_pub_w:.5f} SE_private {se_pri_w:.5f}; plain {full_p:+.5f} SE_private {se_pri_p:.5f}.",
      f"CSV: {csv_note}.", "",
      "Leak: weights = train item click counts strictly before each cutoff (val C4, eval < C7), no label of a scored row "
      "(asserted); val labels only in fits/gates as now; no eval labels. Never writes box/kept.json.",
      "", f"Runtime {(time.time() - T0) / 60:.1f} min."]
open(A.out_md, "w").write("\n".join(L) + "\n")
TS = [dict(section="2x2", item=lab, mean=m, se=s, pos=p, n=nF) for lab, m, s, p in c_rows]
TS += [dict(section="drop_one_" + t, item=k, mean=v["mean"], se=v["se"], pos=v["pos"], n=v["n"], ok=v["ok"])
       for t, d in DROP.items() for k, v in d.items()]
TS += [dict(section="b5_" + t, item=n, mean=float(B5R[t].loc[n, "single_d"]), se=float(B5R[t].loc[n, "single_se"]),
            house_d=float(B5R[t].loc[n, "house_d"]), ok=bool(B5R[t].loc[n, "readmit"])) for t in B5R for n in B5R[t].index]
TS += [dict(section="blend", item="new - current weighted", mean=full_w, se=se_pri_w),
       dict(section="blend", item="new - current plain", mean=full_p, se=se_pri_p)]
pd.DataFrame(TS).to_csv(A.out_tsv, sep="\t", index=False, float_format="%.6g")
print("\n".join(L))
print("\nDECISIONS CHANGED: " + " | ".join(dec))
print(f"wrote {A.out_md}, {A.out_tsv}; work {W}/\nVERDICT B10: {verdict} fit {dW:+.5f} SE {dWse:.5f} ({dWpos}/{nF}) "
      f"plain {dP:+.5f}; re-admit pass {re_pass}; blend changed {changed} (weighted {full_w:+.5f} SE_private "
      f"{se_pri_w:.5f})\nB10_DONE{' (SMOKE)' if A.smoke else ''}")
