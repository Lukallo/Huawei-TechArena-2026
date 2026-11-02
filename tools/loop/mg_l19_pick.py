#!/usr/bin/env python3
"""L19: final-pick protocol for the 70% private board. Paired public/private SE of file DIFFERENCES from 30% / 70% row
subsets of val, P(public confirms a true delta), winner's curse, val->board carry table, and a written rule.
Evaluation only (no model fitting; the optional --norg rider refits Caruana WEIGHTS only, as box/gate.py does).

Run from the BOX repo root (reads adx/pool_rg/, box/kept.json, [box/kept_l18.json], data/train.npz):

  python tools/loop/mg_l19_pick.py [--cand NAME=VA@ROWS ...] [--file NAME=SPEC ...] [--pair A,B ...]
         [--B 400] [--out box/l19_pick_se.md] [--norg [--norg-drop rglgb,...]] [--jobs 8] [--smoke]

Files are fixed-weight rank blends over the pool's 479,090 VAL_DAY=4 rows, as box/gate.py write builds them.
SPEC = comma-separated tokens:  pool (r6_rg pool columns, pool_r6_rg.json weights) | kept (box/kept.json families,
their w) | kept:<json> (another kept file, e.g. box/kept_l18.json) | +NAME[:w] (a --cand file or a kept family by
name; default w = its kept w, else 2) | -REGEX (drop every column whose name matches, e.g. -rglgb).
Defaults (when no --file): pool; pool_<first kept magpie family> (pool + that family); kept (pool + kept);
honest (pool + box/kept_l18.json, if it exists); norg_fixed (pool + kept - rglgb, fixed weights renormalised);
for each --cand c: kept_c (pool + kept + c). Default pairs: (pool_<mg>, pool), (kept, pool), (kept, honest),
(kept, norg_fixed), (kept_c1, kept_c2) for the first two --cand, (kept_c, kept) for each --cand.

Bootstrap: B masks rng.random(n) < 0.3 over ROWS (the board split is by row, INSTRUCTIONS.md); the same masks for
every file (paired). For each pair: delta on the 30% subset (public) and on its 70% complement (private). The SD of a
subset delta is a without-replacement SD of this finite val set; the eval board is a fresh draw, so
SE_public = SD_30 / sqrt(1 - 0.3) * sqrt(n_30 / 158,817) and SE_private = SD_70 / sqrt(1 - 0.7) * sqrt(n_70 / 370,573).
Outputs: --out markdown (tables + rule), <out stem>.tsv (one row per pair), stdout.

--norg (Luka's decision only; NOT for upload, NOT for kept.json): pool minus --norg-drop columns + kept, (i) fixed
weights renormalised, (ii) full-val Caruana weights (48 steps, in-sample), and the house refit (Caruana on train
halves, --norg-reps x 2) of (pool + kept) vs (pool - drop + kept): the honest val cost of a licence-safe file. Writes
box_norg_LUKA_DECISION_ONLY.csv with the (ii) weights (rowid order of submission_r6_rg.csv, values in (0,1)).
--smoke: B = 20, 1 norg rep with 8 steps, outputs with _smoke names, no CSV.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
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
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mg_l18_kept_honest import (EVAL_PRIVATE, EVAL_PUBLIC, Box, auc, caruana, name_of, resolve_rows,  # noqa: E402
                                within_spearman)

# Board history (MEMORY / README; val = VAL_DAY=4 team-greedy val of the blend, board = public score). Pairs are
# (file, reference). None = not known here: Luka fills in. The pairs vs v94 share a reference (not independent).
BOARD = {"v94": (0.81352, 0.827113), "v96h": (0.81342, 0.826968), "v97": (0.81331, 0.826943),
         "v100": (0.81413, 0.827630), "v101": (None, 0.827475)}
CARRY = [("v96h", "v94"), ("v97", "v94"), ("v97", "v96h"), ("v100", "v94"), ("v101", "v100")]
CARRY_EXTRA = [("r6_rg vs r6 (rglgb added)", 0.00139, 0.00145)]   # (label, held-out val delta, board delta)

ap = argparse.ArgumentParser()
ap.add_argument("--pool", default="adx/pool_rg/pool_r6_rg.npz")
ap.add_argument("--train", default="data/train.npz")
ap.add_argument("--kept", default="box/kept.json")
ap.add_argument("--honest", default="box/kept_l18.json")
ap.add_argument("--rows-default", default="data/s4_Rva.npy")
ap.add_argument("--cand", action="append", default=[], help="NAME=VA[@ROWS]; repeatable")
ap.add_argument("--file", action="append", default=[], help="NAME=SPEC; repeatable (replaces the default files)")
ap.add_argument("--pair", action="append", default=[], help="A,B; repeatable (replaces the default pairs)")
ap.add_argument("--B", type=int, default=400)
ap.add_argument("--frac", type=float, default=0.3)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--deltas", default="0.00005,0.0001,0.0002,0.0003,0.0006")
ap.add_argument("--out", default="box/l19_pick_se.md")
ap.add_argument("--norg", action="store_true")
ap.add_argument("--norg-drop", default="rglgb", help="comma list of regexes on pool column names")
ap.add_argument("--norg-reps", type=int, default=4)
ap.add_argument("--norg-out", default="box_norg_LUKA_DECISION_ONLY.csv")
ap.add_argument("--steps", type=int, default=48)
ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
ap.add_argument("--smoke", action="store_true")
A = ap.parse_args()
if A.smoke:
    A.B, A.norg_reps, A.steps = 20, 1, 8
    A.out = re.sub(r"(\.md)?$", "_smoke.md", A.out, count=1)

box = Box(A.pool, train=A.train)
Y, n = box.Y, box.N
POOLC = box.pool_cols("va")
kept = json.load(open(A.kept)) if os.path.exists(A.kept) else []
KEPTD = {f["name"]: f for f in kept}
COLS = {}                                       # name -> rank column on the pool rows


def col(name, path=None, rows=None):
    if name not in COLS:
        COLS[name] = box.va_col(path, rows)
    return COLS[name]


CANDS = {}
for sp in A.cand:
    nm, rest = sp.split("=", 1)
    va, rows = (rest.split("@", 1) + [None])[:2]
    rows = rows or resolve_rows(va, name_of(va)) or resolve_rows(va, nm, A.rows_default)
    CANDS[nm] = (va, rows)


def build(spec):
    """SPEC -> {column name: (rank column, weight)}"""
    S = {}
    for tok in [t.strip() for t in spec.split(",") if t.strip()]:
        if tok == "pool":
            S.update({k: v for k, v in POOLC.items()})
        elif tok == "kept" or tok.startswith("kept:"):
            ks = kept if tok == "kept" else json.load(open(tok[5:]))
            for f in ks:
                S[f["name"]] = (col(f["name"], f["val"], f["val_rows"]), float(f["w"]))
        elif tok.startswith("+"):
            nm, w = (tok[1:].split(":", 1) + [None])[:2]
            if nm in CANDS:
                c = col(nm, *CANDS[nm])
            elif nm in KEPTD:
                c = col(nm, KEPTD[nm]["val"], KEPTD[nm]["val_rows"])
            else:
                raise SystemExit(f"unknown family {nm} in spec {spec} (give --cand {nm}=VA@ROWS)")
            S[nm] = (c, float(w) if w else float(KEPTD.get(nm, {}).get("w", 2.0)))
        elif tok.startswith("-"):
            S = {k: v for k, v in S.items() if not re.search(tok[1:], k)}
        else:
            raise SystemExit(f"bad token {tok} in spec {spec}")
    assert S, f"empty file spec {spec}"
    return S


files, pairs = {}, []
if A.file:
    for fs in A.file:
        nm, spec = fs.split("=", 1); files[nm] = spec
else:
    files["pool"] = "pool"
    mg = [f["name"] for f in kept if f["name"].startswith("mg_")]
    if mg:
        files[f"pool_{mg[0]}"] = f"pool,+{mg[0]}"
    if kept:
        files["kept"] = "pool,kept"
    if os.path.exists(A.honest):
        files["honest"] = f"pool,kept:{A.honest}"
    files["norg_fixed"] = "pool,kept," + ",".join(f"-{d}" for d in A.norg_drop.split(","))
    for c in CANDS:
        files[f"kept_{c}"] = f"pool,kept,+{c}"
if A.pair:
    pairs = [tuple(p.split(",", 1)) for p in A.pair]
else:
    ref = "kept" if "kept" in files else "pool"
    for f in files:
        if f.startswith("pool_"):
            pairs.append((f, "pool"))
    if "kept" in files:
        pairs.append(("kept", "pool"))
    if "honest" in files:
        pairs.append((ref, "honest"))
    pairs.append((ref, "norg_fixed"))
    cf = [f"kept_{c}" for c in CANDS]
    if len(cf) >= 2:
        pairs.append((cf[0], cf[1]))
    pairs += [(f, ref) for f in cf]
for a, b in pairs:
    assert a in files and b in files, f"pair ({a},{b}) names an unknown file; files: {list(files)}"

SC, FINFO = {}, {}
for nm, spec in files.items():
    S = build(spec)
    SC[nm] = Box.blend(S)
    FINFO[nm] = dict(spec=spec, cols=len(S), val=auc(SC[nm], Y), folds=box.folds(SC[nm]))
    print(f"file {nm:24s} {spec:40s} {len(S):2d} cols  val {FINFO[nm]['val']:.5f}", flush=True)

# ---------------------------------------------------------------- bootstrap (paired: same masks for every file)
used = sorted({x for p in pairs for x in p})
rng = np.random.default_rng(A.seed)
t0 = time.time()
PUB = {f: np.zeros(A.B) for f in used}; PRI = {f: np.zeros(A.B) for f in used}
n30 = np.zeros(A.B)
for b in range(A.B):
    m = rng.random(n) < A.frac; n30[b] = m.sum()
    for f in used:
        PUB[f][b] = auc(SC[f][m], Y[m]); PRI[f][b] = auc(SC[f][~m], Y[~m])
    if (b + 1) % max(1, A.B // 10) == 0:
        print(f"  bootstrap {b + 1}/{A.B}  {(time.time() - t0) / 60:.1f} min", flush=True)
N30 = float(n30.mean()); N70 = n - N30
fpc_pub = math.sqrt(N30 / EVAL_PUBLIC) / math.sqrt(1 - A.frac)
fpc_pri = math.sqrt(N70 / EVAL_PRIVATE) / math.sqrt(A.frac)
DELTAS = [float(x) for x in A.deltas.split(",")]


def emax(k):
    x = np.linspace(-10, 10, 20001); dx = x[1] - x[0]
    return float((x * k * norm.pdf(x) * norm.cdf(x) ** (k - 1)).sum() * dx)


rows = []
for a, b in pairs:
    dp, dq = PUB[a] - PUB[b], PRI[a] - PRI[b]
    sd30, sd70 = float(dp.std(ddof=1)), float(dq.std(ddof=1))
    rec = dict(A=a, B=b, full_delta=FINFO[a]["val"] - FINFO[b]["val"], rho_within=within_spearman(SC[a], SC[b]),
               sd_sub30=sd30, sd_sub70=sd70, se_public=sd30 * fpc_pub, se_private=sd70 * fpc_pri,
               corr_pub_priv=float(np.corrcoef(dp, dq)[0, 1]), boot_pub_pos=float((dp > 0).mean()))
    for d in DELTAS:
        zp, zq = d / rec["se_public"], d / rec["se_private"]
        rec[f"P_pub_pos@{d:g}"] = float(norm.cdf(zp))
        rec[f"P_pub_priv_agree@{d:g}"] = float(norm.cdf(zp) * norm.cdf(zq) + norm.cdf(-zp) * norm.cdf(-zq))
    for k in (2, 3, 5, 10):
        rec[f"winners_curse_n{k}"] = rec["se_public"] / math.sqrt(2) * emax(k)
    rows.append(rec)
T = pd.DataFrame(rows)
stem = re.sub(r"\.md$", "", A.out)
os.makedirs(os.path.dirname(A.out) or ".", exist_ok=True)
T.to_csv(f"{stem}.tsv", sep="\t", index=False, float_format="%.6g")

# ---------------------------------------------------------------- carry table
carry = []
for f, r in CARRY:
    vf, bf = BOARD[f]; vr, br = BOARD[r]
    carry.append((f"{f} vs {r}", (vf - vr) if vf is not None and vr is not None else None, bf - br))
carry += CARRY_EXTRA
kv = [(v, bd) for _, v, bd in carry if v is not None]
xv, yv = np.array([v for v, _ in kv]), np.array([bd for _, bd in kv])
slope = float((xv * yv).sum() / (xv * xv).sum()) if len(kv) else float("nan")
res = yv - slope * xv
slope_se = float(math.sqrt((res ** 2).sum() / max(len(kv) - 1, 1) / (xv * xv).sum())) if len(kv) > 1 else float("nan")

# ---------------------------------------------------------------- norg rider (Luka's decision only)
norg_lines = []
if A.norg:
    drops = [d for d in A.norg_drop.split(",") if d]
    full = {**POOLC, **box.kept_cols(kept, "va")}
    names = list(full)
    keep_idx = [i for i, k in enumerate(names) if not any(re.search(d, k) for d in drops)]
    dropped = [k for i, k in enumerate(names) if i not in keep_idx]
    Xf = np.column_stack([full[k][0] for k in names]).astype(np.float32)
    fixed_all = Box.blend(full); fixed_norg = Box.blend({names[i]: full[names[i]] for i in keep_idx})
    print(f"[norg] dropping {dropped}; full-val Caruana over {len(keep_idx)} columns ...", flush=True)
    w_norg = caruana(Xf[:, keep_idx], Y, A.steps)
    w_all = caruana(Xf, Y, A.steps)
    car_norg = Xf[:, keep_idx].astype(np.float64) @ w_norg; car_all = Xf.astype(np.float64) @ w_all
    NE = n // 10
    hr = np.random.default_rng(0)
    halves = [hr.random(NE) < 0.5 for _ in range(A.norg_reps)]
    tasks = [(r, h, which) for r in range(A.norg_reps) for h in (0, 1) for which in ("all", "norg")]

    def fit(task):
        r, h, which = task
        tr = np.repeat(halves[r] if h == 0 else ~halves[r], 10); te = ~tr
        cols = list(range(len(names))) if which == "all" else keep_idx
        w = caruana(Xf[np.ix_(np.flatnonzero(tr), cols)], Y[tr], A.steps)
        return task, auc(Xf[np.ix_(np.flatnonzero(te), cols)].astype(np.float64) @ w, Y[te])

    if A.jobs > 1:
        with mp.get_context("fork").Pool(min(A.jobs, len(tasks))) as P:
            R = dict(P.map(fit, tasks))
    else:
        R = dict(map(fit, tasks))
    hd = np.array([[R[(r, h, "norg")] - R[(r, h, "all")] for h in (0, 1)] for r in range(A.norg_reps)])
    hse = float(hd.mean(1).std(ddof=1) / math.sqrt(len(hd))) if len(hd) > 1 else float("nan")
    norg_lines = [
        "## rglgb-free fallback (FOR LUKA'S DECISION ONLY: not uploaded, not kept, not a team file)",
        f"- dropped columns (regex {drops}): {dropped}. Check whether any OTHER pool family embeds Russ-YANG/hw_comp "
        "code or columns (e.g. tsfx24g carries rglgb columns per README) and rerun with --norg-drop rglgb,<those>.",
        f"- fixed weights: pool + kept {auc(fixed_all, Y):.5f} -> without {auc(fixed_norg, Y):.5f} "
        f"({auc(fixed_norg, Y) - auc(fixed_all, Y):+.5f}, weights renormalised)",
        f"- full-val Caruana {A.steps} steps (in-sample): all {auc(car_all, Y):.5f} -> without {auc(car_norg, Y):.5f} "
        f"({auc(car_norg, Y) - auc(car_all, Y):+.5f}); weights {{{', '.join(f'{names[i]}: {int(w)}' for i, w in zip(keep_idx, w_norg) if w)}}}",
        f"- house refit (Caruana on train halves, {A.norg_reps} reps x 2), without minus with: {hd.mean():+.5f} SE {hse:.5f} "
        f"folds {np.round(hd.ravel(), 5).tolist()}  <- the honest cost of the licence-safe file",
    ]
    if not A.smoke:
        try:
            ev_full = {**box.pool_cols("ev"), **box.kept_cols(kept, "ev")}
            pe = sum(ev_full[names[i]][0] * float(w) for i, w in zip(keep_idx, w_norg) if w) / float(w_norg.sum())
            box.write_csv(pe, A.norg_out)
            norg_lines.append(f"- wrote `{A.norg_out}` (Caruana (ii) weights on the ev columns). DO NOT upload or keep "
                              "without Luka's explicit decision.")
        except Exception as e:  # noqa: BLE001
            norg_lines.append(f"- CSV NOT written: {e}")
    else:
        norg_lines.append("- smoke: no CSV written")

# ---------------------------------------------------------------- report
L = [f"# L19 final-pick protocol ({time.strftime('%Y-%m-%d %H:%M')}{', SMOKE' if A.smoke else ''})", "",
     f"B = {A.B} row masks at {A.frac:.0%} (mean {N30:,.0f} val rows; eval public {EVAL_PUBLIC:,}, private "
     f"{EVAL_PRIVATE:,}). SE_public = SD_30 x {fpc_pub:.3f}, SE_private = SD_70 x {fpc_pri:.3f} "
     "(finite-population and size corrections).", "", "## Files (fixed-weight rank blends, full val)", ""]
for nm, fi in FINFO.items():
    L.append(f"- {nm}: `{fi['spec']}` ({fi['cols']} cols) val {fi['val']:.5f}, folds {np.round(fi['folds'], 5).tolist()}")
L += ["", "## Paired SE of differences", "",
      "| A | B | full-val d | rho within | SE public | SE private | corr pub/priv | boot P(pub d>0) | "
      + " | ".join(f"P(pub>0) d={d:g}" for d in DELTAS) + " |",
      "|---|---|---|---|---|---|---|---|" + "---|" * len(DELTAS)]
for r in rows:
    L.append(f"| {r['A']} | {r['B']} | {r['full_delta']:+.5f} | {r['rho_within']:.4f} | {r['se_public']:.5f} | "
             f"{r['se_private']:.5f} | {r['corr_pub_priv']:+.2f} | {r['boot_pub_pos']:.2f} | "
             + " | ".join(f"{r[f'P_pub_pos@{d:g}']:.2f}" for d in DELTAS) + " |")
L += ["", "P(public and private agree in sign) at each true d:", ""]
for r in rows:
    L.append(f"- {r['A']} vs {r['B']}: " + ", ".join(f"d={d:g}: {r[f'P_pub_priv_agree@{d:g}']:.2f}" for d in DELTAS))
L += ["", "Two files of EQUAL true value: the public order is a coin flip (P = 0.50) and is unrelated to the private order.",
      "", "## Winner's curse (exchangeable files, each with noise SE_public/sqrt(2); fabricated public gain of the best of "
      "n over their mean)", "", "| A | B | n=2 | n=3 | n=5 | n=10 |", "|---|---|---|---|---|---|"]
for r in rows:
    L.append(f"| {r['A']} | {r['B']} | " + " | ".join(f"{r[f'winners_curse_n{k}']:+.5f}" for k in (2, 3, 5, 10)) + " |")
L += ["", "## Val -> board carry (VAL_DAY=4 team-greedy val vs public board)", "", "| pair | val d | board d |", "|---|---|---|"]
for lab, v, bd in carry:
    L.append(f"| {lab} | {'n/a (Luka: fill in)' if v is None else f'{v:+.5f}'} | {bd:+.6f} |")
L += [f"", f"Slope through the origin (pairs with a val delta, {len(kv)}): board = {slope:.2f} x val, SE {slope_se:.2f} "
      "(pairs sharing v94 are not independent: treat the SE as a lower bound).", "",
      "## Proposed rule for the last uploads (coordinator / Luka decide; Adarsh's team greedy makes the file)", "",
      "1. Designate the final file by HONEST val (L18 nested / drop-one numbers), not by the best public number.",
      "2. Override only when a PAIRED public reading of the same two files disagrees with val by > 2 x SE_public (table "
      "above, for the matching pair type).",
      "3. Never choose among more than 2 near-equal files (|val d| < 1 SE_public) by public score alone; the best of n "
      "equal uploads fabricates the winner's-curse amount above.",
      "4. Keep one upload slot on 4 Nov for the final file's paired check against the incumbent.",
      "5. A kept-set gain is confirmable on the board only if it exceeds ~2-3 x SE_public; single +0.00005 keeps are not."]
if norg_lines:
    L += [""] + norg_lines
L += ["", "Leak: val labels only; no eval labels exist; the row-subset SE is a property of the files' val rankings."]
open(A.out, "w").write("\n".join(L) + "\n")
print("\n".join(L))
print(f"\nwrote {A.out}, {stem}.tsv")
