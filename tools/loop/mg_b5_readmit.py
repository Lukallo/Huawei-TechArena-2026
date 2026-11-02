#!/usr/bin/env python3
"""B5: ONE joint nested re-admission of every box/gate_log.tsv candidate (PASS and FAIL) against the FULL current base
(r6_rg pool + every box/kept.json family), then, only on a PASS, a refit + L31 bag48_probit_all CANDIDATE on
base + re-admitted. Weights only, no model fitting. QUEUE.md B5 / BIGSTEP.md Round 2.

Run from the BOX repo root (reads adx/pool_rg/, box/kept.json, box/gate_log.tsv, data/train.npz, data/eval.npz):

  python tools/loop/mg_b5_readmit.py [--reps 20] [--nested-reps 10] [--inner-reps 2] [--greedy-max 8] [--jobs 48]
         [--ev-map FILE] [--skip-nested] [--force-bag] [--partial-bag] [--smoke]

Candidates: every gate_log line, dedup by real val path; skipped (listed in <work>/cands_skipped.tsv): val file
missing, kept families (by real val path), *_raw* / smoke names, --exclude-cands (default d64), row file not resolvable
or wrong length. Candidates WITHOUT an eval file are kept for the nested test (a re-admitted FAIL family needs its final
built first: QUEUE B5) and flagged `ev=missing`. Names: gate_log name minus _re<k>; duplicates get _dup<k> (no '#').
Steps:
  1. mg_gate_nested.py --nested-mode greedy --null (base = pool + box/kept.json, --greedy-max 8, 20 reps, 10 nested
     reps x 2 halves = 20 outer folds, inner 2 x 2) -> <work>/nested_b5.tsv + .summary.tsv + .folds.tsv.
  2. Verdict (B5 bars, nested greedy OUTER mean): PASS >= +0.00010 AND null max <= +0.00003; BAND +0.00004..+0.00010
     (-> B6; also an outer >= +0.00010 with null max > +0.00003); DEAD < +0.00004 (QUEUE: <= +0.00003 = DEAD, B6 dead).
     Re-admitted = picked by the nested greedy in >= --adopt-frac (0.7 = 7/10) of the outer folds.
  3. Weights: full-val Caruana-48 (rank columns, house rule) over base + re-admitted (in-sample, a list only), next to
     each candidate's joint mean steps/48 from step 1.
  4. Only on PASS (or --force-bag; always in --smoke): <work>/kept_b5.json = box/kept.json + re-admitted entries
     (name/val/val_rows/ev/ev_rows/w = full-val steps, min 1), then mg_l31_blendbake.py --kept <work>/kept_b5.json
     --fams all --recipe bag48_probit_all --write (steps 48, no honest / stable arms) -> CANDIDATE CSV
     `box_b5_readmit_bag.csv` (rowid order of submission_r6_rg.csv), paired vs box_r7joint_bag.csv. A re-admitted
     family with no eval file blocks the CSV (build its final, give --ev-map, rerun with --skip-nested) unless
     --partial-bag (then it is left out of the bag set and the report says so).
Outputs: box/b5_readmit.md, box/b5_readmit.tsv (one row per candidate), <work>/ (cands, nested files, l31 files).
Never writes box/kept.json. The CSV is a box CANDIDATE only: not for upload by the box, Luka picks.
--smoke: mg_gate_nested --smoke (2 candidates, 2 reps, 16 steps), blendbake --smoke on base + whatever the smoke
re-admits; every output under <work>_smoke/ with _smoke names.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import glob
import json
import re
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mg_l18_kept_honest import (NESTED, Box, auc, caruana, load_row_weights, name_of, read_gate_log,  # noqa: E402
                                real, resolve_rows, run_logged, smoke_name, summary_of)

BAKE = os.path.join(HERE, "mg_l31_blendbake.py")
RECIPE = "bag48_probit_all"
PASS_BAR, BAND_LO, NULL_BAR = 1.0e-4, 4.0e-5, 3.0e-5

ap = argparse.ArgumentParser()
ap.add_argument("--pool", default="adx/pool_rg/pool_r6_rg.npz")
ap.add_argument("--kept", default="box/kept.json")
ap.add_argument("--gate-log", default="box/gate_log.tsv")
ap.add_argument("--train", default="data/train.npz")
ap.add_argument("--eval", default="data/eval.npz")
ap.add_argument("--rows-default", default="data/s4_Rva.npy")
ap.add_argument("--ev-rows-default", default="data/final_Rev.npy")
ap.add_argument("--exclude-cands", default="d64", help="comma regexes on candidate names to skip")
ap.add_argument("--ev-map", help="file with lines 'name ev_path ev_rows' overriding the eval-file lookup")
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--nested-reps", type=int, default=10)
ap.add_argument("--inner-reps", type=int, default=2)
ap.add_argument("--greedy-max", type=int, default=8)
ap.add_argument("--adopt-frac", type=float, default=0.7)
ap.add_argument("--steps", type=int, default=48)
ap.add_argument("--bar", type=float, default=5e-5, help="inner greedy bar of mg_gate_nested")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--skip-nested", action="store_true", help="reuse <work>/nested_b5.tsv")
ap.add_argument("--force-bag", action="store_true", help="write the bag candidate even when the verdict is not PASS")
ap.add_argument("--partial-bag", action="store_true", help="leave re-admitted families without an eval file out")
ap.add_argument("--bake-inner-reps", type=int, default=4)
ap.add_argument("--ref-csv", default="box_r7joint_bag.csv", help="current file to compare the candidate with")
ap.add_argument("--work", default="box/work/b5")
ap.add_argument("--out-csv", default="box_b5_readmit_bag.csv")
ap.add_argument("--out-md", default="box/b5_readmit.md")
ap.add_argument("--out-tsv", default="box/b5_readmit.tsv")
ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
ap.add_argument("--python", default=sys.executable)
ap.add_argument("--only-cands", default="", help="B10: comma regexes; keep only candidates whose name matches one "
                "(default empty = every candidate)")
ap.add_argument("--weights", help="B10: row-weight .npy (pool va_rowidx order) passed to mg_gate_nested and the bake, "
                "and used in the full-val Caruana (default off = unchanged)")
ap.add_argument("--smoke", action="store_true")
A = ap.parse_args()
A.work = A.work.rstrip("/")
if A.smoke:
    A.work += "_smoke"
    A.out_md = os.path.join(A.work, "b5_readmit_smoke.md")
    A.out_tsv = os.path.join(A.work, "b5_readmit_smoke.tsv")
W = A.work
os.makedirs(W, exist_ok=True)
for p in (A.out_csv, A.out_md, A.out_tsv, f"{W}/kept_b5.json"):
    assert real(p) != real(A.kept), "refusing to write over box/kept.json"
EXCL = [x for x in A.exclude_cands.split(",") if x]
ONLY = [x for x in A.only_cands.split(",") if x]
T0 = time.time()

# ================================================================ 0. base
box = Box(A.pool, train=A.train, eval_npz=A.eval)
Y, N = box.Y, box.N
WV = load_row_weights(A.weights, N) if A.weights else None
WARGS = ["--weights", A.weights] if A.weights else []
if WV is not None:
    print(f"ROW-WEIGHTED AUC (B10): {A.weights}", flush=True)
kept = json.load(open(A.kept)) if os.path.exists(A.kept) else []
print(f"base: pool {list(box.W)} + kept {[f['name'] for f in kept]} ({len(kept)} families; box/kept.json only read)",
      flush=True)


# ================================================================ 1. candidates (mg_l32_norg.py's scan, no drop list)
def ev_rows_for(ev, d0, stem):
    n = np.load(ev.split(",")[0], mmap_mode="r").size
    dirs = list(dict.fromkeys([os.path.dirname(ev), d0, os.path.dirname(os.path.dirname(ev))]))
    tries = [resolve_rows(ev, stem, suffix="_Rev.npy", dirs=dirs)]
    tries += [os.path.join(d, f) for d in dirs for f in ("final_Rev.npy", "pool_Rev.npy")]
    for d in dirs:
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
    if not hits and "/jobs/" in rv:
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
    why = ("kept" if rp in kept_real else "raw/smoke" if re.search(r"_raw|smoke", nm) or re.search(r"_raw|smoke", va)
           else "--exclude-cands" if any(re.search(x, nm) for x in EXCL)
           else "--only-cands" if ONLY and not any(re.search(x, nm) for x in ONLY) else None)
    if why:
        skipped.append((nm, why)); continue
    rows = resolve_rows(va, name_of(va)) or resolve_rows(va, nm) or A.rows_default
    try:
        n_rows = np.load(rows, mmap_mode="r").size
        assert n_rows == np.load(va, mmap_mode="r").size, f"{n_rows} rows vs val length"
    except Exception as e:  # noqa: BLE001
        skipped.append((nm, f"row file {rows}: {e}")); continue
    ev = find_ev(nm, va)
    nm = nm.replace("#", "_")
    k, b0 = 2, nm
    while nm in used:
        nm = f"{b0}_dup{k}"; k += 1
    used.add(nm)
    cands.append(dict(name=nm, verdict=str(r["verdict"]), val=va, val_rows=rows, ev=ev[0] if ev else "",
                      ev_rows=ev[1] if ev else ""))
with open(f"{W}/cands.txt", "w") as fh:
    fh.write("# name va rows  (B5: every gate_log val file vs pool + box/kept.json)\n")
    fh.writelines(f"{c['name']} {c['val']} {c['val_rows']}\n" for c in cands)
pd.DataFrame(skipped, columns=["name", "why"]).to_csv(f"{W}/cands_skipped.tsv", sep="\t", index=False)
pd.DataFrame(cands, columns=["name", "verdict", "val", "val_rows", "ev", "ev_rows"]).to_csv(
    f"{W}/cands_full.tsv", sep="\t", index=False)                         # B10 reads ev paths from here
print(f"{len(cands)} candidates ({sum(bool(c['ev']) for c in cands)} with eval files); skipped {len(skipped)} "
      f"(see {W}/cands_skipped.tsv)", flush=True)
if not cands:
    sys.exit("no candidates")
CANDD = {c["name"]: c for c in cands}

# ================================================================ 2. nested greedy + null vs pool + kept
out_n = f"{W}/nested_b5.tsv"
if not A.skip_nested:
    run_logged([A.python, "-u", NESTED, "--pool", A.pool, "--kept", A.kept, "--cands", f"{W}/cands.txt",
                "--train", A.train, "--rows-default", A.rows_default, "--reps", str(A.reps),
                "--nested-reps", str(min(A.reps, A.nested_reps)), "--inner-reps", str(A.inner_reps),
                "--nested-mode", "greedy", "--greedy-max", str(A.greedy_max), "--null", "--bar", str(A.bar),
                "--steps", str(A.steps), "--seed", str(A.seed), "--jobs", str(A.jobs), "--out", out_n]
               + (["--smoke"] if A.smoke else []) + WARGS, f"{W}/nested_b5.log")
nf = smoke_name(out_n) if A.smoke else out_n
assert os.path.exists(nf), f"missing {nf}"
TN = pd.read_csv(nf, sep="\t")
SN = summary_of(re.sub(r"\.tsv$", "", nf))


def g(metric, col="mean"):
    return float(SN.loc[metric, col]) if metric in SN.index else float("nan")


M_OUT, M_IN = "nested greedy: outer (honest)", "nested greedy: inner summed (optimistic)"
M_NULL, M_JOINT = "null: max_j of null mean (chance best-of-N)", "joint (base + all candidates) vs base"
outer, outer_se, null_max = g(M_OUT), g(M_OUT, "se"), g(M_NULL)
if not np.isfinite(outer):
    sys.exit(f"no '{M_OUT}' row in the nested summary ({nf})")
if outer >= PASS_BAR and null_max <= NULL_BAR:
    verdict, nxt = "PASS", "build finals for re-admitted FAIL families, then the refit + bag candidate"
elif outer >= BAND_LO:
    verdict, nxt = "BAND", "selection noise is binding -> B6 (pooled VAL_DAY 4+5)"
else:
    verdict, nxt = "DEAD", "selection is not the lever; B6 dead with it"
print(f"\nB5 nested greedy OUTER {outer:+.5f} SE {outer_se:.5f}; null max {null_max:+.5f}; joint-all "
      f"{g(M_JOINT):+.5f} SE {g(M_JOINT, 'se'):.5f} -> VERDICT {verdict} ({nxt})", flush=True)

TN["sel_frac"] = TN["greedy_sel"] / TN["nest_folds"]
adopted = [r["name"] for _, r in TN.sort_values("sel_frac", ascending=False).iterrows()
           if r["sel_frac"] >= A.adopt_frac and r["name"] in CANDD]
no_ev = [n for n in adopted if not CANDD[n]["ev"]]
print(f"re-admitted (greedy pick in >= {A.adopt_frac:.0%} of outer folds): {adopted or 'none'}; "
      f"without eval file: {no_ev or 'none'}", flush=True)

# ================================================================ 3. full-val Caruana weights over base + re-admitted
COLS = {**box.pool_cols("va"), **box.kept_cols(kept, "va")}
for nm in adopted:
    COLS[nm] = (box.va_col(CANDD[nm]["val"], CANDD[nm]["val_rows"]), 1.0)
NAMES = list(COLS)
X = np.column_stack([COLS[k][0] for k in NAMES]).astype(np.float32)
w_full = caruana(X, Y, A.steps, WV)
WFULL = {k: int(c) for k, c in zip(NAMES, w_full)}
NB = len(NAMES) - len(adopted)
w_base = caruana(X[:, :NB], Y, A.steps, WV)
ins_adm = auc(X.astype(np.float64) @ w_full, Y, WV)
ins_base = auc(X[:, :NB].astype(np.float64) @ w_base, Y, WV)
print(f"full-val Caruana-{A.steps} (in-sample): base+re-admitted {ins_adm:.5f} vs base {ins_base:.5f}; weights "
      f"{ {k: c for k, c in WFULL.items() if c} }", flush=True)

# ================================================================ 4. bag candidate (PASS / --force-bag / --smoke)
bag_set = [n for n in adopted if CANDD[n]["ev"]]
bag_note, bag_w = "not run", ""
if verdict == "PASS" or A.force_bag or A.smoke:
    if no_ev and not A.partial_bag and not A.smoke:
        bag_note = (f"NOT written: re-admitted families without an eval file {no_ev}: build their finals, map them "
                    "with --ev-map and rerun with --skip-nested (or --partial-bag)")
    else:
        kb = [dict(f) for f in kept] + [dict(name=n, val=CANDD[n]["val"], val_rows=CANDD[n]["val_rows"],
                                             ev=CANDD[n]["ev"], ev_rows=CANDD[n]["ev_rows"],
                                             w=max(1, WFULL.get(n, 0)), src="B5 re-admitted (gate_log)")
                                        for n in bag_set]
        json.dump(kb, open(f"{W}/kept_b5.json", "w"), indent=1)
        bl = f"{W}/l31_b5.log"
        run_logged([A.python, "-u", BAKE, "--pool", A.pool, "--kept", f"{W}/kept_b5.json", "--fams", "all",
                    "--train", A.train, "--eval", A.eval, "--steps", "48", "--ref-steps", "48", "--no-honest",
                    "--no-stable", "--inner-reps", str(A.bake_inner_reps), "--reps", str(A.reps), "--write",
                    "--recipe", RECIPE, "--out-csv", A.out_csv, "--refit-csv", A.ref_csv, "--work", f"{W}/l31",
                    "--out-md", f"{W}/l31_b5.md", "--risk-md", f"{W}/l33_b5.md", "--seed", str(A.seed),
                    "--jobs", str(A.jobs)] + (["--smoke"] if A.smoke else []) + WARGS, bl)
        LOG = open(bl).read().splitlines()
        bag_w = next((x.strip() for x in LOG if x.strip().startswith("weights (share x100)")), "")
        wl = next((x.strip() for x in reversed(LOG) if x.startswith("Write:")), "Write: (line not found)")
        bag_note = (f"{wl} Bag set = base + {bag_set}" + (f"; LEFT OUT (no eval file): {no_ev}" if no_ev else "")
                    + f". L31 table: `{W}/l31_b5.md` ({'smoke paths' if A.smoke else 'nested d vs R = fit48_rank_all'})")
else:
    bag_note = f"not run (verdict {verdict}; the bag is built only on PASS, --force-bag overrides)"

# ================================================================ report
TN["readmit"] = TN["name"].isin(adopted)
TN["full_w48"] = TN["name"].map(lambda n: WFULL.get(n, 0))
TN["gate_verdict"] = TN["name"].map(lambda n: CANDD.get(n, {}).get("verdict", ""))
TN["ev"] = TN["name"].map(lambda n: CANDD.get(n, {}).get("ev", "") or "missing")
keep_cols = [c for c in ["name", "gate_verdict", "readmit", "greedy_sel", "nest_folds", "sel_frac", "full_w48",
                         "joint_steps", "single_d", "single_se", "single_pos", "n_folds", "null_d", "va", "ev"]
             if c in TN.columns]
TN.sort_values(["sel_frac", "single_d"], ascending=False)[keep_cols].to_csv(A.out_tsv, sep="\t", index=False,
                                                                              float_format="%.6g")
L = [f"# B5 joint nested re-admission vs pool + kept ({time.strftime('%Y-%m-%d %H:%M')}{', SMOKE' if A.smoke else ''})",
     "", f"Base: pool {list(box.W)} + kept {[f['name'] for f in kept]}. Candidates: {len(cands)} gate_log val files "
     f"(`{W}/cands.txt`), skipped {len(skipped)} (`{W}/cands_skipped.tsv`). mg_gate_nested --nested-mode greedy "
     f"--greedy-max {A.greedy_max} --null, {A.reps} reps, nested {min(A.reps, A.nested_reps)} reps x 2 outer halves, "
     f"inner {A.inner_reps} x 2." + (f" ROW-WEIGHTED AUC (B10 --weights {A.weights})." if A.weights else "")
     + (f" --only-cands {A.only_cands}." if ONLY else ""), "",
     f"## VERDICT: **{verdict}** -- {nxt}", "",
     f"Bars: PASS outer >= +{PASS_BAR:.5f} and null max <= +{NULL_BAR:.5f}; BAND +{BAND_LO:.5f}..+{PASS_BAR:.5f}; "
     f"DEAD < +{BAND_LO:.5f}.", "",
     "| metric | mean | SE | folds > 0 | note |", "|---|---|---|---|---|"]
for m in (M_OUT, M_IN, "nested greedy: optimism inner-outer", M_NULL, "null: per-fold max_j null delta", M_JOINT,
          "nested best-pass: outer (honest)", "best single by (a), optimistic"):
    if m in SN.index:
        s = SN.loc[m]
        L.append(f"| {m} | {s['mean']:+.5f} | {s['se']:.5f} | {int(s['pos'])}/{int(s['n'])} | {s.get('note', '')} |")
L += ["", f"## Re-admitted (greedy pick in >= {A.adopt_frac:.0%} of outer folds): {adopted or 'none'}", "",
      f"Without eval file (need a final build before any CSV): {no_ev or 'none'}", "",
      f"Full-val Caruana-{A.steps} over base + re-admitted (IN-SAMPLE, a weight list, not the expectation): "
      f"{ins_adm:.5f} vs base refit {ins_base:.5f}; steps/{A.steps}: {', '.join(f'{k} {c}' for k, c in WFULL.items() if c)}",
      "", "| candidate | gate | greedy sel | full-val w/48 | joint w/48 | single d | SE | folds > 0 | null d | ev |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for _, r in TN.sort_values(["sel_frac", "single_d"], ascending=False).head(25).iterrows():
    L.append(f"| {r['name']}{' **(re-admit)**' if r['readmit'] else ''} | {r['gate_verdict']} | "
             f"{int(r['greedy_sel'])}/{int(r['nest_folds'])} | {int(r['full_w48'])} | {r.get('joint_steps', np.nan):.2f} | "
             f"{r['single_d']:+.5f} | {r['single_se']:.5f} | {int(r['single_pos'])}/{int(r['n_folds'])} | "
             f"{r.get('null_d', np.nan):+.5f} | {'yes' if r['ev'] != 'missing' else 'MISSING'} |")
L += ["", f"Full table: `{A.out_tsv}`.", "", f"## Bag candidate ({RECIPE}, mg_l31_blendbake.py)", "", bag_note]
if bag_w:
    L += ["", f"Bag {bag_w}"]
L += ["", "CANDIDATE ONLY: not for upload by the box, nothing written to box/kept.json; Luka picks the final file.",
      "Leak: val labels only; re-admission selected inside outer train halves and scored on the test halves; eval "
      "files are our own day-7 finals; no eval labels.", "", f"Runtime {(time.time() - T0) / 60:.1f} min."]
open(A.out_md, "w").write("\n".join(L) + "\n")
print("\n".join(L))
print(f"\nwrote {A.out_md}, {A.out_tsv}; work {W}/\nVERDICT B5: {verdict} outer {outer:+.5f} SE {outer_se:.5f} "
      f"null max {null_max:+.5f} re-admitted {adopted}\nB5_DONE{' (SMOKE)' if A.smoke else ''}")
