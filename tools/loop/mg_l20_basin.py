#!/usr/bin/env python3
"""L20: basin consolidation. Equal-weight rank average of every magpie sibling that passes the prototype bar as ONE
candidate (mg_basin) + sub-basket arms, gated against the best single sibling and the pool. Zero new fits.

Run from the BOX repo root (reads adx/pool_rg/, box/kept.json, box/gate_log.tsv, data/train.npz, data/eval.npz):

  python tools/loop/mg_l20_basin.py [--min-alone 0.785] [--max-rho 0.90] [--member NAME=VA@ROWS ...] [--exclude RE]
         [--ev-dir GLOB ...] [--reps 20] [--jobs 48] [--no-gate] [--smoke]

Members: box/gate_log.tsv rows (gate PASS/FAIL lines, not NESTED) whose name matches --name-regex (default mg_ / l<n>_
magpie outputs; never mg_basin*) with alone >= --min-alone and rho_within <= --max-rho, newest line per real val path,
plus magpie families in box/kept.json, plus --member. Val rows resolved like mg_gate_nested (<dir>/<stem>_Rva.npy,
mg_l<n>_Rva.npy, --rows-default). Eval twins: kept.json ev for kept members, else <name>_ev.npy (or <name>_ev_seed*.npy,
rank-averaged) in <valdir>/l1, <valdir>, and every --ev-dir glob (default ../jobs/*/data/l1, data/l1, box/work/*/l1,
../job_*/box/work/*/l1), with its <stem>_Rev.npy found next to it.
Arms (each needs >= 2 members): mg_basin (all, equal weight), mg_basin_w (weights alone - 0.78), mg_basin_k (L1 lineage
only: --k-regex, the K / config average), mg_basin_est (the best-alone member of each lineage l<n>: estimator average).
Each arm = mean of rank/(n+1) columns: <out>/<arm>_va.npy in the pool's va_rowidx order + <out>/mg_basin_Rva.npy
(= va_rowidx); if EVERY member of an arm has an eval twin, <out>/l1/<arm>_ev.npy in the pool's ev_rowid order +
<out>/l1/mg_basin_Rev.npy (eval.npz row indices of that order), values strictly in (0,1); otherwise the members that
need a final are listed (JOB-magpie-2 rule: queue their MODE=final line before keeping the arm).
Gates (skipped with --no-gate / --smoke): box/gate.py gate per arm (appends to box/gate_log.tsv as every gate does);
mg_gate_nested.py over [arms + the best single sibling] with base = pool + NON-magpie kept families (paired per fold:
arm minus best sibling), and, if a magpie family is kept, with base = pool + box/kept.json. Nothing is kept: the keep
command is printed for the box to decide (box/kept.json is never written here).
--smoke: outputs under box/work/l20_smoke/, mg_gate_nested --smoke on the non-magpie base, no box/gate.py call.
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
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mg_l18_kept_honest import (NESTED, Box, auc, name_of, read_gate_log, real, resolve_rows,  # noqa: E402
                                run_logged, smoke_name, within_spearman)

ap = argparse.ArgumentParser()
ap.add_argument("--pool", default="adx/pool_rg/pool_r6_rg.npz")
ap.add_argument("--train", default="data/train.npz")
ap.add_argument("--kept", default="box/kept.json")
ap.add_argument("--gate-log", default="box/gate_log.tsv")
ap.add_argument("--rows-default", default="data/s4_Rva.npy")
ap.add_argument("--name-regex", default=r"^(mg_|l\d+_)")
ap.add_argument("--magpie-regex", default=r"^(mg_|l\d+_)", help="which kept families count as magpie")
ap.add_argument("--k-regex", default=r"^mg_l1(?!\d)", help="members of the K / config sub-basket")
ap.add_argument("--min-alone", type=float, default=0.785)
ap.add_argument("--max-rho", type=float, default=0.90)
ap.add_argument("--member", action="append", default=[], help="NAME=VA[@ROWS]; repeatable")
ap.add_argument("--exclude", action="append", default=[], help="regex on member names; repeatable")
ap.add_argument("--ev-dir", action="append", default=None, help="glob of dirs searched for <name>_ev.npy")
ap.add_argument("--out", default="box/work/l20")
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--no-gate", action="store_true")
ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
ap.add_argument("--python", default=sys.executable)
ap.add_argument("--smoke", action="store_true")
A = ap.parse_args()
if A.smoke:
    A.out = A.out.rstrip("/") + "_smoke"; A.no_gate = True
EVD = A.ev_dir or ["../jobs/*/data/l1", "data/l1", "box/work/*/l1", "../job_*/box/work/*/l1"]
os.makedirs(f"{A.out}/l1", exist_ok=True)

box = Box(A.pool, train=A.train)
n = box.N
kept = json.load(open(A.kept)) if os.path.exists(A.kept) else []
kept_by_real = {real(f["val"]): f for f in kept}

# ---------------------------------------------------------------- members
cand = {}                                    # real val path -> dict(name, va, rows)
glog = read_gate_log(A.gate_log)
for _, r in glog.iterrows():
    nm, v = str(r["name"]), str(r["verdict"])
    if not (v.startswith("PASS") or v.startswith("FAIL")) or not re.search(A.name_regex, nm):
        continue
    if nm.startswith("mg_basin") or "smoke" in nm or "_raw" in nm or any(re.search(x, nm) for x in A.exclude):
        continue
    if not (r["alone"] >= A.min_alone and r["rho_within"] <= A.max_rho):
        continue
    if not os.path.exists(r["val"]):
        print(f"  [skip] {nm}: {r['val']} missing", flush=True); continue
    cand[real(r["val"])] = dict(name=nm, va=r["val"], rows=None)
for f in kept:
    if re.search(A.magpie_regex, f["name"]) and not any(re.search(x, f["name"]) for x in A.exclude):
        cand[real(f["val"])] = dict(name=f["name"], va=f["val"], rows=f["val_rows"])
for sp in A.member:
    nm, rest = sp.split("=", 1)
    va, rows = (rest.split("@", 1) + [None])[:2]
    cand[real(va)] = dict(name=nm, va=va, rows=rows)

fixed = Box.blend({**box.pool_cols("va"), **box.kept_cols(kept, "va")})
members, used = [], set()
for rp, m in cand.items():
    if rp in kept_by_real:
        m["rows"] = m["rows"] or kept_by_real[rp]["val_rows"]
    m["rows"] = m["rows"] or resolve_rows(m["va"], name_of(m["va"])) or resolve_rows(m["va"], m["name"], A.rows_default)
    try:
        raw = box.align_va(m["va"], m["rows"])
    except Exception as e:  # noqa: BLE001
        print(f"  [skip] {m['name']}: {e}", flush=True); continue
    nm, k = m["name"], 2
    while m["name"] in used:
        m["name"] = f"{nm}#{k}"; k += 1
    used.add(m["name"])
    m["col"] = rankdata(raw) / (n + 1)
    m["alone"] = auc(m["col"], box.Y); m["rho"] = within_spearman(m["col"], fixed)
    lm = re.match(r"^(?:mg_)?l(\d+)", m["name"]); m["lineage"] = f"l{lm.group(1)}" if lm else m["name"]
    # eval twin
    ev, evrows = None, None
    if rp in kept_by_real:
        ev, evrows = kept_by_real[rp]["ev"], kept_by_real[rp]["ev_rows"]
    else:
        vd = os.path.dirname(m["va"]) or "."
        dirs = [os.path.join(vd, "l1"), vd] + [d for g in EVD for d in sorted(glob.glob(g))]
        for stem in dict.fromkeys([nm, name_of(m["va"])]):
            for d in dirs:
                hits = [os.path.join(d, f"{stem}_ev.npy")]
                hits = hits if os.path.exists(hits[0]) else sorted(glob.glob(os.path.join(d, f"{stem}_ev_seed*.npy")))
                if hits:
                    rv = resolve_rows(hits[0], stem, None, suffix="_Rev.npy", dirs=[d])
                    if rv:
                        ev, evrows = ",".join(hits), rv; break
            if ev:
                break
    m["ev"], m["ev_rows"] = ev, evrows
    members.append(m)
    print(f"  member {m['name']:32s} alone {m['alone']:.5f} rho {m['rho']:.3f} lineage {m['lineage']:6s} "
          f"ev {'yes: ' + ev if ev else 'NO'}", flush=True)
if len(members) < 2:
    sys.exit(f"{len(members)} members pass alone >= {A.min_alone} and rho <= {A.max_rho}: nothing to average")

# ---------------------------------------------------------------- arms
arms = {"mg_basin": [(m, 1.0) for m in members],
        "mg_basin_w": [(m, max(m["alone"] - 0.78, 1e-3)) for m in members]}
km = [m for m in members if re.search(A.k_regex, m["name"])]
arms["mg_basin_k"] = [(m, 1.0) for m in km]
best_per = {}
for m in members:
    if m["lineage"] not in best_per or m["alone"] > best_per[m["lineage"]]["alone"]:
        best_per[m["lineage"]] = m
arms["mg_basin_est"] = [(m, 1.0) for m in best_per.values()]
arms = {k: v for k, v in arms.items() if len(v) >= 2}
for k in ("mg_basin_k", "mg_basin_est"):
    if k in arms and len(arms[k]) == len(arms["mg_basin"]):
        print(f"  note: {k} has the same members as mg_basin (dropped)", flush=True); del arms[k]

np.save(f"{A.out}/mg_basin_Rva.npy", box.vri)
rid = box.rid()
rpos = pd.Series(np.arange(len(rid)), index=rid).reindex(box.erid).values
assert not np.isnan(rpos).any(), "pool ev_rowid not all in eval.npz"
np.save(f"{A.out}/l1/mg_basin_Rev.npy", rpos.astype(np.int64))
EVC = {}
summary = []
for arm, mw in arms.items():
    w = np.array([x for _, x in mw]); w = w / w.sum()
    va = sum(m["col"] * x for (m, _), x in zip(mw, w))
    assert va.min() > 0 and va.max() < 1
    np.save(f"{A.out}/{arm}_va.npy", va)
    rec = dict(arm=arm, n=len(mw), alone=auc(va, box.Y), rho=within_spearman(va, fixed),
               best_member=max(m["alone"] for m, _ in mw), members=",".join(m["name"] for m, _ in mw))
    missing = [m["name"] for m, _ in mw if not m["ev"]]
    if not missing:
        cols = []
        for m, _ in mw:
            if m["name"] not in EVC:
                c = box.ev_col(m["ev"], m["ev_rows"])          # ranks/len in ev_rowid order (gate.py load_ev)
                EVC[m["name"]] = rankdata(c) / (len(c) + 1)
            cols.append(EVC[m["name"]])
        ev = sum(c * x for c, x in zip(cols, w))
        assert ev.min() > 0 and ev.max() < 1
        np.save(f"{A.out}/l1/{arm}_ev.npy", ev)
        rec["ev"] = f"{A.out}/l1/{arm}_ev.npy"
    else:
        rec["ev"] = "needs finals: " + ",".join(missing)
    if arm == "mg_basin" and len(mw) <= 40:
        mr = [within_spearman(a["col"], b["col"]) for i, (a, _) in enumerate(mw) for b, _ in mw[i + 1:]]
        rec["mutual_rho_mean"] = float(np.mean(mr)); rec["mutual_rho_min"] = float(np.min(mr))
    summary.append(rec)
    print(f"ARM {arm:14s} n={len(mw):2d} alone {rec['alone']:.5f} (best member {rec['best_member']:.5f}, "
          f"{rec['alone'] - rec['best_member']:+.5f}) rho vs blend {rec['rho']:.3f}"
          + (f" mutual rho mean {rec['mutual_rho_mean']:.3f} min {rec['mutual_rho_min']:.3f}" if "mutual_rho_mean" in rec else "")
          + f"  ev: {rec['ev']}", flush=True)
pd.DataFrame(summary).to_csv(f"{A.out}/l20_arms.tsv", sep="\t", index=False, float_format="%.6g")
best = max(members, key=lambda m: m["alone"])
print(f"best single sibling: {best['name']} ({best['alone']:.5f})", flush=True)

# ---------------------------------------------------------------- gates
common = ["--pool", A.pool, "--train", A.train, "--rows-default", A.rows_default, "--jobs", str(A.jobs),
          "--reps", str(A.reps), "--nested-reps", "1", "--inner-reps", "1"] + (["--smoke"] if A.smoke else [])
if not A.no_gate:
    for arm in arms:
        run_logged([A.python, "box/gate.py", "gate", "--name", arm, "--val", f"{A.out}/{arm}_va.npy",
                    "--val-rows", f"{A.out}/mg_basin_Rva.npy"], f"{A.out}/gate_{arm}.log")
        print("  " + open(f"{A.out}/gate_{arm}.log").read().strip().splitlines()[-1], flush=True)
cl = f"{A.out}/cands.txt"
with open(cl, "w") as fh:
    order = ["mg_basin", None] + [a for a in arms if a != "mg_basin"]     # smoke keeps the first 2: basin + best sibling
    for arm in order:
        if arm is None:
            fh.write(f"{best['name']} {best['va']} {best['rows']}\n")
        else:
            fh.write(f"{arm} {A.out}/{arm}_va.npy {A.out}/mg_basin_Rva.npy\n")
nomg = [f for f in kept if not re.search(A.magpie_regex, f["name"])]
kj = f"{A.out}/kept_nonmagpie.json"; json.dump(nomg, open(kj, "w"), indent=1)
runs = [("nomg", kj)] + ([("kept", A.kept)] if len(nomg) < len(kept) and not A.smoke else [])
for tag, kfile in runs:
    out = f"{A.out}/nested_{tag}.tsv"
    run_logged([A.python, "-u", NESTED, "--kept", kfile, "--cands", cl, "--out", out] + common, f"{A.out}/nested_{tag}.log")
    stem = re.sub(r"\.tsv$", "", smoke_name(out) if A.smoke else out)
    T = pd.read_csv(f"{stem}.tsv", sep="\t")
    F = pd.read_csv(f"{stem}.folds.tsv", sep="\t")
    print(f"\n[{tag}] base = pool + {'non-magpie kept' if tag == 'nomg' else 'box/kept.json'}")
    for _, r in T.iterrows():
        print(f"  {r['name']:30s} alone {r['alone']:.5f} rho {r['rho_within']:.3f} single {r['single_d']:+.5f} "
              f"SE {r['single_se']:.5f} ({int(r['single_pos'])}/{int(r['n_folds'])})"
              + (f" joint w {r['joint_steps']:.2f}" if "joint_steps" in r and pd.notna(r["joint_steps"]) else ""))
    bcol = f"d_{best['name']}"
    for arm in arms:
        if f"d_{arm}" in F and bcol in F:
            dd = (F[f"d_{arm}"] - F[bcol]).values.reshape(-1, 2)
            se = dd.mean(1).std(ddof=1) / np.sqrt(len(dd)) if len(dd) > 1 else float("nan")
            print(f"  PAIRED {arm} minus {best['name']}: {dd.mean():+.5f} SE {se:.5f} ({int((dd > 0).sum())}/{dd.size} > 0)")
print(f"\nwrote {A.out}/ (arms, l20_arms.tsv, nested TSVs). Nothing kept. If an arm passes and beats the best sibling, the box "
      f"may run: box/gate.py keep --name <arm> --val {A.out}/<arm>_va.npy --val-rows {A.out}/mg_basin_Rva.npy "
      f"--ev {A.out}/l1/<arm>_ev.npy --ev-rows {A.out}/l1/mg_basin_Rev.npy --w <best>  (and drop the members it replaces "
      f"only after L18's drop-one table agrees).")
print(f"done {time.strftime('%m-%d %H:%M')}")
