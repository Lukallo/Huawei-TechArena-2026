#!/usr/bin/env python3
"""mia: one-command PRECHECK for the ratkoV95 CSV (Marsellus 03:14). Read-only: never writes, never uploads.

  python box/mia_precheck.py --csv ratkoV95.csv --p5 P5_ev.(csv|npy) [--p5va P5_va.npy] \
      --comp swap_jb015=magpie_f24jb015bu03_va.npy,magpie_f24jb015bu03_ev.npy \
      --comp gA5=box3_gA5_va.npy,box3_gA5_ev.npy  ...   [--manifest comps.tsv]  [--gates box/gates.tsv]

  --comp NAME=VA,EV     one per component (repeatable); or --manifest with lines "NAME<TAB>VA<TAB>EV" (# comments ok)
  --p5                  P5's ev side: submission-format CSV (rowid,predicted_probability) or .npy in eval.npz r_rowid order
  --p5va                optional P5 val score (pool va_rowidx order) -> per-component corr(comp, P5) ev vs va
  --gates               gates.tsv; every input whose basename appears in its va_file / ev_file columns has its md5 prefix compared
  --expect FILE=MD5     extra expected md5 prefixes (repeatable)
Checks (each row PASS / FAIL, WARN = informational only; exit code 1 if any FAIL):
  (1) CSV: exact header rowid,predicted_probability; 529,390 rows (--n); every eval.npz rowid exactly once (no dups / unknown /
      missing; order is free per the rules, reported vs eval.npz and, with a CSV --p5, vs P5's row order); finite, in [0, 1]; not constant
  (2) per component: va length == pool va_rowidx, ev length == eval rows, all finite; KS(ev, va) after standardising BOTH with
      va's mean/sd (catches shift + scale drift) <= --ks (0.05); mean / sd table (va, ev) and the own-standardised KS (shape only)
  (3) Spearman(CSV, P5 ev) >= --rho (0.995); component x component Pearson matrix on ev vs on va: max |gap| <= --gap (0.05);
      with --p5va also corr(comp, P5) ev vs va per component (gap <= --gap)
  (4) md5 (full + 8-char prefix) of the CSV and every input; mismatch vs --gates / --expect = FAIL
"""
import argparse
import csv
import hashlib
import math
import os
import sys

import numpy as np
from scipy.special import ndtri
from scipy.stats import ks_2samp, rankdata, spearmanr

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True); ap.add_argument("--p5", required=True); ap.add_argument("--p5va")
ap.add_argument("--comp", action="append", default=[]); ap.add_argument("--manifest")
ap.add_argument("--gates", default="box/gates.tsv"); ap.add_argument("--expect", action="append", default=[])
ap.add_argument("--eval", default="data/eval.npz"); ap.add_argument("--pool", default="adx/pool_rg/pool_r6_rg.npz")
ap.add_argument("--n", type=int, default=529390); ap.add_argument("--ks", type=float, default=0.05)
ap.add_argument("--rho", type=float, default=0.995); ap.add_argument("--gap", type=float, default=0.05)
a = ap.parse_args()

rows = []   # (check, verdict, detail)


def add(check, ok, detail="", soft=False):
    rows.append((check, "PASS" if ok else ("WARN" if soft else "FAIL"), detail))   # WARN = informational, not counted


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


E = np.load(a.eval); RID = E["r_rowid"].astype(str); NE = len(RID)
NVA = len(np.load(a.pool)["va_rowidx"]) if os.path.exists(a.pool) else None
add("eval.npz rows == --n", NE == a.n, f"{NE:,} vs {a.n:,}")


def read_csv(p):
    with open(p, newline="", encoding="utf-8") as f:
        hdr = f.readline().rstrip("\r\n"); ids, vals, bad = [], [], 0
        for row in csv.reader(f):
            if len(row) != 2:
                bad += 1; continue
            ids.append(row[0])
            try:
                vals.append(float(row[1]))
            except ValueError:
                vals.append(float("nan")); bad += 1
    return hdr, np.array(ids, dtype=str), np.array(vals, dtype=np.float64), bad


# ---------------------------------------------------------------- (1) CSV
hdr, ids, pred, bad = read_csv(a.csv)
add("(1) CSV header", hdr == "rowid,predicted_probability", repr(hdr))
add("(1) CSV row count", len(ids) == a.n and bad == 0, f"{len(ids):,} rows, {bad} malformed")
same = len(ids) == NE and bool(np.array_equal(ids, RID))
nd = len(ids) - len(np.unique(ids))
perm = nd == 0 and len(ids) == NE and bool(np.array_equal(np.sort(ids), np.sort(RID)))
# official rule (INSTRUCTIONS / verify_sub.py): every eval rowid exactly once, no unknown ids; row ORDER is free
add("(1) rowids = every eval rowid exactly once", perm,
    ("exact eval.npz order" if same else "permutation of eval.npz rowids") if perm else
    f"dups {nd}, missing {len(np.setdiff1d(RID, ids)):,}, unknown {len(np.setdiff1d(ids, RID)):,}")
if a.p5.endswith(".csv"):   # informational order check vs the shipped P5 CSV (builds write the previous submission's row order)
    _p5ids = read_csv(a.p5)[1]
    add("(1) row order == P5 CSV row order", bool(np.array_equal(ids, _p5ids)), "same order as P5" if np.array_equal(ids, _p5ids) else
        f"differs (exact eval.npz order: {same}); not a format error, values are realigned by rowid for (3)", soft=True)
fin = np.isfinite(pred)
add("(1) values finite, no NaN", bool(fin.all()), f"{int((~fin).sum())} non-finite")
add("(1) values in [0, 1]", bool(((pred >= 0) & (pred <= 1))[fin].all()), f"min {np.nanmin(pred):.6g} max {np.nanmax(pred):.6g}")
add("(1) not constant / ties", np.unique(pred[fin]).size > 0.5 * fin.sum(), f"{np.unique(pred[fin]).size:,} distinct values")


# ---------------------------------------------------------------- inputs
def load_ev_score(p):
    if p.endswith(".csv"):
        h, i, v, b = read_csv(p)
        if not np.array_equal(i, RID):   # realign to eval order
            pos = {r: k for k, r in enumerate(i)}; idx = np.array([pos.get(r, -1) for r in RID])
            assert (idx >= 0).all(), f"{p}: rowids missing vs eval.npz"
            v = v[idx]
        return v
    return np.load(p).astype(np.float64).ravel()


comps = {}
for s in a.comp:
    name, files = s.split("=", 1); va, ev = files.split(","); comps[name] = (va, ev)
if a.manifest:
    for ln in open(a.manifest):
        if ln.strip() and not ln.startswith("#"):
            name, va, ev = ln.rstrip("\n").split("\t")[:3]; comps[name] = (va, ev)

P5 = load_ev_score(a.p5)
add("P5 ev length / finite", len(P5) == NE and bool(np.isfinite(P5).all()), f"{len(P5):,}")

# ---------------------------------------------------------------- (2) per-component distributions
tbl = []; V, Ev = {}, {}
for name, (pva, pev) in comps.items():
    va = np.load(pva).astype(np.float64).ravel(); ev = np.load(pev).astype(np.float64).ravel()
    okl = len(ev) == NE and (NVA is None or len(va) == NVA)
    okf = bool(np.isfinite(va).all() and np.isfinite(ev).all())
    add(f"(2) {name} lengths / finite", okl and okf, f"va {len(va):,}{'' if NVA is None else f' (pool {NVA:,})'} ev {len(ev):,}; finite {okf}")
    if not (okl and okf):
        continue
    mu, sd = va.mean(), va.std() + 1e-12
    ks = ks_2samp((va - mu) / sd, (ev - mu) / sd).statistic
    ks_shape = ks_2samp((va - mu) / sd, (ev - ev.mean()) / (ev.std() + 1e-12)).statistic
    add(f"(2) {name} KS(ev, va) va-standardised <= {a.ks}", ks <= a.ks, f"KS {ks:.4f} (shape-only {ks_shape:.4f})")
    tbl.append((name, va.mean(), va.std(), ev.mean(), ev.std(), ks, ks_shape)); V[name], Ev[name] = va, ev

# ---------------------------------------------------------------- (3) correlations
pe = pred
if not same and perm:   # permuted ids: realign to eval.npz order for (3)
    pos = {r: k for k, r in enumerate(ids)}; pe = pred[np.array([pos[r] for r in RID])]
if fin.all() and len(pe) == NE:
    rho = spearmanr(pe, P5).correlation
    add(f"(3) Spearman(CSV, P5 ev) >= {a.rho}", rho >= a.rho, f"rho {rho:.5f}")
names = list(V)
if len(names) >= 2:
    Cv = np.corrcoef(np.vstack([V[k] for k in names])); Ce = np.corrcoef(np.vstack([Ev[k] for k in names]))
    G = np.abs(Ce - Cv); i, j = np.unravel_index(np.argmax(G), G.shape)
    add(f"(3) component corr matrix ev vs va, max |gap| <= {a.gap}", G.max() <= a.gap,
        f"max gap {G.max():.4f} at {names[i]} x {names[j]} (va {Cv[i, j]:+.3f}, ev {Ce[i, j]:+.3f})")
if a.p5va:
    p5va = np.load(a.p5va).astype(np.float64).ravel(); zp_va = ndtri(rankdata(p5va) / (len(p5va) + 1)); zp_ev = ndtri(rankdata(P5) / (NE + 1))
    for k in names:
        if len(V[k]) != len(p5va):
            add(f"(3) {k} corr(comp, P5) ev vs va", False, "P5 va length mismatch"); continue
        cv, ce = np.corrcoef(V[k], zp_va)[0, 1], np.corrcoef(Ev[k], zp_ev)[0, 1]
        add(f"(3) {k} corr(comp, P5) ev vs va gap <= {a.gap}", abs(ce - cv) <= a.gap, f"va {cv:+.4f} ev {ce:+.4f}")

# ---------------------------------------------------------------- (4) md5
exp = {}
if a.gates and os.path.exists(a.gates):
    hd = None
    for ln in open(a.gates):
        f = ln.rstrip("\n").split("\t")
        if hd is None:
            hd = f; continue
        r = dict(zip(hd, f))
        for fk, mk in (("va_file", "va_md5"), ("ev_file", "ev_md5")):
            fn, m = r.get(fk, "-"), r.get(mk, "-")
            if fn not in ("", "-") and m not in ("", "-") and len(m) >= 6:
                exp.setdefault(fn, set()).add(m.lower())
for s in a.expect:
    fn, m = s.split("="); exp.setdefault(os.path.basename(fn), set()).add(m.lower())
files = [("CSV", a.csv), ("P5 ev", a.p5)] + ([("P5 va", a.p5va)] if a.p5va else []) + \
        [(f"{k} {side}", p) for k, (pva, pev) in comps.items() for side, p in (("va", pva), ("ev", pev))]
md5s = []
for lab, p in files:
    m = md5(p); md5s.append((lab, os.path.basename(p), m)); want = exp.get(os.path.basename(p))
    if want:
        add(f"(4) md5 {lab} vs registry", any(m.startswith(w) for w in want), f"{m[:8]} vs {sorted(want)}")

# ---------------------------------------------------------------- report
print("\n== component distributions (raw) ==")
print(f"{'component':24s} {'va mean':>10s} {'va sd':>9s} {'ev mean':>10s} {'ev sd':>9s} {'KS':>7s} {'KSshape':>8s}")
for n_, m1, s1, m2, s2, k1, k2 in tbl:
    print(f"{n_:24s} {m1:+10.5f} {s1:9.5f} {m2:+10.5f} {s2:9.5f} {k1:7.4f} {k2:8.4f}{'  <-- FLAG' if k1 > a.ks else ''}")
print("\n== md5 ==")
for lab, fn, m in md5s:
    print(f"{lab:24s} {m[:8]}  {m}  {fn}")
print("\n== PRECHECK ==")
w = max(len(r[0]) for r in rows)
for c, v, d in rows:
    print(f"{v}  {c:{w}s}  {d}")
nf = sum(v == "FAIL" for _, v, _ in rows)
print(f"\nOVERALL: {'PASS' if nf == 0 else f'FAIL ({nf} failing checks)'}  csv md5 {md5s[0][2][:8]}")
sys.exit(1 if nf else 0)
