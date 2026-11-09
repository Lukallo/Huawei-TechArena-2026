#!/usr/bin/env python3
"""L18: honest value of the box's WHOLE kept set before the final pick. Evaluation only (no model fitting).

Run from the BOX repo root (reads adx/pool_rg/, box/kept.json, box/gate_log.tsv, data/train.npz, data/eval.npz):

  python tools/loop/mg_l18_kept_honest.py [--reps 20] [--greedy-max 12] [--iterate] [--bag] [--jobs 48] [--smoke]

Steps (each gate is tools/loop/mg_gate_nested.py, run as a subprocess; house rule = box/gate.py's Caruana refit):
  1. candidates = every family in box/kept.json + every PASS line of box/gate_log.tsv whose val file is not already
     kept (dedup by real path; the newest PASS line per file); writes <work>/kept_all.txt.
  (a) nested-greedy over all of them with base = the r6_rg pool ALONE (--no-kept): the nested-greedy outer delta is the
     honest value of "autokeep as a procedure", next to the sum of the one-at-a-time deltas and the joint Caruana.
  (b) drop-one: for each kept family f, base = pool + (kept minus f), candidate f: f's marginal value vs the OTHER kept
     families, mean +- SE over --reps x 2 outer halves. --iterate: backward elimination (drop the worst failing family by
     mean/SE, recompute drop-one for the rest, until every family passes).
  (c) rule: a family stays iff drop-one mean >= --bar (+0.00005) AND mean >= --se-k (2) x SE. Writes box/kept_l18.json
     (kept.json minus the dropped families, same weights; box/kept.json is NEVER written: autokeep owns it) and
     box_l18_honest.csv (pool + kept_l18, fixed weights as box/gate.py write; rowid order of submission_r6_rg.csv;
     values rank/(n+1), strictly in (0,1)). Full-val AUC + 4-fold numbers (box/gate.py's fold hash) of both sets.
  (e) if anything was dropped, or with --bag: one more nested run with base = pool + kept_l18 and candidates = the dropped
     families: its joint delta = (Caruana over the autokeep set) - (Caruana over the honest set) on outer halves.
     --bag adds the rider (mg_gate_nested.py --bag-weights): Caruana weights averaged over 8 inner halves vs one
     fit-on-train, both scored on the outer test halves, and the mean step counts over the train halves (<stem>.bagw.json).
Outputs: box/l18_kept_audit.md (table + summaries), <work>/ (lists, kept_minus_*.json, nested TSVs, logs).
--smoke: mg_gate_nested --smoke for every run (2 candidates, 2 reps, 16 steps), at most 2 drop-one families, every
output under box/work/l18_smoke/ with _smoke names (no box/kept_l18.json, no box_l18_honest.csv).

This file also holds the shared loaders imported by mg_l19_pick.py and mg_l20_basin.py (Box, auc, caruana, ...).
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import json
import math
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
NESTED = os.path.join(HERE, "mg_gate_nested.py")
EVAL_PUBLIC, EVAL_PRIVATE = 158_817, 370_573          # INSTRUCTIONS.md: 30% / 70% of the eval rows


# ================================================================ shared helpers (imported by L19 / L20)
def nrm(x):
    return rankdata(x) / len(x)


def auc(s, yb, w=None):
    """Plain AUC; with row weights w (B10) the weighted Mann-Whitney AUC (= sklearn roc_auc_score(sample_weight=w))."""
    if w is not None:
        return float(wauc_cols(s, yb, w))
    yb = np.asarray(yb, bool); n1 = int(yb.sum()); n0 = len(yb) - n1
    return float((rankdata(s)[yb].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def wauc_cols(S, yb, w):
    """B10: weighted Mann-Whitney AUC of every column of S (pair weight w_pos * w_neg, ties count 1/2), i.e. sklearn
    roc_auc_score(y, s, sample_weight=w); equals the plain rank AUC at w = 1. One argsort per column, tie groups summed
    with bincount. 1-D S -> scalar."""
    S = np.asarray(S); one = S.ndim == 1
    if one:
        S = S[:, None]
    yb = np.asarray(yb, bool); w = np.asarray(w, np.float64)
    n, m = S.shape
    assert len(yb) == n and len(w) == n, "wauc_cols: length mismatch"
    wp = np.where(yb, w, 0.0); wn = w - wp
    o = np.argsort(S, axis=0, kind="stable")
    ss = np.take_along_axis(S, o, 0)
    new = np.empty((n, m), bool); new[0] = True; new[1:] = ss[1:] != ss[:-1]
    gid = (np.cumsum(new, 0) - 1 + (np.arange(m, dtype=np.int64) * n)[None, :]).ravel()
    GP = np.bincount(gid, weights=wp[o].ravel(), minlength=n * m).reshape(m, n)
    GN = np.bincount(gid, weights=wn[o].ravel(), minlength=n * m).reshape(m, n)
    a = (GP * (np.cumsum(GN, 1) - 0.5 * GN)).sum(1) / (wp.sum() * wn.sum())
    return float(a[0]) if one else a


def load_row_weights(path, n):
    """B10 row-weight file (pool va_rowidx order): length n, finite, > 0."""
    w = np.load(path).ravel().astype(np.float64)
    assert len(w) == n, f"{path}: {len(w)} weights vs {n} pool val rows"
    assert np.isfinite(w).all() and (w > 0).all(), f"{path}: weights must be finite and > 0"
    return w


def within_spearman(a, b):
    Ra = rankdata(np.asarray(a).reshape(-1, 10), axis=1); Rb = rankdata(np.asarray(b).reshape(-1, 10), axis=1)
    Ra -= Ra.mean(1, keepdims=True); Rb -= Rb.mean(1, keepdims=True)
    den = np.sqrt((Ra * Ra).sum(1) * (Rb * Rb).sum(1)); ok = den > 0
    return float(((Ra * Rb).sum(1)[ok] / den[ok]).mean())


def caruana(Xs, yb, steps=48, w=None):
    """box/gate.py's Caruana (as mg_gate_nested.py): add the column maximising the AUC of the running mean, first on ties.
    w (B10): row weights -> the weighted AUC is maximised instead."""
    yb = np.asarray(yb, bool); n, m = Xs.shape; n1 = int(yb.sum()); n0 = n - n1; c0 = n1 * (n1 + 1) / 2
    cnt = np.zeros(m, np.int64); acc = np.zeros(n)
    for _ in range(steps):
        if w is not None:
            a = wauc_cols(acc[:, None] + Xs, yb, w)
            j = int(np.argmax(a)); cnt[j] += 1; acc += Xs[:, j]
            continue
        R = rankdata(acc[:, None] + Xs, axis=0)
        a = (R[yb].sum(0) - c0) / (n1 * n0)
        j = int(np.argmax(a)); cnt[j] += 1; acc += Xs[:, j]
    return cnt


def name_of(p):
    b = os.path.basename(p)
    for suf in ("_pva_bag.npy", "_va.npy", ".npy"):
        if b.endswith(suf):
            b = b[: -len(suf)]; break
    return b[3:] if b.startswith("va_") else b


def resolve_rows(p, nm, default=None, suffix="_Rva.npy", dirs=None):
    """mg_gate_nested.resolve_rows: <dir>/<stem><suffix> for the name and its shorter stems, then mg_l<n>."""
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
    # mg_head arms: <N>x / <N>m / <N>xm share <N>_Rva.npy (e.g. l15_l14xm -> l15_l14_Rva.npy, l9_packxm -> l9_pack_Rva.npy)
    for st in list(stems):
        for sfx in ("xm", "x", "m"):
            if st.endswith(sfx) and len(st) > len(sfx) and st[: -len(sfx)] not in stems:
                stems.append(st[: -len(sfx)])
    for d in (dirs or [os.path.dirname(p) or "."]):
        for st in stems:
            f = os.path.join(d, f"{st}{suffix}")
            if os.path.exists(f):
                return f
    return default


def smoke_name(path):
    return re.sub(r"(\.tsv)?$", "_smoke.tsv", path, count=1)   # exactly what mg_gate_nested.py --smoke does to --out


def read_gate_log(path):
    cols = ["time", "name", "val", "alone", "rho_within", "pool_val", "verdict"]
    if not path or not os.path.exists(path):
        return pd.DataFrame(columns=cols)
    rows = []
    for i, line in enumerate(open(path)):
        t = line.rstrip("\n").split("\t")
        if len(t) < 7 or t[0] == "time":
            continue
        rows.append({**dict(zip(cols, t[:6] + ["\t".join(t[6:])])), "line": i})
    df = pd.DataFrame(rows, columns=cols + ["line"])
    for c in ("alone", "rho_within", "pool_val"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def house_of(verdict):
    m = re.search(r"house ([+-]?\d+\.\d+)", str(verdict))
    return float(m.group(1)) if m else float("nan")


def real(p):
    return os.path.realpath(p)


class Box:
    """The box's gate state as box/gate.py loads it: pool columns + weights, val labels, row maps, fold hash."""

    def __init__(self, pool="adx/pool_rg/pool_r6_rg.npz", pool_json=None, train="data/train.npz",
                 eval_npz="data/eval.npz", ref_csv=None):
        self.Z = np.load(pool)
        self.W = json.load(open(pool_json or re.sub(r"\.npz$", ".json", pool)))["weights"]
        self.Y = self.Z["y_va"].astype(bool); self.vri = self.Z["va_rowidx"]; self.erid = self.Z["ev_rowid"]
        self.N = len(self.Y)
        assert self.N % 10 == 0, "pool val rows are not a multiple of 10"
        self.ev_of = np.load(train)["r_ev"][self.vri]
        assert (self.ev_of.reshape(-1, 10) == self.ev_of.reshape(-1, 10)[:, :1]).all(), "pool val rows not in events of 10"
        self.fold = (self.ev_of.astype(np.int64) * np.int64(2654435761) % 2**32) % 4      # box/gate.py folds
        self.eval_npz = eval_npz; self._rid = None
        self.ref_csv = ref_csv or os.path.join(os.path.dirname(pool), "submission_r6_rg.csv")

    def align_va(self, path, rows):
        v = np.load(path).ravel(); r = np.load(rows).ravel()
        if len(v) != len(r):
            raise ValueError(f"{path}: {len(v)} scores vs {len(r)} rows in {rows}")
        if not pd.Index(r).is_unique:
            raise ValueError(f"duplicate row indices in {rows}")
        pos = pd.Series(np.arange(len(r)), index=r).reindex(self.vri).values
        if np.isnan(pos).any():
            raise ValueError(f"{path} misses {int(np.isnan(pos).sum())} pool val rows (rows {rows})")
        v = v[pos.astype(np.int64)].astype(np.float64)
        if not np.isfinite(v).all():
            raise ValueError(f"{path}: non-finite val scores")
        if np.ptp(v) == 0:
            raise ValueError(f"{path}: constant val scores")
        return v

    def va_col(self, path, rows):
        return nrm(self.align_va(path, rows))

    def rid(self):
        if self._rid is None:
            self._rid = np.load(self.eval_npz)["r_rowid"]
        return self._rid

    def ev_col(self, paths, rows):
        """box/gate.py load_ev: comma-separated ev files rank-averaged, in the pool's ev_rowid order."""
        rid = self.rid()[np.load(rows)]
        out = []
        for p in paths.split(","):
            v = np.load(p).ravel()
            if len(v) != len(rid):
                raise ValueError(f"{p}: {len(v)} scores vs {len(rid)} eval rows ({rows})")
            s = pd.Series(v, index=rid).reindex(self.erid)
            if s.isna().any():
                raise ValueError(f"{p} misses {int(s.isna().sum())} pool eval rows")
            out.append(nrm(s.values))
        return np.mean(out, 0)

    def pool_cols(self, which="va"):
        return {k: (nrm(self.Z[f"{which}_{k}"]), float(w)) for k, w in self.W.items()}

    def kept_cols(self, kept, which="va"):
        S = {}
        for f in kept:
            col = self.va_col(f["val"], f["val_rows"]) if which == "va" else self.ev_col(f["ev"], f["ev_rows"])
            S[f["name"]] = (col, float(f["w"]))
        return S

    @staticmethod
    def blend(S):
        return sum(c * w for c, w in S.values()) / sum(w for _, w in S.values())

    def folds(self, p, w=None):
        return np.array([auc(p[self.fold == f], self.Y[self.fold == f], None if w is None else w[self.fold == f])
                         for f in range(4)])

    def write_csv(self, p_ev, out):
        ref = pd.read_csv(self.ref_csv)
        assert np.array_equal(ref["rowid"].values, self.erid), "pool rowid order differs from submission_r6_rg.csv"
        v = np.round(rankdata(p_ev) / (len(p_ev) + 1), 7)
        assert np.isfinite(v).all() and v.min() > 0 and v.max() < 1, "CSV values must be strictly inside (0, 1)"
        pd.DataFrame({"rowid": self.erid, "predicted_probability": v}).to_csv(out, index=False)
        corr = float(np.corrcoef(rankdata(ref["predicted_probability"]), v)[0, 1])
        print(f"wrote {out}: {len(v):,} rows, values in [{v.min():.7f}, {v.max():.7f}], rank corr vs r6_rg {corr:.4f}",
              flush=True)
        return corr


def run_logged(cmd, log):
    print("$ " + " ".join(cmd) + f"   > {log}", flush=True)
    t0 = time.time()
    with open(log, "w") as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        tail = open(log).read().splitlines()[-30:]
        print("\n".join(tail))
        sys.exit(f"command failed (rc {rc}); log {log}")
    print(f"  done in {(time.time() - t0) / 60:.1f} min", flush=True)


def summary_of(stem):
    f = f"{stem}.summary.tsv"
    return pd.read_csv(f, sep="\t").set_index("metric") if os.path.exists(f) else pd.DataFrame()


# ================================================================ L18 main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kept", default="box/kept.json")
    ap.add_argument("--gate-log", default="box/gate_log.tsv")
    ap.add_argument("--pool", default="adx/pool_rg/pool_r6_rg.npz")
    ap.add_argument("--train", default="data/train.npz")
    ap.add_argument("--rows-default", default="data/s4_Rva.npy")
    ap.add_argument("--work", default="box/work/l18")
    ap.add_argument("--out-kept", default="box/kept_l18.json")
    ap.add_argument("--out-csv", default="box_l18_honest.csv")
    ap.add_argument("--out-md", default="box/l18_kept_audit.md")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--nested-reps", type=int, default=10)
    ap.add_argument("--greedy-max", type=int, default=12)
    ap.add_argument("--bar", type=float, default=5e-5)
    ap.add_argument("--se-k", type=float, default=2.0)
    ap.add_argument("--iterate", action="store_true", help="backward elimination instead of one drop-one pass")
    ap.add_argument("--bag", action="store_true", help="bagged-Caruana-weights rider (mg_gate_nested --bag-weights)")
    ap.add_argument("--skip-a", action="store_true", help="skip the nested-greedy run (a)")
    ap.add_argument("--no-write", action="store_true", help="no kept_l18.json / CSV")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--weights", help="B10: row-weight .npy (pool va_rowidx order); every AUC weighted (default off)")
    ap.add_argument("--smoke", action="store_true")
    A = ap.parse_args()
    if A.smoke:
        A.work = A.work.rstrip("/") + "_smoke"
        A.out_kept = os.path.join(A.work, "kept_l18_smoke.json")
        A.out_csv = os.path.join(A.work, "box_l18_honest_smoke.csv")
        A.out_md = os.path.join(A.work, "l18_kept_audit_smoke.md")
    for p in (A.out_kept, A.out_csv, A.out_md):
        assert real(p) != real(A.kept), "refusing to write over the kept file"
    os.makedirs(A.work, exist_ok=True)
    W = A.work
    common = ["--pool", A.pool, "--train", A.train, "--rows-default", A.rows_default, "--jobs", str(A.jobs),
              "--bar", str(A.bar)] + (["--smoke"] if A.smoke else []) + (["--weights", A.weights] if A.weights else [])
    nested_out = (lambda p: smoke_name(p) if A.smoke else p)

    # ---------------------------------------------------------------- 1. candidate list
    kept = json.load(open(A.kept)) if os.path.exists(A.kept) else []
    glog = read_gate_log(A.gate_log)
    kept_real = {real(f["val"]): f["name"] for f in kept}
    ak_delta = {}                                         # real val path -> newest PASS house delta
    for _, r in glog.iterrows():
        if str(r["verdict"]).startswith("PASS"):
            ak_delta[real(r["val"])] = house_of(r["verdict"])
    extra = {}                                            # PASS lines not kept: real path -> (name, val)
    for _, r in glog.iterrows():
        if not str(r["verdict"]).startswith("PASS"):
            continue
        rp = real(r["val"])
        if rp in kept_real:
            continue
        if not os.path.exists(r["val"]):
            print(f"  [skip] PASS line {r['name']}: {r['val']} does not exist", flush=True); continue
        extra[rp] = (r["name"], r["val"])                 # newest line wins (file order)
    lines = []
    for f in kept:
        lines.append((f["name"], f["val"], f["val_rows"]))
    used = {n for n, _, _ in lines}
    for rp, (nm, va) in extra.items():
        base_nm, k = nm, 2
        while nm in used:
            nm = f"{base_nm}#{k}"; k += 1
        used.add(nm)
        rows = resolve_rows(va, name_of(va)) or resolve_rows(va, nm) or ""
        lines.append((nm, va, rows))
    with open(f"{W}/kept_all.txt", "w") as fh:
        fh.write("# name va [rows]  (L18: box/kept.json families + gate_log PASS lines not kept)\n")
        for nm, va, rows in lines:
            fh.write(f"{nm} {va} {rows}\n".rstrip() + "\n")
    print(f"kept: {[f['name'] for f in kept]}; PASS not kept: {[v[0] for v in extra.values()]}", flush=True)
    if not lines:
        sys.exit("nothing kept and no PASS lines: nothing to audit")

    # ---------------------------------------------------------------- (a) nested greedy over everything, base = pool
    out_a = f"{W}/nested_all.tsv"
    if not A.skip_a:
        run_logged([A.python, "-u", NESTED, "--no-kept", "--cands", f"{W}/kept_all.txt", "--reps", str(A.reps),
                    "--nested-reps", str(min(A.reps, A.nested_reps)), "--inner-reps", "2", "--nested-mode", "greedy",
                    "--greedy-max", str(A.greedy_max), "--out", out_a] + common, f"{W}/nested_all.log")
    ta = pd.read_csv(nested_out(out_a), sep="\t").set_index("name") if os.path.exists(nested_out(out_a)) else None
    sa = summary_of(re.sub(r"\.tsv$", "", nested_out(out_a)))

    # ---------------------------------------------------------------- (b) drop-one (optionally iterated)
    def drop_one(cur, tag):
        res = {}
        fams = cur[:2] if A.smoke else cur
        for f in fams:
            others = [g for g in cur if g["name"] != f["name"]]
            kj = f"{W}/{tag}kept_minus_{f['name']}.json"; json.dump(others, open(kj, "w"), indent=1)
            cl = f"{W}/{tag}drop_{f['name']}.txt"
            open(cl, "w").write(f"{f['name']} {f['val']} {f['val_rows']}\n")
            out = f"{W}/{tag}drop_{f['name']}.tsv"
            run_logged([A.python, "-u", NESTED, "--kept", kj, "--cands", cl, "--no-joint", "--reps", str(A.reps),
                        "--nested-reps", "1", "--inner-reps", "1", "--out", out] + common, f"{W}/{tag}drop_{f['name']}.log")
            t = pd.read_csv(nested_out(out), sep="\t").iloc[0]
            res[f["name"]] = dict(mean=float(t["single_d"]), se=float(t["single_se"]), pos=int(t["single_pos"]),
                                  n=int(t["n_folds"]))
        return res

    def ok(r):
        return r["mean"] >= A.bar and math.isfinite(r["se"]) and r["mean"] >= A.se_k * r["se"]

    rounds, cur = [], list(kept)
    if kept:
        while True:
            res = drop_one(cur, f"r{len(rounds)}_" if A.iterate else "")
            rounds.append(([f["name"] for f in cur], res))
            fails = [n for n, r in res.items() if not ok(r)]
            if not A.iterate:
                cur = [f for f in cur if f["name"] not in fails]
                break
            if not fails:
                break
            worst = min(fails, key=lambda n: res[n]["mean"] / max(res[n]["se"], 1e-12))
            print(f"  [iterate] dropping {worst} ({res[worst]['mean']:+.5f} SE {res[worst]['se']:.5f})", flush=True)
            cur = [f for f in cur if f["name"] != worst]
            if not cur:
                break
    kept_l18 = cur
    dropped = [f for f in kept if f["name"] not in {g["name"] for g in kept_l18}]
    print(f"rule (mean >= {A.bar:g} and >= {A.se_k:g} SE): keep {[f['name'] for f in kept_l18]}, "
          f"drop {[f['name'] for f in dropped]}", flush=True)
    if not A.no_write:
        json.dump(kept_l18, open(A.out_kept, "w"), indent=1)
        print(f"wrote {A.out_kept} (box/kept.json untouched)", flush=True)

    # ---------------------------------------------------------------- (e) autokeep set vs honest set (+ bag rider)
    out_e, se_ = f"{W}/autokeep_vs_honest.tsv", pd.DataFrame()
    if dropped or A.bag:
        kj = f"{W}/kept_l18_base.json"; json.dump(kept_l18, open(kj, "w"), indent=1)
        cmd = [A.python, "-u", NESTED, "--kept", kj, "--reps", str(A.reps), "--nested-reps",
               str(min(A.reps, A.nested_reps)), "--inner-reps", "4" if A.bag else "1", "--out", out_e] + common
        if dropped:
            cl = f"{W}/dropped.txt"
            open(cl, "w").write("".join(f"{f['name']} {f['val']} {f['val_rows']}\n" for f in dropped))
            cmd += ["--cands", cl]
        if A.bag:
            cmd += ["--bag-weights"]
        run_logged(cmd, f"{W}/autokeep_vs_honest.log")
        se_ = summary_of(re.sub(r"\.tsv$", "", nested_out(out_e)))

    # ---------------------------------------------------------------- (c) fixed-weight val / folds, CSV
    box = Box(A.pool, train=A.train)
    WV = load_row_weights(A.weights, box.N) if A.weights else None
    P = box.pool_cols("va")
    sets = {"pool": [], "autokeep (box/kept.json)": kept, "honest (L18 rule)": kept_l18}
    fixed = {}
    for nm, ks in sets.items():
        p = Box.blend({**P, **box.kept_cols(ks, "va")})
        fixed[nm] = (auc(p, box.Y, WV), box.folds(p, WV))
        print(f"  {nm:28s} val {fixed[nm][0]:.5f} folds {np.round(fixed[nm][1], 5)}", flush=True)
    csv_note = "not written (--no-write)"
    if not A.no_write:
        try:
            pe = Box.blend({**box.pool_cols("ev"), **box.kept_cols(kept_l18, "ev")})
            box.write_csv(pe, A.out_csv)
            csv_note = f"`{A.out_csv}` (pool + {[f['name'] for f in kept_l18]}, fixed weights)" + \
                       (" = same family set as the autokeep CSV" if not dropped else "")
        except Exception as e:  # noqa: BLE001
            csv_note = f"NOT written: {e}"; print(f"  [csv] {csv_note}", flush=True)

    # ---------------------------------------------------------------- report
    def g(df, metric, col="mean"):
        return float(df.loc[metric, col]) if metric in df.index else float("nan")

    L = [f"# L18 kept-set audit ({time.strftime('%Y-%m-%d %H:%M')}{', SMOKE' if A.smoke else ''})", "",
         f"Rule (c): stay iff drop-one mean >= {A.bar:+.5f} and >= {A.se_k:g} SE; drop-one over {A.reps} reps x 2 "
         f"outer halves{' (iterated backward elimination)' if A.iterate else ''}."
         + (f" ROW-WEIGHTED AUC everywhere (B10 --weights {A.weights})." if A.weights else ""), "",
         "| family | kept | alone | rho | autokeep d | single vs pool (a) | drop-one d +- SE (folds>0) | joint w/48 (a) "
         "| greedy sel (a) | verdict |", "|---|---|---|---|---|---|---|---|---|---|"]
    last = rounds[-1][1] if rounds else {}
    allres = {}
    for _, res in rounds:
        allres.update({k: v for k, v in res.items() if k not in allres})   # first round's value per family
    for nm, va, _ in lines:
        isk = nm in {f["name"] for f in kept}
        r = last.get(nm) or allres.get(nm)
        tr = ta.loc[nm] if ta is not None and nm in ta.index else None
        cell = lambda c, fmt: (format(float(tr[c]), fmt) if tr is not None and c in tr and pd.notna(tr[c]) else "n/a")
        verdict = ("" if not isk else ("KEEP" if nm in {f["name"] for f in kept_l18} else "DROP"))
        dcell = f"{r['mean']:+.5f} +- {r['se']:.5f} ({r['pos']}/{r['n']})" if r else "n/a"
        sv = (f"{float(tr['single_d']):+.5f} +- {float(tr['single_se']):.5f}" if tr is not None else "n/a")
        gs = (f"{int(tr['greedy_sel'])}/{int(tr['nest_folds'])}" if tr is not None and pd.notna(tr.get("greedy_sel"))
              else "n/a")
        L.append(f"| {nm} | {'yes' if isk else 'PASS line'} | {cell('alone', '.5f')} | {cell('rho_within', '.3f')} | "
                 f"{ak_delta.get(real(va), float('nan')):+.5f} | {sv} | {dcell} | {cell('joint_steps', '.2f')} | {gs} | "
                 f"{verdict} |")
    sum_ak = sum(ak_delta.get(real(f["val"]), 0.0) for f in kept)
    sum_a = float(ta["single_d"].sum()) if ta is not None else float("nan")
    L += ["", "## Kept set as a procedure (run a: base = r6_rg pool alone)",
          f"- sum of autokeep house deltas of the kept families (gate_log, optimistic): {sum_ak:+.5f}",
          f"- sum of single deltas vs the pool, all candidates (a): {sum_a:+.5f}",
          f"- nested greedy outer (HONEST value of autokeep as a procedure): "
          f"{g(sa, 'nested greedy: outer (honest)'):+.5f} SE {g(sa, 'nested greedy: outer (honest)', 'se'):.5f} "
          f"({sa.loc['nested greedy: outer (honest)', 'note'] if 'nested greedy: outer (honest)' in sa.index else ''})",
          f"- nested greedy inner summed (optimistic): {g(sa, 'nested greedy: inner summed (optimistic)'):+.5f}",
          f"- joint Caruana over all candidates vs pool: {g(sa, 'joint (base + all candidates) vs base'):+.5f} SE "
          f"{g(sa, 'joint (base + all candidates) vs base', 'se'):.5f}",
          f"- honest / sum-of-autokeep ratio: "
          f"{g(sa, 'nested greedy: outer (honest)') / sum_ak if sum_ak else float('nan'):.2f}", "",
          "## Sets (fixed weights as box/gate.py write; full val + gate.py 4 folds)"]
    for nm, (v, fo) in fixed.items():
        L.append(f"- {nm}: val {v:.5f}, folds {np.round(fo, 5).tolist()}, vs pool {v - fixed['pool'][0]:+.5f}")
    L += [f"- kept_l18: `{A.out_kept}`{' (not written)' if A.no_write else ''}; CSV: {csv_note}",
          f"- dropped by the rule: {[f['name'] for f in dropped] or 'none'}"]
    if len(rounds) > 1:
        L.append("- elimination rounds: " + "; ".join(
            f"[{', '.join(n)}] -> " + ", ".join(f"{k} {v['mean']:+.5f}/{v['se']:.5f}" for k, v in res.items())
            for n, res in rounds))
    if not se_.empty:
        L += ["", "## Autokeep set vs honest set on outer halves (run e: base = pool + kept_l18)"]
        if dropped:
            L.append(f"- joint (autokeep set) minus honest set, Caruana refit: "
                     f"{g(se_, 'joint (base + all candidates) vs base'):+.5f} SE "
                     f"{g(se_, 'joint (base + all candidates) vs base', 'se'):.5f} "
                     f"({int(g(se_, 'joint (base + all candidates) vs base', 'pos'))}/"
                     f"{int(g(se_, 'joint (base + all candidates) vs base', 'n'))} > 0); negative = honest CSV better")
        for m in se_.index:
            if m.startswith("bag") or m.startswith("fixed"):
                L.append(f"- {m}: {g(se_, m):+.5f} SE {g(se_, m, 'se'):.5f} ({int(g(se_, m, 'pos'))}/{int(g(se_, m, 'n'))})")
        bj = re.sub(r"\.tsv$", "", nested_out(out_e)) + ".bagw.json"
        if os.path.exists(bj):
            L.append(f"- bagged step counts (mean over outer train halves) and fixed-weight shares: `{bj}`")
    L += ["", f"Logs and TSVs: `{W}/`. Leak: val labels only, in event halves; selection inside outer train halves, "
          "scored on the test halves; no eval labels; the CSV is a fixed-weight rank blend of already-kept finals."]
    open(A.out_md, "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {A.out_md}")


if __name__ == "__main__":
    main()
