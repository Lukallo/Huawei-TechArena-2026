#!/usr/bin/env python3
"""Greedy forward selection (with replacement) of rank-blend members on validation AUC, Caruana-style.

  python greedy.py fams.json             # select on validation, print the path and the final weights
  python greedy.py fams.json --final     # also write the submission from the families' final predictions
  --skip-missing                         # drop families whose files don't exist yet, instead of stopping

fams.json: {"out": "submission_x.csv", "steps": 40, "val_rows": "$DATA_DIR/s4_Rva.npy", "val_y": "$DATA_DIR/s4_yva.npy",
            "families": [{"name": "lw_k14", "val": "<glob>", "final": "<glob>", "val_rows": "<optional Rva of this family>"}]}
A glob with several files (seeds) is rank-averaged first. A family's "val_rows" (its own validation row ids) is checked
against the reference rows, so families built on another machine or cache prefix are only mixed if they match.
Finals are .npy aligned with $DATA_DIR/final_Rev.npy, or a submission CSV (joined by rowid).
"""
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

os.environ.setdefault("DATA_DIR", "data")
DATA = os.environ["DATA_DIR"]


def nrank(p):  # NaN rows (a family that doesn't cover them) stay NaN and are dropped from selection
    m = ~np.isnan(p)
    if m.all():
        return rankdata(p) / len(p)
    r = np.full(len(p), np.nan); r[m] = rankdata(p[m]) / m.sum()
    return r


def load(pattern, n, rowid=None):
    fs = sorted(glob.glob(os.path.expandvars(pattern)))
    if not fs:
        sys.exit(f"no file matches {pattern!r}")
    out = []
    for f in fs:
        if f.endswith(".csv"):
            import pandas as pd
            s = pd.read_csv(f).set_index("rowid").iloc[:, 0]
            p = s.loc[rowid].values
        else:
            p = np.load(f).ravel()
        if len(p) != n:
            sys.exit(f"{f}: {len(p):,} rows, expected {n:,}")
        out.append(nrank(p))
    return nrank(np.mean(out, 0)), fs


def main():
    rec = json.load(open(sys.argv[1], encoding="utf-8"))
    y = np.load(os.path.expandvars(rec.get("val_y", "$DATA_DIR/s4_yva.npy")))
    ref = np.load(os.path.expandvars(rec.get("val_rows", "$DATA_DIR/s4_Rva.npy")))
    fams = rec["families"]
    if "--skip-missing" in sys.argv:  # drop families whose val or final files don't exist yet
        have = lambda g: bool(glob.glob(os.path.expandvars(g)))
        for f in fams:
            if not (have(f["val"]) and have(f["final"])):
                print(f"  skip {f['name']}: files missing")
        fams = [f for f in fams if have(f["val"]) and have(f["final"])]
    names = [f["name"] for f in fams]
    R = []
    for f in fams:
        if f.get("val_rows"):
            rr = np.load(os.path.expandvars(f["val_rows"]))
            if not np.array_equal(rr, ref):
                sys.exit(f"{f['name']}: validation rows differ from the reference")
        R.append(load(f["val"], len(y))[0])
    R = np.column_stack(R)
    ok = ~np.isnan(R).any(1)
    if not ok.all():
        print(f"  dropping {(~ok).sum():,} validation rows not covered by every family")
        R, y = R[ok], y[ok]
    for j, n in enumerate(names):
        print(f"  {n:16s} val AUC {roc_auc_score(y, R[:, j]):.5f}")
    steps = int(rec.get("steps", 40))
    cnt = np.zeros(len(names), int); cur = np.zeros(len(y)); best_path = []
    for s in range(steps):
        sc = [roc_auc_score(y, (cur * s + R[:, j]) / (s + 1)) for j in range(len(names))]
        j = int(np.argmax(sc)); cnt[j] += 1; cur = (cur * s + R[:, j]) / (s + 1)
        best_path.append((s + 1, names[j], sc[j]))
    for s, n, a in best_path:
        print(f"  step {s:2d}: +{n:16s} {a:.5f}")
    # keep the prefix with the best score (later steps can only add noise)
    k = int(np.argmax([a for _, _, a in best_path])) + 1
    cnt = np.zeros(len(names), int)
    for _, n, _ in best_path[:k]:
        cnt[names.index(n)] += 1
    w = cnt / cnt.sum()
    print(f"best prefix {k} steps, val AUC {best_path[k - 1][2]:.5f}; weights: "
          + "  ".join(f"{n} {x:.3f}" for n, x in zip(names, w) if x > 0))
    if "--final" in sys.argv:
        rows = np.load(f"{DATA}/final_Rev.npy"); E = np.load(f"{DATA}/eval.npz")
        rowid = E["r_rowid"][rows]
        p = np.zeros(len(rows))
        for f, x in zip(fams, w):
            if x > 0:
                p += x * load(f["final"], len(rows), rowid)[0]
        p = nrank(p)
        out = rec["out"]
        with open(out, "w", encoding="utf-8", newline="") as fo:
            fo.write("rowid,predicted_probability\n")
            fo.writelines(f"{r},{v:.6g}\n" for r, v in zip(rowid, p))
        json.dump(dict(recipe=rec, weights=dict(zip(names, w.tolist())), val_auc=best_path[k - 1][2]),
                  open(out + ".manifest.json", "w"), indent=1)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
