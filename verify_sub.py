#!/usr/bin/env python3
"""Check a submission against every format rule in INSTRUCTIONS.md before spending an upload (10 per day).

  python verify_sub.py submission.csv                       # format checks only
  python verify_sub.py submission.csv --ref submission_v68.csv   # plus rank correlation with a previous one

Exits non-zero and lists the problems if any rule is broken: exact header, exactly two columns, every evaluation
rowid exactly once (no missing, duplicate or unknown ids, compared as exact strings), and every prediction a finite
number in [0, 1]. Values are parsed with float() on the raw text, so empty cells, text, nan and inf are caught.
"""
import argparse
import csv
import math
import sys

import numpy as np
from scipy.stats import rankdata

HEADER = ["rowid", "predicted_probability"]


def read_sub(path, problems):
    """rowid -> prediction; appends rule violations to problems."""
    with open(path, newline="", encoding="utf-8") as f:
        first = f.readline()
        if first.rstrip("\r\n") != ",".join(HEADER):
            problems.append(f"header is {first.rstrip()!r}, must be exactly {','.join(HEADER)!r}")
        rows = csv.reader(f)
        pred, dup, bad = {}, [], []
        for ln, row in enumerate(rows, start=2):
            if len(row) != 2:
                bad.append(f"line {ln}: {len(row)} columns")
                continue
            rid, v = row
            try:
                x = float(v)
                ok = math.isfinite(x) and 0 <= x <= 1
            except ValueError:
                ok = False
            if not ok:
                bad.append(f"line {ln}: value {v!r}")
                continue
            if rid in pred:
                dup.append(rid)
            pred[rid] = x
    if dup:
        problems.append(f"{len(dup):,} duplicate rowids, e.g. {dup[:3]}")
    if bad:
        problems.append(f"{len(bad):,} malformed lines, e.g. {bad[:3]}")
    return pred


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("submission")
    ap.add_argument("--ref", help="earlier submission to compare rankings with")
    ap.add_argument("--evaluation", default="evaluation.csv")
    a = ap.parse_args()

    with open(a.evaluation, newline="", encoding="utf-8") as f:
        eval_ids = [row["rowid"] for row in csv.DictReader(f)]
    problems = []
    pred = read_sub(a.submission, problems)
    ids = set(eval_ids)
    missing = [r for r in eval_ids if r not in pred]
    unknown = [r for r in pred if r not in ids]
    if missing:
        problems.append(f"{len(missing):,} evaluation rowids missing, e.g. {missing[:3]}")
    if unknown:
        problems.append(f"{len(unknown):,} rowids not in {a.evaluation}, e.g. {unknown[:3]}")
    if problems:
        print(f"INVALID {a.submission}:", *problems, sep="\n  ", file=sys.stderr)
        sys.exit(1)

    p = np.array([pred[r] for r in eval_ids])
    msg = (f"OK {a.submission}: {len(p):,} rows, predictions in [{p.min():.4g}, {p.max():.4g}], "
           f"{len(np.unique(p)):,} distinct values")
    if a.ref:
        ref_problems = []
        ref = read_sub(a.ref, ref_problems)
        common = [r for r in eval_ids if r in ref]
        if ref_problems or len(common) != len(eval_ids):
            print(f"warning: reference {a.ref} is not a valid submission ({len(common):,} shared rowids)",
                  *ref_problems, sep="\n  ", file=sys.stderr)
        q = np.array([ref[r] for r in common])
        mine = np.array([pred[r] for r in common])
        if len(common) > 1 and np.ptp(q) > 0 and np.ptp(mine) > 0:
            msg += f"; rank correlation with {a.ref}: {np.corrcoef(rankdata(mine), rankdata(q))[0, 1]:.5f}"
        else:
            msg += f"; rank correlation with {a.ref}: n/a (constant predictions)"
    print(msg)


if __name__ == "__main__":
    main()
