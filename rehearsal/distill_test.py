#!/usr/bin/env python3
"""Pre-registered kill test for a distilled stage 0 (toolkit/distill.py docstring; ops #4, 8 Nov 17:40 UTC).

Teacher = a 4-config LightGBM bag (mean of raw margins) on the baseline features. Student = toolkit.distill (top-30
features as pre-registered, i.e. all 13 baseline features; 15 leaves, 300 rounds) fitted to the teacher's margins on the validation days (rows the teacher did NOT
train on). Both are scored on the round's HIDDEN test labels.
KEEP iff  AUC(teacher) - AUC(student) <= 0.002  AND  student rows/s >= 10 x teacher rows/s.

  python rehearsal/distill_test.py --data ~/rehearsal_data --round 1      (box agent; not part of the human rounds)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import polars as pl

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "example_submission"))
import features as F  # noqa: E402
from toolkit import distill, gbdt  # noqa: E402
from toolkit.valid import AUC, paired_bootstrap  # noqa: E402
from train_baseline import DAY, first_events  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--round", type=int, default=1)
    a = ap.parse_args()
    t0 = time.time()
    rd = os.path.join(a.data, ".hidden", "rounds", f"round{a.round}")
    tr = F.read(os.path.join(rd, "train.csv")).with_columns(pl.col("clicked").cast(pl.Int8))
    te = F.read(os.path.join(rd, "test.csv"))
    lab = pl.read_csv(os.path.join(a.data, ".hidden", f"round{a.round}_labels.csv")).select("rowid", "clicked")
    last = tr["timestamp"].max() // DAY
    # teacher training rows: day last-1 (stats from earlier days); day `last` (first events) is split by user into
    # an early-stopping half for the teacher and a disjoint half the student learns from. Test = the round's test.
    d_t, d_s = last - 1, last
    Xt = F.build(tr.filter(pl.col("timestamp") // DAY == d_t), F.fit_stats(tr.filter(pl.col("timestamp") < d_t * DAY)))
    Xs = F.build(first_events(tr.filter(pl.col("timestamp") // DAY == d_s)),
                 F.fit_stats(tr.filter(pl.col("timestamp") < d_s * DAY)))
    Xe = F.build(te, F.fit_stats(tr)).join(lab, on="rowid")
    A = lambda X: X.select(F.FEATURES).to_numpy()
    half = (Xs["user_id"].hash(seed=3) % 2 == 0).to_numpy()
    Xes, Xs = Xs.filter(pl.Series(half)), Xs.filter(pl.Series(~half))
    bag = gbdt.bag(A(Xt), Xt["clicked"].to_numpy(), A(Xes), Xes["clicked"].to_numpy(), n_cfg=4, device="cpu", rounds=1500)
    teach = lambda M: np.mean([gbdt.predict(m, M) for m in bag], axis=0)
    t = time.monotonic(); pe = teach(A(Xe)); t_rps = len(pe) / (time.monotonic() - t)
    S = distill.distill(A(Xs), teach(A(Xs)), top_k=30, feature_names=F.FEATURES)  # pre-registered top-30 (= all 13 here)
    rep = distill.report(S, A(Xe), Xe["clicked"].to_numpy(), pe, teacher_rows_per_s=t_rps)
    rep["stage0_item_ctr_auc"] = AUC(Xe["clicked"].to_numpy(), Xe["item_ctr"].to_numpy())()
    b = paired_bootstrap(Xe["clicked"].to_numpy(), pe, distill.predict(S, A(Xe)), Xe["user_id"].to_numpy(), "auc", 300)
    rep["student_minus_teacher_ci90"] = b["ci90"]
    rep["teacher_rows_per_s"] = t_rps
    rep["features"] = S["names"]
    rep["elapsed_s"] = round(time.time() - t0, 1)
    print(json.dumps(rep, indent=1, default=float))
    with open(os.path.join(a.data, f"distill_round{a.round}.json"), "w") as f:
        json.dump(rep, f, indent=1, default=float)
    print("VERDICT:", "KEEP" if rep["keep"] else "KILL")


if __name__ == "__main__":
    main()
