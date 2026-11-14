#!/usr/bin/env python3
"""CatBoost vs XGBoost vs LightGBM on the lane A feature matrix, CPU, equal rounds (make_synth data).

    python phase2/offer/bench_libs.py --data DIR [--rounds 1000] [--device cpu]

The GBDT training rows / early-stop rows are exactly the ones OfferModel.fit builds (leak-free, see offer.py).
Every library trains `rounds` trees with the same LightGBM-style parameters (OfferModel defaults; mapped per library
by toolkit.gbdt), no early stopping; the held-out AUC (eval events, labels from eval_labels.csv) is read at several
tree counts from the same model. Also reports the early-stopping-chosen size on the early-stop rows.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import offer  # noqa: E402
from gate_features import eval_set  # noqa: E402
from toolkit import gbdt, valid  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--rounds", type=int, default=1000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--libs", default="lgb,xgb,cat")
    a = ap.parse_args()
    L, tr, te, cut, hs, slate, y = eval_set(a.data)
    cap = {}
    real_fit = gbdt.fit

    def grab(Xtr, ytr, Xva, yva, **kw):
        cap.update(Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva, params=kw["params"])
        return real_fit(Xtr, ytr, Xva, yva, **dict(kw, lib="lgb", device="cpu"))

    gbdt.fit = grab
    m = offer.OfferModel(new_items=False, extra=()).fit(tr, t_end=cut)       # the 15 v1 features
    gbdt.fit = real_fit
    Xe = m._X(m.st, offer.HistBatch.from_histories(hs, m.n_items), slate)
    ye = y.ravel()
    print(f"train rows {len(cap['ytr']):,}, early-stop rows {len(cap['yva']):,}, held-out rows {len(ye):,}; "
          f"params {cap['params']}; N_THREADS={os.environ.get('N_THREADS')}")
    marks = [r for r in (50, 100, 200, 300, 500, 1000, 2000, 3000) if r <= a.rounds]
    print(f"{'lib':4s} {'fit s':>6s} {'pred s':>6s} {'es@':>5s} {'AUC@es':>7s} " + " ".join(f"AUC@{r:<5d}" for r in marks))
    for lib in a.libs.split(","):
        t = time.time()
        # no validation set: LightGBM would otherwise return a booster truncated to its best iteration
        mm = gbdt.fit(cap["Xtr"], cap["ytr"], task="binary", lib=lib, device=a.device,
                      params=dict(cap["params"], n=a.rounds), seed=0)
        ft = time.time() - t
        aucs, va = [], []
        for r in marks:
            t = time.time()
            p = gbdt.predict((mm[0], mm[1], r), Xe)
            pt = time.time() - t
            aucs.append(valid.AUC(ye, p)())
            va.append(valid.AUC(cap["yva"], gbdt.predict((mm[0], mm[1], r), cap["Xva"]))())
        j = int(np.argmax(va))                                       # size an early-stopping rule would pick
        print(f"{lib:4s} {ft:6.1f} {pt:6.2f} {marks[j]:5d} {aucs[j]:.4f}  " + " ".join(f"{x:.4f}   " for x in aucs),
              flush=True)


if __name__ == "__main__":
    main()
