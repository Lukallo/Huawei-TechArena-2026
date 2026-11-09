#!/usr/bin/env python3
"""Decision table for the twin ceiling test (docs/PROBE_TRANSFORMER.md section 7). Reads what run_twin_overnight.sh
produced. For every beta: our pipeline on the twin (validation split and eval events) against the true-probability
ceiling on the same rows, and the real-data reference run.

The decisive number is the HEADROOM: in a world that follows our model, how far above our pipeline the best possible
scorer gets (ceiling - ours). The top public teams are 0.0077 above us. At the beta where the twin matches reality,
headroom clearly below that means our model class cannot explain the board.

  python twin_margin.py
"""
import glob
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

GAP = 0.832869 - 0.825154                                                # #1 public minus us, 26 Oct board


def val_scores(d):
    """Pipeline LightGBM and structural (postU_pclick) AUC on the VAL_DAY=4 cache in folder d."""
    p = np.load(f"{d}/ovn_pva_lgb.npy"); y = np.load(f"{d}/ovn_yva.npy")
    if p.shape != y.shape:
        return None                                                      # placeholder left by an unfinished run
    cols = open(f"{d}/ovn_cols.txt").read().split()
    X = np.load(f"{d}/ovn_Xva.npy", mmap_mode="r")
    s = np.asarray(X[:, cols.index("postU_pclick")])
    return dict(lgb=roc_auc_score(y, p), struct=roc_auc_score(y, s), rows=np.load(f"{d}/ovn_Rva.npy"), y=y)


real = val_scores("data") if os.path.exists("data/ovn_pva_lgb.npy") else None
print(f"real data, same flags: LightGBM val {real['lgb']:.4f}, structural val {real['struct']:.4f}" if real
      else "real-data reference run missing")
print(f"gap to #1 on the public board: {GAP:.4f}\n")
hdr = ("beta", "gamma", "c0", "twin LGB val", "twin struct", "ceiling val", "headroom val", "ours eval", "ceiling eval",
       "headroom eval")
print(" | ".join(hdr)); print(" | ".join("---" for _ in hdr))
rowsout = []
for d in sorted(glob.glob("data/twin_b*"), key=lambda s: float(s.split("_b")[-1])):
    if not os.path.exists(f"{d}/ceiling.json"):
        continue
    c = json.load(open(f"{d}/ceiling.json")); tr = np.load(f"{d}/truth.npz")
    r = dict(beta=c["beta"], gamma=c["gamma"], c0=c["c0"], ceil_eval=c["eval_ceiling_expected"][0])
    v = val_scores(d) if os.path.exists(f"{d}/ovn_pva_lgb.npy") else None
    if v is not None:
        assert (tr["p_train"].shape[0] > v["rows"].max())
        pt = tr["p_train"][v["rows"]]
        r.update(lgb=v["lgb"], struct=v["struct"], ceil_val=roc_auc_score(v["y"], pt))   # same rows, same labels
    sub = f"{d}/run/submission.csv"
    if os.path.exists(sub):
        E = np.load(f"{d}/eval.npz"); rid = E["r_rowid"]
        import csv
        pred = {}
        with open(sub, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                pred[row["rowid"]] = float(row["predicted_probability"])
        ps = np.array([pred[x] for x in rid]); ye = tr["y_eval"]
        r.update(ours_eval=roc_auc_score(ye, ps), ceil_eval_real=roc_auc_score(ye, tr["p_eval"]))
    rowsout.append(r)
    f = lambda k: f"{r[k]:.4f}" if k in r else "-"
    hv = f"{r['ceil_val'] - r['lgb']:+.4f}" if "lgb" in r else "-"
    he = f"{r['ceil_eval_real'] - r['ours_eval']:+.4f}" if "ours_eval" in r else "-"
    print(" | ".join([f"{r['beta']:g}", f"{r['gamma']:.3f}", f"{r['c0']:.3f}", f("lgb"), f("struct"), f("ceil_val"), hv,
                      f("ours_eval"), f("ceil_eval"), he]))

# pin beta: the twin whose pipeline validation AUC equals the real one (linear interpolation in beta)
pts = sorted((r["beta"], r["lgb"], r) for r in rowsout if "lgb" in r)
if real and len(pts) >= 2:
    b_, l_ = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    if l_.min() <= real["lgb"] <= l_.max() and np.all(np.diff(l_) > 0):
        bp = float(np.interp(real["lgb"], l_, b_))
        hv = np.interp(bp, b_, [p[2]["ceil_val"] - p[2]["lgb"] for p in pts])
        print(f"\npinned beta {bp:.2f} (twin LightGBM val = real {real['lgb']:.4f}); headroom on val at that beta {hv:+.4f}")
        ev = [p for p in pts if "ours_eval" in p[2]]
        if len(ev) >= 2:
            he = np.interp(bp, [p[0] for p in ev], [p[2]["ceil_eval_real"] - p[2]["ours_eval"] for p in ev])
            print(f"headroom on eval at that beta {he:+.4f}  vs gap to #1 {GAP:.4f}  ->  "
                  + ("our model class CANNOT explain the board (form is wrong)" if he < GAP - 0.002 else
                     "our model class CAN explain the board (gap may be precision)" if he > GAP + 0.002 else
                     "too close to call"))
    else:
        print(f"\nreal LightGBM val {real['lgb']:.4f} is outside the twin range {l_.min():.4f}-{l_.max():.4f} "
              "or not monotone in beta: extend the beta grid")
