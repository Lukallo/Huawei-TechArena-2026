#!/usr/bin/env python3
"""Gate 1 for WARM=1 (issue #23 pt2): does the warm-up choice term improve the structural taste score?

Builds the VAL_DAY=4 validation features only (no LightGBM) and saves the structural columns, then compares two runs
by within-event AUC (clicked events), global AUC, and within-event AUC by the clicked item's impression tercile, with
a paired bootstrap over events.

  VAL_DAY=4 K_SVD=14 FT=1 SPH=1 WARM=0 python warm_gate.py run base
  VAL_DAY=4 K_SVD=14 FT=1 SPH=1 WARM=1 python warm_gate.py run warm
  python warm_gate.py cmp base warm
"""
import os
import sys

import numpy as np

COLS = ["sph_roc", "sph_full", "ft_roc", "ft_full"]


def within_auc(s, ev, y):
    """Per clicked event, the share of its 9 non-clicked rows ranked below the clicked one (ties half)."""
    s = s.reshape(-1, 10); y = y.reshape(-1, 10)
    ok = y.sum(1) == 1
    sc = s[ok][y[ok] == 1][:, None]
    return ((s[ok] < sc).sum(1) + 0.5 * ((s[ok] == sc).sum(1) - 1)) / 9, ok


def run(tag):
    import pipeline as P
    vd = int(os.environ.get("VAL_DAY", 4))
    c = P.T0 + vd * P.DAY
    evs = P.first_events(c, P.T0 + 7 * P.DAY)
    X, y, rows, cols = P.build(c, P.T, evs, True)
    o = np.lexsort((np.arange(len(rows)), P.T["r_ev"][rows]))  # 10 rows per event, event-contiguous
    out = {nm: X[o, cols.index(nm)] for nm in COLS if nm in cols}
    out.update(y=y[o], item=P.T["r_item"][rows][o], ev=P.T["r_ev"][rows][o])
    imp = np.bincount(P.T["r_item"][P.T["r_ts"] < c], minlength=P.NI)
    out["imp"] = imp[out["item"]]
    np.savez(f"{P.DATA}/warm_gate_{tag}.npz", **out)
    print(f"saved {tag}: {len(evs):,} events, columns {[k for k in COLS if k in out]}")


def cmp(a, b, B=1000):
    from sklearn.metrics import roc_auc_score
    D = os.environ.get("DATA_DIR", "data")
    A, Bz = np.load(f"{D}/warm_gate_{a}.npz"), np.load(f"{D}/warm_gate_{b}.npz")
    assert (A["ev"] == Bz["ev"]).all() and (A["item"] == Bz["item"]).all()
    y = A["y"]; rng = np.random.default_rng(0)
    imp_clicked = A["imp"].reshape(-1, 10)[np.arange(len(y) // 10), y.reshape(-1, 10).argmax(1)]
    for nm in COLS:
        if nm not in A or nm not in Bz:
            continue
        wa, ok = within_auc(A[nm], A["ev"], y); wb, _ = within_auc(Bz[nm], Bz["ev"], y)
        d = wb - wa
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)])
        ga, gb = roc_auc_score(y, A[nm]), roc_auc_score(y, Bz[nm])
        print(f"{nm:9s} within {wa.mean():.4f} -> {wb.mean():.4f}  diff {d.mean():+.4f} "
              f"[{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]   global {ga:.4f} -> {gb:.4f} ({gb-ga:+.4f})")
        q = np.quantile(imp_clicked[ok], [1 / 3, 2 / 3]); t = np.digitize(imp_clicked[ok], q)
        print("          by clicked-item impression tercile: " +
              "  ".join(f"T{k+1} {d[t == k].mean():+.4f} (n={int((t == k).sum()):,})" for k in range(3)))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        cmp(sys.argv[2], sys.argv[3])
