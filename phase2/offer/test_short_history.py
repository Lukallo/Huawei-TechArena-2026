#!/usr/bin/env python3
"""OfferModel.fit on short training histories (1, 2, 3 days), as the market harness sees them.

    python make_synth.py --out DENSE --users 3000 --items 2000 --rate 6 --seed 3
    python phase2/offer/test_short_history.py --data DENSE                    # asserts > 10 trees
    python phase2/offer/test_short_history.py --data DIR --min-trees 1        # default-rate world: no-crash checks

The training data is cut to the last d days before the cutoff, and the history entries too (no warm-up clicks
visible), so the item vectors / co-click state come only from those d days. Asserts: no crash, a GBDT trained on
>= 20k rows with >= --min-trees trees, finite scores for candidates of the held-out users.
At the default event rate (1.2 events / user / day) 1-2 days hold ~3 clicks per item: no feature has signal (best
single-feature AUC 0.51-0.52), early stopping correctly keeps 1-22 trees, and more trees lower the held-out AUC
(2 days: 0.538 at 1 tree, 0.519 at 300). Hence the tree assertion runs on the denser world.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import offer  # noqa: E402
from toolkit.valid import AUC  # noqa: E402


def truncate(rows, t0):
    """Events with ts >= t0, and only history entries with ts >= t0."""
    r = rows.subset_events(np.flatnonzero(rows.ev_ts >= t0))
    keep = r.hist_ts >= t0
    lens = np.diff(r.hist_ptr)
    cnt = np.add.reduceat(keep.astype(np.int64), r.hist_ptr[:-1]) if len(keep) else np.zeros(len(lens), np.int64)
    cnt = np.where(lens > 0, cnt, 0)
    return offer.Rows(r.event, r.item, r.clicked, r.ev_user, r.ev_ts, np.r_[0, np.cumsum(cnt)], r.hist_item[keep],
                      r.hist_ts[keep], r.n_users, r.n_items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--lib", default="lgb")
    ap.add_argument("--min-trees", type=int, default=11,
                    help="assert the GBDT has at least this many trees (use 1 for a world with no short-window signal)")
    a = ap.parse_args()
    D = a.data
    L = offer.load_phase1([f"{D}/train.csv", f"{D}/evaluation.csv"], labels={f"{D}/evaluation.csv": f"{D}/eval_labels.csv"})
    tr, te = L.rows
    cut = int(te.ev_ts.min())
    for d in (1, 2, 3):
        t0 = cut - d * offer.DAY
        trd = truncate(tr, t0)
        t = time.time()
        m = offer.OfferModel(lib=a.lib, device="cpu").fit(trd, t_end=cut)
        n_rows, n_trees = m.fit_info["train_rows"], m.gbdt[2]
        clicks, negs = offer.logs_from_rows(trd, te)
        hs = offer.histories_from_logs(clicks, negs, te.ev_user, te.ev_ts)
        cand = m.candidates(hs, 50)
        p = m.score(hs, cand)
        o = np.lexsort((np.arange(len(te.event)), te.event))
        slate, y = te.item[o].reshape(-1, 10), te.clicked[o].reshape(-1, 10)
        auc = AUC(y.ravel(), m.score(hs, slate).ravel())()
        print(f"{d} day(s): {len(trd.item):,} rows | regime {m.fit_info['regime']} | GBDT train rows {n_rows:,}, "
              f"early-stop rows {m.fit_info['es_rows']:,}, trees {n_trees} | held-out AUC {auc:.4f} | "
              f"finite candidate scores {np.isfinite(p[cand >= 0]).mean():.3f} ({time.time() - t:.0f}s)", flush=True)
        assert n_trees >= a.min_trees and n_rows >= 20_000, (d, n_trees, n_rows)
        assert np.isfinite(p[cand >= 0]).all() and np.isfinite(m.score(hs, slate)).all()
    print("short-history test: ok")


if __name__ == "__main__":
    main()
