#!/usr/bin/env python3
"""Paired decision-metric check of a feature-set change (post-hoc companion to gate_features.py).

    python phase2/offer/paired_policy.py --data DIR [--extra-a ""] [--extra-b whole,skip] [--lib lgb]

Fits two OfferModels that differ only in `extra`, serves the held-out users through candidates / score / policy, and
reports the listener-simulated solo chosen rate (generator MNL, as test_offer.py; truth.npz used ONLY for that), the
paired difference b - a with its SE, and a within-event AUC (mean per-slate AUC: the ranking a single offer needs,
unlike the global AUC, which also rewards ranking users against each other).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import offer  # noqa: E402
from gate_features import eval_set  # noqa: E402
from toolkit import valid  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--extra-a", default="")
    ap.add_argument("--extra-b", default="whole,skip")
    ap.add_argument("--lib", default="lgb")
    a = ap.parse_args()
    D = a.data
    L, tr, te, cut, hs, slate, y = eval_set(D)
    T = np.load(f"{D}/truth.npz")
    beta, gamma = float(T["params"][0]), float(T["params"][1])
    uidx = {s: k for k, s in enumerate(T["user_id"])}
    iidx = {s: k for k, s in enumerate(T["item_id"])}
    Ut = T["U"][[uidx[s] for s in L.user_ids[te.ev_user]]]
    cu = T["cu"][[uidx[s] for s in L.user_ids[te.ev_user]]]
    Vt = T["V"][[iidx[s] for s in L.item_ids]]
    H = offer.HistBatch.from_histories(hs).H

    def chosen(items):
        z = beta * np.einsum("nd,nd->n", Ut, Vt[items]) + gamma * (H == items[:, None]).any(1)
        return 1 / (1 + np.exp(cu - z))

    out = {}
    for tag, ex in (("a", a.extra_a), ("b", a.extra_b)):
        m = offer.OfferModel(lib=a.lib, device="cpu", extra=[g for g in ex.split(",") if g], new_items=False)
        m.fit(tr, t_end=cut)
        offer.set_model(m)
        cand = offer.candidates(hs, 50)
        pick = offer.policy(offer.score(hs, cand), cand)
        ps = m.score(hs, slate)
        per = [valid.AUC(y[r], ps[r])() for r in range(len(y)) if 0 < y[r].sum() < len(y[r])]
        out[tag] = dict(ch=chosen(pick), auc=valid.AUC(y.ravel(), ps.ravel())(), wauc=float(np.mean(per)))
        print(f"{tag} extra={ex or '()'}: global AUC {out[tag]['auc']:.4f}, within-event AUC {out[tag]['wauc']:.4f}, "
              f"solo chosen {out[tag]['ch'].mean():.4f}", flush=True)
    d = out["b"]["ch"] - out["a"]["ch"]
    se = d.std(ddof=1) / np.sqrt(len(d))
    print(f"paired solo chosen b - a: {d.mean():+.4f} +- {se:.4f} (z {d.mean() / se:+.1f}); users with a different "
          f"pick {np.mean(d != 0):.3f}; within-event AUC b - a {out['b']['wauc'] - out['a']['wauc']:+.4f}")


if __name__ == "__main__":
    main()
