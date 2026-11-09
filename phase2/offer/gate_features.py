#!/usr/bin/env python3
"""Gate the v2 feature groups (offer.GROUPS) with toolkit/valid.py on make_synth data.

    python phase2/offer/gate_features.py --prereg --ledger phase2/offer/gates/ledger.jsonl --tag seed0   # FIRST
    python phase2/offer/gate_features.py --data DIR --ledger phase2/offer/gates/ledger.jsonl --tag seed0

Per group g (pre-registered rule, PREREG_RULE below):
  base   = lane A v2 with no extra group (identical to v1 features), fixed seed and settings;
  cand   = base + group g (same seed / settings: paired control);
  shuf   = base + group g with its columns permuted across training rows (uninformative copy of the same columns):
           noise = |AUC(shuf) - AUC(base)| on the held-out slates;
  gate   = valid.gate(y, base, cand, groups=user, metric="auc", noise=noise): select / confirm halves by user,
           P(better) >= 0.85 on both, full delta >= 2 x noise.
Held-out = the evaluation events (labels from eval_labels.csv); histories are rebuilt as-of from train.csv
(clicks + shown-not-clicked impressions) and the eval history field, never from eval labels. truth.npz is not read.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import offer  # noqa: E402
from toolkit import valid  # noqa: E402

PREREG_RULE = ("KEEP group iff valid.gate PASS on seed0 (select/confirm halves by user, P>=0.85 both, "
               "full delta >= 2x noise, noise = |AUC(base+shuffled group) - AUC(base)|) AND full delta > 0 on seed1. "
               "Base = v2 with extra=() (== v1 features), lib lgb cpu, seed 0, defaults otherwise. "
               "Held-out = eval events, histories as-of from train.csv + eval history field.")
COMBINED_RULE = ("Ship the kept groups together iff valid.gate PASS on seed0 for base + all kept groups (noise = "
                 "|AUC(base + all kept groups shuffled) - AUC(base)|) AND full delta > 0 on seed1; otherwise ship "
                 "only the single kept group with the larger seed0 delta. Same base / data as the per-group gates.")


def eval_set(D):
    L = offer.load_phase1([f"{D}/train.csv", f"{D}/evaluation.csv"], labels={f"{D}/evaluation.csv": f"{D}/eval_labels.csv"})
    tr, te = L.rows
    cut = int(te.ev_ts.min())
    clicks, negs = offer.logs_from_rows(tr, te)
    hs = offer.histories_from_logs(clicks, negs, te.ev_user, te.ev_ts)
    o = np.lexsort((np.arange(len(te.event)), te.event))
    sz = np.bincount(te.event, minlength=len(te.ev_ts))
    assert (sz == sz[0]).all()
    slate = te.item[o].reshape(-1, sz[0]); y = te.clicked[o].reshape(-1, sz[0])
    return L, tr, te, cut, hs, slate, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--tag", required=True, help="seed0 / seed1 (part of the pre-registered name)")
    ap.add_argument("--groups", default=",".join(offer.GROUPS))
    ap.add_argument("--prereg", action="store_true", help="only write the pre-registrations, then exit")
    ap.add_argument("--lib", default="lgb")
    ap.add_argument("--out", help="json with the per-group results")
    ap.add_argument("--combined", help="gate these groups TOGETHER as one change (comma-separated), "
                                       "or 'kept' at pre-registration time")
    a = ap.parse_args()
    groups = [g for g in a.groups.split(",") if g]
    name = lambda g: f"scorer-v2 group {g} [{a.tag}]"  # noqa: E731
    if a.prereg and a.combined:
        valid.preregister(a.ledger, f"scorer-v2 combined kept groups [{a.tag}]",
                          settings={"groups": "every group that KEEPs under the per-group rule", "lib": a.lib,
                                    "device": "cpu", "seed": 0, "tag": a.tag},
                          metric="auc", rule=COMBINED_RULE)
        print(f"pre-registered the combined check for {a.tag}")
        return
    if a.prereg:
        for g in groups:
            valid.preregister(a.ledger, name(g), settings={"group": g, "features": offer.GROUPS[g], "lib": a.lib,
                                                           "device": "cpu", "seed": 0, "tag": a.tag},
                              metric="auc", rule=PREREG_RULE)
        print(f"pre-registered {len(groups)} groups for {a.tag} in {a.ledger}")
        return
    if a.combined:
        groups = [tuple(g for g in a.combined.split(",") if g)]
        name = lambda g: f"scorer-v2 combined kept groups [{a.tag}]"  # noqa: E731
    else:
        groups = [(g,) for g in groups]
    t0 = time.time()
    L, tr, te, cut, hs, slate, y = eval_set(a.data)
    users = np.repeat(te.ev_user, slate.shape[1])
    print(f"data {time.time() - t0:.0f}s; {len(hs):,} eval events; mean clicks/negatives in history "
          f"{np.mean([sum(e[2] == 1 for e in h) for h in hs]):.1f} / {np.mean([sum(e[2] == 0 for e in h) for h in hs]):.1f}")

    def run(extra=(), shuffle=()):
        t = time.time()
        m = offer.OfferModel(lib=a.lib, device="cpu", extra=extra, shuffle_groups=shuffle, new_items=False).fit(tr, t_end=cut)
        p = m.score(hs, slate).ravel()
        return p, valid.AUC(y.ravel(), p)(), time.time() - t, m.gbdt[2]

    pb, auc_b, tb, itb = run()
    print(f"base AUC {auc_b:.4f} ({tb:.0f}s, {itb} trees)")
    res = {"base_auc": auc_b}
    for g in groups:
        pc, auc_c, tc, itc = run(g)
        ps, auc_s, _, its = run(g, g)
        noise = abs(auc_s - auc_b)
        v = valid.gate(y.ravel(), pb, pc, users, metric="auc", noise=noise, ledger=a.ledger, name=name(g[0]))
        print(f"{'+'.join(g):8s} AUC {auc_c:.4f} (shuffled {auc_s:.4f}, {itc}/{its} trees) | {v['summary']}", flush=True)
        res["+".join(g)] = {"auc": auc_c, "auc_shuffled": auc_s, "noise": noise, "delta": v["full"]["delta"],
                  "p_select": v["select"]["p_better"], "p_confirm": v["confirm"]["p_better"], "verdict": v["verdict"]}
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
