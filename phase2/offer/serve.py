#!/usr/bin/env python3
"""Fresh-process inference for the lane A offer scorer: numpy + one GBDT library (no torch, scipy or polars).

Training side (any environment; uses polars + scipy):
    python phase2/offer/serve.py fit --train DIR/train.csv --model m.pkl [--lib auto --device gpu]
        [--requests-from DIR/evaluation.csv --requests req.jsonl]      # also write a request file for a dry run

Inference side (fresh process):
    python phase2/offer/serve.py serve --model m.pkl --requests req.jsonl --out offers.csv
        [--k 50] [--objective accept_rate|play_value|choice_share] [--reserve-new 0.0] [--released resp.csv]

requests.jsonl: one JSON object per line, {"user": <int>, "history": [[item, ts, response], ...]} (dense int ids,
response 0 shown / 1 play / 2 replay / 3 skip). released.csv (optional): user,item,ts,response rows of released
responses; enables the new-item scorer. offers.csv: user,item. Timings go to stderr; `python -X importtime` gives
the import breakdown.
"""
import argparse
import json
import os
import sys
import time

T0 = time.perf_counter()
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import offer  # noqa: E402


def cmd_fit(a):
    t = time.time()
    if a.requests_from:
        L = offer.load_phase1([a.train, a.requests_from])
        tr, rq = L.rows
    else:
        tr = offer.load_phase1([a.train]).rows[0]
        rq = None
    m = offer.OfferModel(lib=a.lib, device=a.device, n_seeds=a.n_seeds,
                         extra=[g for g in a.extra.split(",") if g]).fit(tr)
    m.save(a.model)
    print(f"fit {time.time() - t:.1f}s -> {a.model} ({os.path.getsize(a.model) / 1e6:.1f} MB, {m.gbdt[0]})", file=sys.stderr)
    if rq is not None and a.requests:
        clicks, negs = offer.logs_from_rows(tr, rq)
        hs = offer.histories_from_logs(clicks, negs, rq.ev_user, rq.ev_ts)
        with open(a.requests, "w") as f:
            for u, h in zip(rq.ev_user.tolist(), hs):
                f.write(json.dumps({"user": u, "history": h}) + "\n")
        print(f"wrote {len(hs):,} requests -> {a.requests}", file=sys.stderr)


def cmd_serve(a):
    t_imp = time.perf_counter() - T0
    t = time.perf_counter()
    m = offer.OfferModel.load(a.model)
    offer.set_model(m)
    t_load = time.perf_counter() - t
    t = time.perf_counter()
    users, hs = [], []
    with open(a.requests) as f:
        for line in f:
            q = json.loads(line)
            users.append(q["user"]); hs.append([tuple(e) for e in q["history"]])
    if a.released:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                          # header-only file: "input contained no data"
            r = np.loadtxt(a.released, delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
        r = r.reshape(-1, 4) if r.size else np.zeros((0, 4), np.int64)
        m.observe(r[:, 0], r[:, 1], r[:, 2], r[:, 3])
    t_read = time.perf_counter() - t
    t = time.perf_counter()
    cand = offer.candidates(hs, a.k)
    t_cand = time.perf_counter() - t
    t = time.perf_counter()
    P = offer.score_types(hs, cand)
    t_score = time.perf_counter() - t
    t = time.perf_counter()
    pick = offer.policy(P, cand, objective=a.objective, reserve_new=a.reserve_new)
    t_pol = time.perf_counter() - t
    with open(a.out, "w") as f:
        f.write("user,item\n")
        f.writelines(f"{u},{int(i)}\n" for u, i in zip(users, pick))
    heavy = [mod for mod in ("torch", "scipy", "polars", "pandas", "sklearn") if mod in sys.modules]
    libs = [mod for mod in ("lightgbm", "xgboost", "catboost") if mod in sys.modules]
    total = time.perf_counter() - T0
    print(f"serve: {len(hs):,} users, k={a.k}, objective={a.objective} | import {t_imp:.2f}s, load {t_load:.2f}s, "
          f"read {t_read:.2f}s, candidates {t_cand:.2f}s, score {t_score:.2f}s, policy {t_pol:.3f}s | "
          f"total {total:.2f}s = {len(hs) / (t_cand + t_score + t_pol):,.0f} users/s after load | "
          f"GBDT libs loaded {libs}; heavy modules loaded {heavy or 'none'}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fit")
    f.add_argument("--train", required=True)
    f.add_argument("--model", required=True)
    f.add_argument("--lib", default="auto", choices=["auto", "cat", "xgb", "lgb"])
    f.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    f.add_argument("--extra", default=",".join(offer.EXTRA_DEFAULT), help="opt-in feature groups, e.g. whole,skip")
    f.add_argument("--n-seeds", type=int, default=1, help="GBDT seed bag size (margins averaged)")
    f.add_argument("--requests-from")
    f.add_argument("--requests")
    s = sp.add_parser("serve")
    s.add_argument("--model", required=True)
    s.add_argument("--requests", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--k", type=int, default=50)
    s.add_argument("--objective", default=None, choices=[None, *offer.OBJECTIVES])
    s.add_argument("--reserve-new", type=float, default=0.0)
    s.add_argument("--released")
    a = ap.parse_args()
    cmd_fit(a) if a.cmd == "fit" else cmd_serve(a)


if __name__ == "__main__":
    main()
