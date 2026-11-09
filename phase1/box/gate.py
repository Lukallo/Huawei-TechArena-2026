#!/usr/bin/env python3
"""Box gate: test a new family against Adarsh's r6_rg pool (board 0.830878) plus the families already kept on the
box (box/kept.json), keep it, and write candidate CSVs. Run from the repo root.

  python box/gate.py gate  --name X --val data/X_pva_bag.npy [--val-rows data/X_Rva.npy]
  python box/gate.py keep  --name X --val ... [--val-rows ...] --ev data/l1/X_ev.npy[,more seeds] [--ev-rows data/final_Rev.npy] --w 4
  python box/gate.py write --out box_NAME.csv          # pool + kept -> CSV (rowid order of submission_r6_rg.csv)
  python box/gate.py show                              # current pool + kept, val AUC

val files: VAL_DAY=4 scores aligned with --val-rows (train-row indices, default data/s4_Rva.npy).
ev files: eval scores aligned with --ev-rows (indices into eval rows, default data/final_Rev.npy, as pipeline.py
final writes them). Several comma-separated ev files (seeds) are rank-averaged.
Keep bar (house rule, as Adarsh's r6_team_greedy.py): Caruana refit on event halves, cand - base >= +0.00005 with >= 3/4 > 0. Every gate run appends to box/gate_log.tsv.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

P, KEPT, LOG = "adx/pool_rg", "box/kept.json", "box/gate_log.tsv"
ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["gate", "keep", "write", "show"])
ap.add_argument("--name"); ap.add_argument("--val"); ap.add_argument("--val-rows", default="data/s4_Rva.npy")
ap.add_argument("--ev"); ap.add_argument("--ev-rows", default="data/final_Rev.npy")
ap.add_argument("--w", type=float); ap.add_argument("--weights", default="1,2,4,8"); ap.add_argument("--out")
a = ap.parse_args()

Z = np.load(f"{P}/pool_r6_rg.npz"); W = json.load(open(f"{P}/pool_r6_rg.json"))["weights"]
y = Z["y_va"].astype(int); vri = Z["va_rowidx"]; erid = Z["ev_rowid"]
nrm = lambda x: rankdata(x) / len(x)
kept = json.load(open(KEPT)) if os.path.exists(KEPT) else []
ev_of = np.load("data/train.npz")["r_ev"][vri]
fold = (ev_of.astype(np.int64) * np.int64(2654435761) % 2**32) % 4


def load_va(path, rows):
    v = np.load(path).ravel(); r = np.load(rows)
    assert len(v) == len(r), f"{path}: {len(v)} scores vs {len(r)} rows in {rows}"
    pos = pd.Series(np.arange(len(r)), index=r).reindex(vri).values
    assert not np.isnan(pos).any(), f"{path} misses {np.isnan(pos).sum()} pool val rows"
    return nrm(v[pos.astype(int)])


def load_ev(paths, rows):
    rid = np.load("data/eval.npz")["r_rowid"][np.load(rows)]
    out = []
    for p in paths.split(","):
        v = np.load(p).ravel(); assert len(v) == len(rid), f"{p}: {len(v)} scores vs {len(rid)} eval rows"
        out.append(nrm(pd.Series(v, index=rid).loc[erid].values))
    return np.mean(out, 0)


def pool(which):  # which = "va" or "ev"
    S = {k: (nrm(Z[f"{which}_{k}"]), w) for k, w in W.items()}
    for f in kept:
        S[f["name"]] = (load_va(f["val"], f["val_rows"]) if which == "va" else load_ev(f["ev"], f["ev_rows"]), f["w"])
    return S


def blend(S, extra=None):
    items = list(S.values()) + ([extra] if extra else [])
    return sum(s * w for s, w in items) / sum(w for _, w in items)


def folds(p):
    return np.array([roc_auc_score(y[fold == f], p[fold == f]) for f in range(4)])


def within_spearman(a, b):
    df = pd.DataFrame({"e": ev_of, "a": a, "b": b}); g = df.groupby("e")
    ra, rb = g["a"].rank(), g["b"].rank()
    ra, rb = ra - ra.groupby(df["e"]).transform("mean"), rb - rb.groupby(df["e"]).transform("mean")
    num = (ra * rb).groupby(df["e"]).sum(); den = np.sqrt((ra**2).groupby(df["e"]).sum() * (rb**2).groupby(df["e"]).sum())
    return float((num / den.replace(0, np.nan)).mean())


S = pool("va"); base = blend(S); b0 = roc_auc_score(y, base); bf = folds(base)
if a.cmd == "show":
    print(f"pool {list(W)} + kept {[f['name'] + ':' + str(f['w']) for f in kept]}: val {b0:.5f} folds {np.round(bf, 5)}")
elif a.cmd == "gate":
    v = load_va(a.val, a.val_rows)
    alone, rho = roc_auc_score(y, v), within_spearman(v, base)
    print(f"{a.name}: alone {alone:.5f}  within-event Spearman vs pool {rho:.3f}  (pool val {b0:.5f})")
    best = None
    for w in map(float, a.weights.split(",")):
        p = blend(S, (v, w)); d = roc_auc_score(y, p) - b0; df = folds(p) - bf; k = int((df > 0).sum())
        print(f"  w {w:g}: {d:+.5f}  folds {np.round(df, 5)} ({k}/4)")
        if k >= 3 and (best is None or d > best[1]):
            best = (w, d, k)
    # house rule (Adarsh's r6_team_greedy.py): Caruana 48 steps refit on random event halves, 2 reps x 2 halves,
    # candidate pool (all families + new) vs base pool, scored on the other half
    assert (ev_of.reshape(-1, 10) == ev_of.reshape(-1, 10)[:, :1]).all(), "pool val rows are not in events of 10"
    cols = [s for s, _ in S.values()]
    Xb = np.column_stack(cols); Xc = np.column_stack(cols + [v])

    def caruana(X, yy, steps=48):
        cnt = np.zeros(X.shape[1]); cur = np.zeros(len(X))
        for t in range(steps):
            j = max(range(X.shape[1]), key=lambda j: roc_auc_score(yy, (cur * t + X[:, j]) / (t + 1)))
            cnt[j] += 1; cur = (cur * t + X[:, j]) / (t + 1)
        return cnt
    rng = np.random.default_rng(0); hd = []; wn = []
    for rep in range(2):
        half = np.repeat(rng.random(len(y) // 10) < 0.5, 10)
        for tr in (half, ~half):
            te = ~tr; wc = caruana(Xc[tr], y[tr]); wb = caruana(Xb[tr], y[tr])
            hd.append(roc_auc_score(y[te], Xc[te] @ wc) - roc_auc_score(y[te], Xb[te] @ wb)); wn.append(wc[-1])
    hd = np.array(hd); hk = int((hd > 0).sum())
    print(f"  house refit: cand vs base {hd.mean():+.5f} folds {np.round(hd, 5)} ({hk}/4 > 0), new family weight {np.mean(wn):.1f}/48")
    ok = hd.mean() >= 5e-5 and hk >= 3
    wbest = best[0] if best else 2
    verdict = f"PASS house {hd.mean():+.5f} ({hk}/4), fixed-weight w={wbest:g}" if ok else f"FAIL house {hd.mean():+.5f} ({hk}/4)"
    print(f"GATE {a.name}: {verdict}")
    new = not os.path.exists(LOG)
    with open(LOG, "a") as fh:
        if new:
            fh.write("time\tname\tval\talone\trho_within\tpool_val\tverdict\n")
        fh.write(f"{time.strftime('%m-%d %H:%M')}\t{a.name}\t{a.val}\t{alone:.5f}\t{rho:.3f}\t{b0:.5f}\t{verdict}\n")
elif a.cmd == "keep":
    assert a.name and a.val and a.ev and a.w, "keep needs --name --val --ev --w"
    f = dict(name=a.name, val=a.val, val_rows=a.val_rows, ev=a.ev, ev_rows=a.ev_rows, w=a.w)
    load_ev(a.ev, a.ev_rows)                                            # alignment check before it's recorded
    kept = [k for k in kept if k["name"] != a.name] + [f]
    json.dump(kept, open(KEPT, "w"), indent=1)
    p = blend(pool("va")); print(f"kept {a.name} w {a.w}: pool val {b0:.5f} -> {roc_auc_score(y, p):.5f} folds {np.round(folds(p) - bf, 5)}")
elif a.cmd == "write":
    p = nrm(blend(pool("ev")))
    ref = pd.read_csv(f"{P}/submission_r6_rg.csv")
    assert np.array_equal(ref["rowid"].values, erid), "pool rowid order differs from submission_r6_rg.csv"
    pd.DataFrame({"rowid": erid, "predicted_probability": np.round(p, 7)}).to_csv(a.out, index=False)
    corr = np.corrcoef(rankdata(ref["predicted_probability"]), p)[0, 1]
    print(f"wrote {a.out}: {len(p):,} rows, val {b0:.5f} (r6_rg pool 0.81747), rank corr vs r6_rg {corr:.4f}")
