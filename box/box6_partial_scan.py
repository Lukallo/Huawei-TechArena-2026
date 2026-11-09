#!/usr/bin/env python3
"""box6: partial-correlation scan (Marsellus 23:08).

For every val prediction file on box-results: take z = std(probit(rank(score))) over the pool's
479,090 val rows, collapse it to the event mean, then compute the 4-fold cross-fitted partial
correlation of that event mean with event has-click after residualising BOTH on the event means of
the active offset stack [P2, fm_f24, R102, r95clogit].  A positive partial corr means the file
carries a NEW between-event has-click trait that the stack does not already hold.

Rank: >= 0.10 (build as an offset through the staircase gate) / 0.05-0.10 / < 0.05.
Tag: softmax-with-outside-option vs row-binary (name-based, checked for the top 10).

  .venv/bin/python box/box6_partial_scan.py
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

R89 = os.environ.get("R89", "../box6_dl/r89")
Z = np.load("adx/pool_rg/pool_r6_rg.npz")
y = Z["y_va"].astype(int); vri = Z["va_rowidx"]
ev_of = np.load("data/train.npz")["r_ev"][vri]
evk, evinv = np.unique(ev_of, return_inverse=True)
cnt = np.bincount(evinv); n_ev = len(evk)
y_e = (np.bincount(evinv, weights=y) > 0).astype(np.float64)
print(f"events {n_ev:,} rows {len(y):,} has-click rate {y_e.mean():.3f}", flush=True)


def load_col(path, rows=None):
    v = np.load(path).ravel().astype(np.float64)
    if rows is not None:
        r = np.load(rows)
        pos = pd.Series(np.arange(len(r)), index=r).reindex(vri).values
        assert not np.isnan(pos).any(), path
        v = v[pos.astype(int)]
    assert len(v) == len(y), (path, len(v))
    return v


def zcol(path, rows=None):
    v = load_col(path, rows)
    q = norm.ppf(rankdata(v) / (len(v) + 1))
    return (q - q.mean()) / q.std()


def emean(z):
    return np.bincount(evinv, weights=z) / cnt


def tag(n):
    soft = ("r84", "j26", "mnlx", "r95", "f24", "r102", "r73", "r78", "j18", "r101", "r99")
    return "softmax" if any(s in n.lower() for s in soft) else "row-binary"


BASE = {
    "P2": os.path.join(R89, "box2_PROBE_P2_va.npy"),
    "f24": os.path.join(R89, "fm_f24_va.npy"),
    "R102": os.path.join(R89, "box3_r102_va.npy"),
    "r95": os.path.join(R89, "box5_r95clogit_va.npy"),
}
for k, p in BASE.items():
    assert os.path.exists(p), p
B = np.column_stack([emean(load_col(p)) for p in BASE.values()])
kf = KFold(n_splits=4, shuffle=True, random_state=0)
FOLDS = list(kf.split(y_e))


def oof(v):
    r = np.empty(n_ev)
    for tr, te in FOLDS:
        m = LinearRegression().fit(B[tr], v[tr])
        r[te] = v[te] - m.predict(B[te])
    return r


ry = oof(y_e)
print("base event-mean OLS R2", 1 - ry.var() / y_e.var(), flush=True)

# Candidate list: the R89 frontier table (authoritative row mapping) plus every other *_va.npy in R89.
cands = {}
tsv = pd.read_csv("research_notes/2026-11-03_osprey_r89_frontier.tsv", sep="\t")
for _, r in tsv.iterrows():
    p = os.path.join(R89, r["name"])
    rows = None if str(r["rows"]) == "POOL" else os.path.join(R89, str(r["rows"]))
    if os.path.exists(p) and (rows is None or os.path.exists(rows)):
        cands[r["name"]] = (p, rows)
for p in sorted(glob.glob(os.path.join(R89, "*_va.npy"))):
    n = os.path.basename(p)
    if n in cands or not os.path.exists(p):
        continue
    try:
        v = np.load(p).ravel()
    except Exception:
        continue
    if len(v) == len(y):
        cands[n] = (p, None)
SKIP = {"box2_PROBE_P2_va.npy", "fm_f24_va.npy", "box3_r102_va.npy", "box5_r95clogit_va.npy",
        "box2_PROBE_P1_va.npy", "box2_PROBE_P3_va.npy", "box2_PROBE_P4_va.npy"}
cands = {n: v for n, v in cands.items() if n not in SKIP and not n.startswith(("box2_a2_combo", "box2_combo", "box2_r7joint"))}
print(f"candidates {len(cands)}", flush=True)

rows = []
for i, (n, (p, r)) in enumerate(cands.items()):
    try:
        x = oof(emean(zcol(p, r)))
    except Exception as e:
        print("skip", n, type(e).__name__, str(e)[:120], flush=True)
        continue
    pc = float(np.corrcoef(x, ry)[0, 1])
    fold = []
    for tr, te in FOLDS:
        fold.append(float(np.corrcoef(x[te], ry[te])[0, 1]))
    rows.append(dict(name=n, partial=pc, sign_folds=int(sum(np.sign(f) == np.sign(pc) for f in fold)),
                     kind=tag(n), alone=None, note=""))
    if (i + 1) % 25 == 0:
        print(f"  {i+1}/{len(cands)}", flush=True)

df = pd.DataFrame(rows).sort_values("partial", ascending=False)
df.to_csv("research_notes/2026-11-03_box6_partial_scan.tsv", sep="\t", index=False)
top = df.head(20)
print("\n=== TOP 20 by partial corr with event has-click (after P2/f24/R102/r95) ===", flush=True)
print(top.to_string(index=False, formatters={"partial": "{:+.4f}".format}), flush=True)
print("\nflags >=0.10:", int((df.partial >= 0.10).sum()), " 0.05-0.10:", int(((df.partial >= 0.05) & (df.partial < 0.10)).sum()),
      " <0.05:", int((df.partial < 0.05).sum()), flush=True)
print("PARTIAL_DONE", flush=True)
