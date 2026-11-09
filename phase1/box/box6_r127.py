#!/usr/bin/env python3
"""box6 R127: within-event partial-correlation scan (approved 00:45) on the P5 base.

For every val file: z = std probit(rank), d = z - event mean.  Partial corr of d with row-level y after
residualising BOTH on the within-event components of P5 / f24 / R102 / r95, 4-fold cross-fitted by EVENT.
Top hits are then gated in DEMEAN/SPLIT form on P5.
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

R89 = os.environ.get("R89", "../box6_dl/r89")
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"].astype(float); vri = Z["va_rowidx"]
ev = np.load("data/train.npz")["r_ev"][vri]; evk, evinv = np.unique(ev, return_inverse=True); cnt = np.bincount(evinv)


def load(p, rows=None):
    v = np.load(p).ravel().astype(np.float64)
    if rows is not None:
        r = np.load(rows); pos = pd.Series(np.arange(len(r)), index=r).reindex(vri).values
        assert not np.isnan(pos).any(), p; v = v[pos.astype(int)]
    assert len(v) == len(y), (p, len(v)); return v


def zc(p, rows=None):
    v = load(p, rows); q = norm.ppf(rankdata(v) / (len(v) + 1)); return (q - q.mean()) / q.std()


def em(v): return np.bincount(evinv, weights=v) / cnt
def within(v): return v - em(v)[evinv]


BASE = {"P5": load(f"{R89}/box2_PROBE_P5_va.npy"), "f24": zc(f"{R89}/fm_f24_va.npy"),
        "R102": zc(f"{R89}/box3_r102_va.npy"), "r95": zc(f"{R89}/box5_r95clogit_va.npy")}
B = np.column_stack([within(v) for v in BASE.values()])
kf = KFold(4, shuffle=True, random_state=0)
FOLDS = [(np.isin(evinv, tr), np.isin(evinv, te)) for tr, te in kf.split(evk)]


def oof(v):
    r = np.empty(len(v))
    for tr, te in FOLDS:
        m = LinearRegression().fit(B[tr], v[tr]); r[te] = v[te] - m.predict(B[te])
    return r


ry = oof(y)
cands = {}
tsv = pd.read_csv("research_notes/2026-11-03_osprey_r89_frontier.tsv", sep="\t")
for _, r in tsv.iterrows():
    p = os.path.join(R89, r["name"]); rows = None if str(r["rows"]) == "POOL" else os.path.join(R89, str(r["rows"]))
    if os.path.exists(p) and (rows is None or os.path.exists(rows)):
        cands[r["name"]] = (p, rows)
for p in sorted(glob.glob(os.path.join(R89, "*_va.npy"))):
    n = os.path.basename(p)
    if n in cands:
        continue
    try:
        if len(np.load(p).ravel()) == len(y):
            cands[n] = (p, None)
    except Exception:
        pass
SKIP = {"box2_PROBE_P2_va.npy", "box2_PROBE_P4_va.npy", "box2_PROBE_P5_va.npy", "box2_PROBE_P3_va.npy",
        "fm_f24_va.npy", "box3_r102_va.npy", "box5_r95clogit_va.npy", "wolf_w6b_va.npy"}
cands = {n: v for n, v in cands.items() if n not in SKIP and not n.startswith(("box2_a2_combo", "box2_combo", "box2_r7joint"))}
print(f"candidates {len(cands)}", flush=True)
SOFT = ("r84", "j26", "mnlx", "r95", "f24", "r102", "r73", "r78", "j18", "r101", "r99")


def tag(n): return "softmax" if any(s in n.lower() for s in SOFT) else "row-binary"


rows = []
for i, (n, (p, r)) in enumerate(cands.items()):
    try:
        d = within(zc(p, r)); rx = oof(d)
    except Exception as e:
        continue
    pc = float(np.corrcoef(rx, ry)[0, 1])
    fold = [float(np.corrcoef(rx[te], ry[te])[0, 1]) for _, te in FOLDS]
    rows.append(dict(name=n, partial=pc, sign_folds=int(sum(np.sign(f) == np.sign(pc) for f in fold)),
                     kind=tag(n), rows="POOL" if r is None else os.path.basename(r)))
    if (i + 1) % 50 == 0:
        print(f"  {i+1}/{len(cands)}", flush=True)
df = pd.DataFrame(rows).sort_values("partial", ascending=False)
df.to_csv("research_notes/2026-11-03_box6_r127.tsv", sep="\t", index=False)
print(df.head(15).to_string(index=False, formatters={"partial": "{:+.4f}".format}), flush=True)
print("flags >=.02:", int((df.partial >= .02).sum()), " >=.01:", int((df.partial >= .01).sum()), flush=True)
print("R127_DONE", flush=True)
