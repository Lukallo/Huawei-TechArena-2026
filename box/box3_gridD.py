#!/usr/bin/env python3
"""GRID D (box3, Marsellus 01:37): blend re-selection under the P5 offset stack.
House halves exactly as box2_offsets.py (gate.py data, default_rng(0), 2 reps x 2 event halves = h0..h3, h1 = ~h0, h3 = ~h2).
Score form = probit(rank(Caruana-48 blend)) + R + 0.105 J + OFF_P5 (P5's fixed offset column: 0.07 f24 + 0.02 R102 + r95 split + 0.034 W6b).
  REF   = Caruana over P5's member set (pool 10 + combo14a's 19 kept) on each train half (the shipped refit form)
  D1    = Caruana over P5's set + every R89 inventory file (osprey's frontier table, box/work/gridD/r89) on each train half
  D2_16 / D2_64 = L33 bag: mean Caruana counts over NB random event sub-halves of the train half (P5's member set), NB 16 vs 64
Report test-half delta vs REF per half; SELECT = halves {0,1}, CONFIRM = {2,3}; winner iff both confirm deltas > 0 and the
1000-event bootstrap of (arm - REF) on the stitched confirm test halves gives P >= 0.85 (and p10 > 0).
  python box/box3_gridD.py   (NP=<procs>)
"""
import importlib.util
import json
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

NP = int(os.environ.get("NP", 48))
sys.argv = ["gate.py", "show"]
spec = importlib.util.spec_from_file_location("G", "box/gate.py"); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
A2 = "box/work/box3/repro/c14a/z/a2parts"; R = np.load(f"{A2}/a1terms_va.npy"); J = np.load(f"{A2}/j14cen_va.npy")
OFF = np.load(os.environ.get("OFFV", "box/work/box3/probe_p5/off_va.npy")).astype(np.float64).ravel()   # R153: B176 offsets
y = G.y.astype(int); N = len(y); E = N // 10
base = json.load(open("box/work/box3/repro/kept_combo14a_local.json")); bnames = {m["name"] for m in base}
D = "box/work/gridD/r89"; np.save(f"{D}/_POOL_Rva.npy", np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"])
tsv = pd.read_csv("research_notes/2026-11-03_osprey_r89_frontier.tsv", sep="\t"); extra = []
for _, r in tsv.iterrows():
    n = r["name"][:-len("_va.npy")] if r["name"].endswith("_va.npy") else r["name"]
    rows = "_POOL_Rva.npy" if str(r["rows"]) == "POOL" else str(r["rows"])
    if n.startswith(("box2_combo", "box2_PROBE", "box2_a2", "box2_r7joint", "combo")):   # whole blends / probes: not members
        continue
    if n in bnames or not (os.path.exists(f"{D}/{r['name']}") and os.path.exists(f"{D}/{rows}")):
        continue
    extra.append(dict(name="X_" + n, val=f"{D}/{r['name']}", val_rows=f"{D}/{rows}", w=1.0))
G.kept = base; Sb = G.pool("va"); bcols = list(Sb)
G.kept = base + extra
try:
    Sa = G.pool("va")
except AssertionError as e:                                       # drop files whose rows miss pool val rows, one by one
    good = []
    for m in extra:
        G.kept = base + [m]
        try: G.pool("va"); good.append(m)
        except AssertionError: print("drop", m["name"], flush=True)
    G.kept = base + good; Sa = G.pool("va")
acols = list(Sa); X = np.column_stack([Sa[n][0] for n in acols]).astype(np.float64)
bidx = np.array([acols.index(n) for n in bcols])
print(f"P5 set {len(bidx)} cols; all {len(acols)} cols (+{len(acols) - len(bidx)} inventory)", flush=True)


def wblend(Xm, w):
    acc = np.zeros(len(Xm), np.float64)
    for j in range(Xm.shape[1]):
        if w[j]: acc = acc + float(w[j]) * Xm[:, j]
    return acc / float(np.sum(w))


def caruana(Xm, yy, steps=48):
    cnt = np.zeros(Xm.shape[1]); cur = np.zeros(len(Xm))
    for t in range(steps):
        j = max(range(Xm.shape[1]), key=lambda j: AUC(yy, (cur * t + Xm[:, j]) / (t + 1)))
        cnt[j] += 1; cur = (cur * t + Xm[:, j]) / (t + 1)
    return cnt


post = lambda Xm, w: norm.ppf(rankdata(wblend(Xm, w)) / (N + 1)) + R + 0.105 * J + OFF
rng = np.random.default_rng(0); halves = []
for rep in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); halves += [h, ~h]


def fit(job):
    kind, h, b = job; tr = halves[h]
    if kind == "REF": return job, caruana(X[tr][:, bidx], y[tr])
    if kind == "D1": return job, caruana(X[tr], y[tr])
    evr = np.flatnonzero(tr[::10]); r = np.random.default_rng(1000 + b).random(len(evr)) < 0.5   # L33 sub-half of the train half
    sub = np.zeros(N, bool); sub[(evr[r][:, None] * 10 + np.arange(10)).ravel()] = True
    return job, caruana(X[sub][:, bidx], y[sub])


jobs = [("REF", h, 0) for h in range(4)] + [("D1", h, 0) for h in range(4)] + ([] if os.environ.get("ONLY") == "D1" else [("BAG", h, b) for h in range(4) for b in range(64)])
with mp.get_context("fork").Pool(NP) as P:
    out = dict(P.map(fit, jobs, chunksize=1))
arms = {}
for h in range(4):
    te = ~halves[h]
    wr = np.zeros(X.shape[1]); wr[bidx] = out[("REF", h, 0)]; ref = post(X, wr)
    w1 = out[("D1", h, 0)]; d1 = post(X, w1)
    s = {"REF": ref, "D1": d1}
    for nb in (() if os.environ.get("ONLY") == "D1" else (16, 64)):
        wb = np.zeros(X.shape[1]); wb[bidx] = np.mean([out[("BAG", h, b)] for b in range(nb)], 0); s[f"D2_{nb}"] = post(X, wb)
    for k, v in s.items(): arms.setdefault(k, []).append((v, te))
    picked = {acols[j]: int(c) for j, c in enumerate(w1) if c and j not in set(bidx)}
    print(f"half {h}: D1 picked inventory {picked}", flush=True)
ev = np.arange(E); rb = np.random.default_rng(1)
for a in (("D1",) if os.environ.get("ONLY") == "D1" else ("D1", "D2_16", "D2_64")):
    d = [AUC(y[te], v[te]) - AUC(y[te], arms["REF"][h][0][te]) for h, (v, te) in enumerate(arms[a])]
    ci = np.concatenate([np.flatnonzero(arms[a][h][1][::10]) for h in (2, 3)])          # confirm test-half events
    sa = [arms[a][h][0] for h in (2, 3)]; sr = [arms["REF"][h][0] for h in (2, 3)]; te2 = [arms[a][h][1] for h in (2, 3)]
    bs = []
    for _ in range(1000):
        tot = 0.0
        for k in range(2):
            e = np.flatnonzero(te2[k][::10]); e = rb.choice(e, len(e)); i = (e[:, None] * 10 + np.arange(10)).ravel()
            tot += AUC(y[i], sa[k][i]) - AUC(y[i], sr[k][i])
        bs.append(tot / 2)
    bs = np.array(bs); p, q10 = (bs > 0).mean(), np.percentile(bs, 10)
    win = d[2] > 0 and d[3] > 0 and p >= 0.85 and q10 > 0
    print(f"GRIDD {a:6s} vs REF: select [{d[0] * 1e5:+.1f} {d[1] * 1e5:+.1f}] confirm [{d[2] * 1e5:+.1f} {d[3] * 1e5:+.1f}]e-5 "
          f"mean {np.mean(d):+.6f}; confirm-boot P {p:.3f} p10 {q10:+.6f}{'  WINNER' if win else ''}", flush=True)
