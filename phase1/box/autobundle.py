#!/usr/bin/env python3
"""AUTO-BUNDLER (box3, Marsellus 02:16). Reads box/gates.tsv rows with status == confirmed and base == P5, staircase-stacks them on P5
honestly, reports the joint delta vs P5 and, at >= +0.00022, builds box2_PROBE_ratkoV95.csv through box3's pinned path.
Protocol (as box/box3_bundle.py): house halves (default_rng(0), 2 reps x 2 event halves); per half a Caruana-48 refit of P5's member set
on the train half; P5 form = probit(rank(blend)) + R + 0.105 J + 0.07 f24 + 0.02 R102 + r95 split + 0.034 W6b.
Components: kind 'posterior-swap' replaces f24 (its g searched in [0, 0.14]); every other kind is additive. In order of conf_delta, each
candidate is split into event mean + within part, each residualised (OLS on val) on the already-ACTIVE components' event means /
within parts, re-standardised; it is kept iff its INCREMENTAL gain (active + c vs active, all g refitted jointly on each train half) is
> 0 on both confirm halves {2,3} with confirm-half bootstrap P >= 0.85. Final: joint (active) vs P5, select {0,1} / confirm {2,3} / all 4.
Build (delta >= THRESH, ONLY when BUILD=1 or the threshold is met): g = median over halves x sqrt((P - .5) / .5) shrink; ev columns =
the same residualisation coefficients applied to the ev side; OFF = P5's ev offsets with the swap + the kept components.
  python box/autobundle.py            (one pass; prints the MESSAGES line, appends the gates.tsv row to box/work/autob/pending_rows.tsv)
"""
import csv
import importlib.util
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time

import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

THRESH = float(os.environ.get("THRESH", 0.00022)); W = "box/work/autob"; os.makedirs(W, exist_ok=True)
REL = ["box-results", "box-results-2", "box-results-3"]
stamp = time.strftime("%Y-%m-%d %H:%M", time.gmtime())


def fetch(name, release):
    p = f"{W}/{name}"
    if os.path.exists(p): return p
    for loc in ([release] if release else []) + REL:
        if loc.startswith("loop-"):
            br, _, _ = loc.partition("@")
            for sub in ("docs/LOOP_%s/out/" % br.split("-", 1)[1], ""):
                r = subprocess.run(["git", "show", f"origin/{br}:{sub}{name}"], capture_output=True)
                if r.returncode == 0: open(p, "wb").write(r.stdout); return p
            continue
        r = subprocess.run([sys.executable, "../../../box/ghrel.py", "download", loc, name], cwd=W, capture_output=True)
        if r.returncode == 0 and os.path.exists(p): return p
    for d in ("box/work/vin", "box/work/gA", "box/work/r146", "box/work/joint", "box/work/box3/c13in"):   # box3-local copies
        if os.path.exists(f"{d}/{name}"): return f"{d}/{name}"
    raise FileNotFoundError(name)


subprocess.run(["git", "fetch", "-q", "origin"], capture_output=True)
rows = [r for r in csv.DictReader(open("box/gates.tsv"), delimiter="\t")
        if r.get("status", "").strip() == "confirmed" and r.get("base", "").strip() == "P5" and r.get("kind", "") != "autobundle"]
comps = []
for r in rows:
    try:
        va = fetch(r["va_file"].strip(), r.get("release", "").strip())
        comps.append(dict(name=r["component"].strip(), kind=r["kind"].strip(), conf=float(r["conf_delta"]), va=va,
                          ev_file=r["ev_file"].strip(), release=r.get("release", "").strip()))
    except Exception as e:
        print(f"skip {r['component']}: {e}", flush=True)
comps.sort(key=lambda c: -c["conf"])
_seen = set(); _d = []
for c in comps:                                     # registry may list the same file twice (re-gates / release fixes): keep the best row
    k = os.path.basename(c["va"])
    if k in _seen: continue
    _seen.add(k); _d.append(c)
comps = _d
print(f"{stamp} confirmed P5 components: {[c['name'] for c in comps]}", flush=True)

sys.argv = ["gate.py", "show"]
spec = importlib.util.spec_from_file_location("G", "box/gate.py"); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
A2 = "box/work/box3/repro/c14a/z/a2parts"; R = np.load(f"{A2}/a1terms_va.npy").astype(np.float64); J = np.load(f"{A2}/j14cen_va.npy").astype(np.float64)
ld = lambda p: np.load(p).astype(np.float64).ravel()
f24 = ld("box/work/box3/c13in/fm_f24_va.npy")
OTHER = 0.02 * ld("box/work/r102/r102_va.npy") + ld("box/work/box3/probe_p4/r95off_va.npy") + 0.034 * ld("box/work/w6b/wolf_w6b_va.npy")
y = G.y.astype(int); N = len(y); E = N // 10
G.kept = json.load(open("box/work/box3/repro/kept_combo14a_local.json")); Sv = G.pool("va"); X = np.column_stack([Sv[n][0] for n in Sv]).astype(np.float64)
em = lambda v: v.reshape(-1, 10).mean(1); wi = lambda v: (v.reshape(-1, 10) - v.reshape(-1, 10).mean(1, keepdims=True)).ravel()
GRID = np.round(np.arange(-0.03, 0.0801, 0.005), 4); SWAPG = np.round(np.arange(0.0, 0.1401, 0.01), 3)


def wblend(Xm, w):
    acc = np.zeros(len(Xm))
    for j in range(Xm.shape[1]):
        if w[j]: acc = acc + float(w[j]) * Xm[:, j]
    return acc / float(np.sum(w))


def caruana(Xm, yy, steps=48):
    cnt = np.zeros(Xm.shape[1]); cur = np.zeros(len(Xm))
    for t in range(steps):
        j = max(range(Xm.shape[1]), key=lambda j: AUC(yy, (cur * t + Xm[:, j]) / (t + 1)))
        cnt[j] += 1; cur = (cur * t + Xm[:, j]) / (t + 1)
    return cnt


rng = np.random.default_rng(0); halves = []
for rep in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); halves += [h, ~h]
BASE = []
for h in range(4):
    BASE.append(norm.ppf(rankdata(wblend(X, caruana(X[halves[h]], y[halves[h]]))) / (N + 1)) + R + 0.105 * J + OTHER)
print("half bases ready", flush=True)


def fit(h, swapcol, cols):
    """joint g fit on train half h; returns (g dict, test score)."""
    tr = halves[h]; b = BASE[h]
    g = {"swap": 0.07 if swapcol is None else 0.085, **{k: 0.0 for k in cols}}
    sw = f24 if swapcol is None else swapcol
    sc = lambda gg: b + gg["swap"] * sw + sum(gg[k] * cols[k] for k in cols)
    keys = (["swap"] if swapcol is not None else []) + list(cols)
    for _ in range(3):
        for k in keys:
            grid = SWAPG if k == "swap" else GRID
            g[k] = float(max(grid, key=lambda v: AUC(y[tr], sc({**g, k: v})[tr])))
    return g, sc(g)


def compare(spec_a, spec_b):
    """per-half test deltas (a - b) and confirm-half bootstrap."""
    d, sa, sb = [], {}, {}
    for h in range(4):
        te = ~halves[h]; ga, a = fit(h, *spec_a); gb, b = fit(h, *spec_b); sa[h] = (ga, a); sb[h] = b
        d.append(AUC(y[te], a[te]) - AUC(y[te], b[te]))
    rb = np.random.default_rng(1); bs = []
    for _ in range(1000):
        tot = 0.0
        for h in (2, 3):
            e = np.flatnonzero((~halves[h])[::10]); e = rb.choice(e, len(e)); i = (e[:, None] * 10 + np.arange(10)).ravel()
            tot += AUC(y[i], sa[h][1][i]) - AUC(y[i], sb[h][i])
        bs.append(tot / 2)
    bs = np.array(bs); return np.array(d), (bs > 0).mean(), np.percentile(bs, 10), sa


swapcol = None; active = {}; resid = {}; log = []
for c in comps:
    raw = ld(c["va"])
    if c["kind"] == "posterior-swap":
        cand = (raw - raw.mean()) / raw.std()
        d, p, q, _ = compare((cand, active), (swapcol, active))
        keep = d[2] > 0 and d[3] > 0 and p >= 0.85
        log.append(f"{c['name']} (swap) inc conf [{d[2]*1e5:+.1f} {d[3]*1e5:+.1f}] P {p:.2f} {'KEEP' if keep else 'drop'}")
        if keep: swapcol = cand; resid[c["name"]] = ("swap", None)
        continue
    m, w = em(raw), wi(raw)
    Am = np.column_stack([np.ones(E)] + [em(v) for v in active.values()]); Aw = [wi(v) for v in active.values()]
    bm = np.linalg.lstsq(Am, m, rcond=None)[0]; mr = m - Am @ bm
    bw = np.linalg.lstsq(np.column_stack(Aw), w, rcond=None)[0] if Aw else np.zeros(0); wr = w - (np.column_stack(Aw) @ bw if Aw else 0)
    v = np.repeat(mr, 10) + wr; sd = v.std() if v.std() > 0 else 1.0; v = v / sd
    d, p, q, _ = compare((swapcol, {**active, c["name"]: v}), (swapcol, active))
    keep = d[2] > 0 and d[3] > 0 and p >= 0.85
    log.append(f"{c['name']} inc conf [{d[2]*1e5:+.1f} {d[3]*1e5:+.1f}] P {p:.2f} {'KEEP' if keep else 'drop'}")
    if keep: active[c["name"]] = v; resid[c["name"]] = (c, dict(bm=bm, bw=bw, sd=sd, act=list(active)[:-1]))
print("staircase:", " | ".join(log), flush=True)
d, p, q, sa = compare((swapcol, active), (None, {}))
full = float(np.mean(d)); conf = float(np.mean(d[2:])); sel = float(np.mean(d[:2]))
gmed = {k: float(np.median([sa[h][0][k] for h in range(4)])) for k in sa[0][0]}
shrink = float(np.sqrt(max(p - 0.5, 0) / 0.5))
line = (f"{stamp} UTC | box3 (autobundle) → Marsellus, all | **AUTOBUNDLE on P5: joint {full:+.6f} (select {sel:+.6f} / confirm {conf:+.6f} "
        f"[{d[2]*1e5:+.1f} {d[3]*1e5:+.1f}]e-5, conf-boot P {p:.3f}, p10 {q:+.6f})**, target +{THRESH:.5f}; kept {['R146 swap' if swapcol is not None else None] + list(active)}; "
        f"median g {json.dumps({k: round(v, 4) for k, v in gmed.items()})}, shrink {shrink:.3f}; staircase: {' | '.join(log)}")
print(line, flush=True)
open(f"{W}/last_line.txt", "w").write(line + "\n")
with open(f"{W}/pending_rows.tsv", "a") as f:
    f.write("\t".join([stamp, "box3", "AUTOBUNDLE", "autobundle", "P5", f"{sel:+.6f}", f"{conf:+.6f}",
                       ",".join("+" if x > 0 else "-" for x in d[2:]), f"{p:.3f}", json.dumps(gmed), "", "", "", "", "", "pending",
                       f"kept {list(active)} swap {swapcol is not None}"]) + "\n")
json.dump(dict(full=full, conf=conf, P=p, g=gmed, shrink=shrink, kept=list(active), swap=swapcol is not None,
               comps={c['name']: dict(ev=c['ev_file'], release=c['release'], kind=c['kind']) for c in comps},
               resid={k: (None if v[1] is None else dict(bm=v[1]['bm'].tolist(), bw=v[1]['bw'].tolist(), sd=v[1]['sd'], act=v[1]['act']))
                      for k, v in resid.items()}), open(f"{W}/last_bundle.json", "w"))
if full >= THRESH and conf >= THRESH * 0.8 and p >= 0.85:
    print("THRESHOLD MET -> build ratkoV95 with box/work/autob/build_ratkoV95.py", flush=True)
    subprocess.run([sys.executable, "box/work/autob/build_ratkoV95.py"])
