#!/usr/bin/env python3
"""fable-B copy of box3_p9_gate.py (BASE default P5; a new member not in the pool enters as an ADD). Original header:
P9 true-swap gate (box3; mia 05:18, PREREG_R157 rule 1 'true swap'): P7 rebuilt with the member set +/- M, Caruana-48 refit per
house train half, delta on the test half; select {0,1} / confirm {2,3}, stitched confirm-half 1000-event bootstrap. Both arms carry
P7's exact offset column (box3_P7_off_va 95843862), so the arms differ ONLY in the member set.
  NAME=box5_r18j40dk16s4 VA=box/work/r157/box5_r157_va.npy VAROWS=box/work/r157/box5_r157_Rva.npy HSEED=0 python box/box3_p9_gate.py
"""
import copy, hashlib, importlib.util, json, multiprocessing as mp, os, sys
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC
sys.argv = ["gate.py", "show"]
spec = importlib.util.spec_from_file_location("G", "box/gate.py"); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
A2 = "box/work/box3/repro/c14a/z/a2parts"; R = np.load(f"{A2}/a1terms_va.npy").astype(np.float64); J = np.load(f"{A2}/j14cen_va.npy").astype(np.float64)
BASE = os.environ.get("BASE", "P5")                                  # P7 (default) or P5 (08:06 lane)
if BASE == "P5": OFF = np.load("box/work/box3/probe_p5/off_va.npy").astype(np.float64).ravel()
else:
    OFFP = "box/work/autob/ratkoV95_noswap_staged/up/box3_P7_off_va.npy"
    assert hashlib.md5(open(OFFP, "rb").read()).hexdigest()[:8] == "95843862"; OFF = np.load(OFFP).astype(np.float64)
y = G.y.astype(int); N = len(y); E = N // 10
K7 = json.load(open("box/work/box3/repro/kept_combo14a_local.json"))
NAME, VA, VAR = os.environ["NAME"], os.environ["VA"], os.environ["VAROWS"]
K9 = copy.deepcopy(K7); hit = [m for m in K9 if m["name"] == NAME]
if hit: hit[0].update(val=VA, val_rows=VAR)
else:
    W = json.load(open("adx/pool_rg/pool_r6_rg.json"))["weights"]; K9.append(dict(name=NAME, w=W.get(NAME, 0), val=VA, val_rows=VAR, ev="", ev_rows=""))   # fable-B: a NEW member (not in the pool) enters as an ADD with w 0 (Caruana refits the counts anyway)
G.kept = K7; S7 = G.pool("va"); G.kept = K9; S9 = G.pool("va")
assert list(S7) == list(S9)
X7 = np.column_stack([S7[n][0] for n in S7]); X9 = np.column_stack([S9[n][0] for n in S9])
j = list(S7).index(NAME); print(f"swap {NAME}: corr(old, new) {np.corrcoef(X7[:, j], X9[:, j])[0, 1]:.4f}; AUC old {AUC(y, X7[:, j]):.5f} new {AUC(y, X9[:, j]):.5f}", flush=True)
def wblend(X, w): return sum(float(w[k]) * X[:, k] for k in range(X.shape[1]) if w[k]) / float(np.sum(w))
def caruana(X, yy, steps=48):
    cnt = np.zeros(X.shape[1]); cur = np.zeros(len(X))
    for t in range(steps):
        k = max(range(X.shape[1]), key=lambda k: AUC(yy, (cur * t + X[:, k]) / (t + 1))); cnt[k] += 1; cur = (cur * t + X[:, k]) / (t + 1)
    return cnt
rng = np.random.default_rng(int(os.environ.get("HSEED", 0))); halves = []
for rep in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); halves += [h, ~h]
post = lambda X, w: norm.ppf(rankdata(wblend(X, w)) / (N + 1)) + R + 0.105 * J + OFF
def fit(args):
    h, arm = args; X = X7 if arm == 7 else X9; tr = halves[h]; w = caruana(X[tr], y[tr]); return h, arm, w, post(X, w)
with mp.get_context("fork").Pool(8) as P: out = P.map(fit, [(h, a) for h in range(4) for a in (7, 9)])
S = {(h, a): (w, s) for h, a, w, s in out}
d = [AUC(y[~halves[h]], S[(h, 9)][1][~halves[h]]) - AUC(y[~halves[h]], S[(h, 7)][1][~halves[h]]) for h in range(4)]
rb = np.random.default_rng(1); bs = []
for _ in range(1000):
    tot = 0.0
    for h in (2, 3):
        e = np.flatnonzero((~halves[h])[::10]); e = rb.choice(e, len(e)); i = (e[:, None] * 10 + np.arange(10)).ravel()
        tot += AUC(y[i], S[(h, 9)][1][i]) - AUC(y[i], S[(h, 7)][1][i])
    bs.append(tot / 2)
bs = np.array(bs); p, q = (bs > 0).mean(), np.percentile(bs, 10)
wnew = [int(S[(h, 9)][0][j]) for h in range(4)]; wold = [int(S[(h, 7)][0][j]) for h in range(4)]
win = d[2] > 0 and d[3] > 0 and p >= 0.85
print(f"P9GATE[{BASE}] {NAME} seed {os.environ.get('HSEED', 0)}: select [{d[0]*1e6:+.1f} {d[1]*1e6:+.1f}] confirm [{d[2]*1e6:+.1f} {d[3]*1e6:+.1f}]e-6 mean {np.mean(d):+.7f}; "
      f"confirm-boot P {p:.3f} p10 {q:+.7f}; Caruana counts of the slot old {wold} new {wnew}{'  PASS' if win else '  FAIL'}", flush=True)
