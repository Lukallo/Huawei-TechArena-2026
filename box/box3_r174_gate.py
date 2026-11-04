#!/usr/bin/env python3
"""R174 ACTIVITY-CONDITIONED BLEND WEIGHTS gate (box3 + vincent, Marsellus 12:52; groups = vincent's 12:45 pre-registration).
Activity = #events of the row's user in the 4 days before the cut (val: [T0, C4), matched-window definition; label-free).
Groups: LIGHT 0-3 (incl. cold), MEDIUM 4-10, HEAVY >= 11.
Per C4 house half h (gate.py data, default_rng(HSEED), 2 reps x 2 halves):
  CONTROL = P5's procedure on the train half: BAG-16 Caruana-48 on all its rows (each round = a random half of the train half).
  ARM G   = the same BAG-16 Caruana-48 fit SEPARATELY on each group's rows of the train half (same bag sub-sample, restricted
            to the group); each row is blended with its own group's counts.
  Both: blend -> probit(rank over all C4 val rows) + R + 0.105 J + OFF_P5 (offsets frozen at P5's g's); delta on the test half.
Reads (declared before any run): standard val (select {0,1} / confirm {2,3}, per-half boot), delay-weighted val
(vincent_delayw_va 0cdf0336), per-group confirm deltas; pass = confirm mean > 0, both confirm halves >= 0, P >= 0.85, select mean
>= -0.00001 on standard AND delay-weighted. Activity-weighted leg only with a cleared matched-window file (ACTW / ACTW_MD5 /
ACTW_CLEARED, as box3_r170_gate.py).
  HSEED=0 NP=48 python box/box3_r174_gate.py
"""
import hashlib, importlib.util, json, multiprocessing as mp, os, sys
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

sys.argv = ["gate.py", "show"]
spec = importlib.util.spec_from_file_location("G", "box/gate.py"); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
A2 = "box/work/box3/repro/c14a/z/a2parts"; R = np.load(f"{A2}/a1terms_va.npy").astype(np.float64); J = np.load(f"{A2}/j14cen_va.npy").astype(np.float64)
OFF = np.load("box/work/box3/probe_p5/off_va.npy").astype(np.float64).ravel()
y4 = G.y.astype(int); N4 = len(y4); E4 = N4 // 10
G.kept = json.load(open("box/work/box3/repro/kept_combo14a_local.json")); S4 = G.pool("va"); names = list(S4)
X4 = np.column_stack([S4[n][0] for n in names]).astype(np.float64)
# activity groups (label-free): user's events in [T0, C4)
T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY
T = np.load("data/train.npz"); vri = np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"]; ev = T["r_ev"][vri][::10]; usr = T["e_user"][ev].astype(np.int64)
m = (T["e_ts"] >= T0) & (T["e_ts"] < C4); cnt = np.bincount(T["e_user"][m].astype(np.int64), minlength=usr.max() + 1)[usr]
grp_ev = np.where(cnt <= 3, 0, np.where(cnt <= 10, 1, 2)); GN = ["LIGHT 0-3", "MEDIUM 4-10", "HEAVY >=11"]
print("group shares (events):", {GN[g]: round(float((grp_ev == g).mean()), 3) for g in range(3)}, flush=True)
if os.environ.get("DRYRUN") == "1": sys.exit(0)   # input / group check only, no fit, no read
def evrows(mask_ev): return (np.flatnonzero(mask_ev)[:, None] * 10 + np.arange(10)).ravel()
def wblend(X, w): return sum(float(w[j]) * X[:, j] for j in range(X.shape[1]) if w[j]) / float(np.sum(w))
def caruana(X, yy, steps=48):
    cnt = np.zeros(X.shape[1]); cur = np.zeros(len(X))
    for t in range(steps):
        j = max(range(X.shape[1]), key=lambda k: AUC(yy, (cur * t + X[:, k]) / (t + 1))); cnt[j] += 1; cur = (cur * t + X[:, j]) / (t + 1)
    return cnt
rng = np.random.default_rng(int(os.environ.get("HSEED", 0))); halves = []
for rep in range(2):
    h = rng.random(E4) < 0.5; halves += [h, ~h]
NB = int(os.environ.get("BAG", 16))
def fit(args):
    h, arm, b = args; r = np.random.default_rng(10_000 * h + b); sub = halves[h] & (r.random(E4) < 0.5)
    if arm == "control": return args, caruana(X4[evrows(sub)], y4[evrows(sub)])
    g = int(arm[1]); i = evrows(sub & (grp_ev == g)); return args, caruana(X4[i], y4[i])
jobs = [(h, a, b) for h in range(4) for a in ("control", "g0", "g1", "g2") for b in range(NB)]
with mp.get_context("fork").Pool(int(os.environ.get("NP", 48))) as P: out = dict(P.map(fit, jobs, chunksize=1))
grp_row = np.repeat(grp_ev, 10)
def post_blend(bl): return norm.ppf(rankdata(bl) / (N4 + 1)) + R + 0.105 * J + OFF
S = {}
for h in range(4):
    wc = np.mean([out[(h, "control", b)] for b in range(NB)], 0); S[(h, "control")] = post_blend(wblend(X4, wc))
    bl = np.zeros(N4)
    for g in range(3):
        wg = np.mean([out[(h, f"g{g}", b)] for b in range(NB)], 0); rows = grp_row == g; bl[rows] = wblend(X4[rows], wg)
    S[(h, "G")] = post_blend(bl)
DW = "box/work/r170/vincent_delayw_va.npy"; assert md5(DW) == "0cdf0336"; wv = np.load(DW).astype(np.float64)
def leg(wt, tag, seed):
    d = []
    for h in range(4):
        te = evrows(~halves[h]); kw = {} if wt is None else {"sample_weight": wt[te]}
        d.append(AUC(y4[te], S[(h, "G")][te], **kw) - AUC(y4[te], S[(h, "control")][te], **kw))
    rb = np.random.default_rng(seed); bs = []
    for _ in range(1000):
        tot = 0.0
        for h in (2, 3):
            e = np.flatnonzero(~halves[h]); e = rb.choice(e, len(e)); i = (e[:, None] * 10 + np.arange(10)).ravel(); kw = {} if wt is None else {"sample_weight": wt[i]}
            tot += AUC(y4[i], S[(h, "G")][i], **kw) - AUC(y4[i], S[(h, "control")][i], **kw)
        bs.append(tot / 2)
    bs = np.array(bs); p = (bs > 0).mean(); win = np.mean(d[2:]) > 0 and d[2] >= 0 and d[3] >= 0 and p >= 0.85 and np.mean(d[:2]) >= -0.00001
    print(f"R174 {tag} seed {os.environ.get('HSEED', 0)}: select [{d[0]*1e6:+.1f} {d[1]*1e6:+.1f}] confirm [{d[2]*1e6:+.1f} {d[3]*1e6:+.1f}]e-6 "
          f"confirm mean {np.mean(d[2:]):+.7f}; P {p:.3f} p10 {np.percentile(bs, 10):+.7f}{'  PASS' if win else '  FAIL'}", flush=True)
leg(None, "STANDARD", 1); leg(wv, "DELAY-WEIGHTED", 2)
for g in range(3):
    dd = []
    for h in (2, 3):
        i = evrows((~halves[h]) & (grp_ev == g)); dd.append(AUC(y4[i], S[(h, "G")][i]) - AUC(y4[i], S[(h, "control")][i]))
    print(f"R174 group {GN[g]:12s}: confirm-half deltas [{dd[0]*1e6:+.1f} {dd[1]*1e6:+.1f}]e-6", flush=True)
for g in range(3):
    print(f"mean counts {GN[g]}:", {n: round(float(np.mean([out[(h, f'g{g}', b)][j] for h in range(4) for b in range(NB)])), 2) for j, n in enumerate(names) if np.mean([out[(h, f'g{g}', b)][j] for h in range(4) for b in range(NB)]) > 0.25}, flush=True)
