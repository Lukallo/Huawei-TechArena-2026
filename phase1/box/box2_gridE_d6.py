#!/usr/bin/env python3
"""box2 GRID E day-6 gate (pre-registered two-period rule, Marsellus 04:20): a column counts only if it confirms on val (B176) AND
holds on box5's day-6 split. Day-6 side: rows = box5_d6_rows (first events after C6), labels box5_d6_y, base = probit(rank(
box5_d6_base_va)) (box5's K24 + G6 family on that split; optionally BASE6=<file> for another day-6 base); columns from
box/work/gridE/feats_d6.npz with the same transform as val (z = std probit(rank) of the event value, or product of two z's).
4 house-style event halves on the d6 events (default_rng(0), 2 reps x 2); g from the symmetric grid [-0.10, 0.10] on the train half,
delta on the test half; PASS = all 4 deltas > 0 and a 1000-event bootstrap of the mean test delta with P >= 0.85, p10 > 0.
usage: [BASE6=<file>] python box/box2_gridE_d6.py name[,name...]
"""
import multiprocessing as mp, os, sys
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC
C = "/home/dcvetkovic/work/perftest/combo_in"; W = "box/work/gridE"
y = np.load(f"{C}/box5_d6_y.npy").astype(int); N = len(y); E = N // 10
b0 = np.load(os.environ.get("BASE6", f"{C}/box5_d6_base_va.npy")).astype(np.float64).ravel(); assert len(b0) == N
BASE = norm.ppf(rankdata(b0) / (N + 1))
FD = np.load(f"{W}/feats_d6.npz"); FX, FN = FD["F"], [str(n) for n in FD["names"]]; assert FX.shape[0] == E
zs = lambda v: (lambda q: (q - q.mean()) / q.std())(norm.ppf(rankdata(v) / (len(v) + 1)))
GRID = np.round(np.arange(-0.10, 0.1001, 0.005), 3)
rng = np.random.default_rng(0); TR = []
for rep in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); TR += [h, ~h]


def col(name):
    z = np.prod([zs(FX[:, FN.index(p)]) for p in name.split("*")], 0) if "*" in name else zs(FX[:, FN.index(name)])
    return np.repeat((z - z.mean()) / z.std(), 10)


def job(name):
    c = col(name); d, gs = [], []
    for tr in TR:
        te = ~tr; g = max(GRID, key=lambda g: AUC(y[tr], BASE[tr] + g * c[tr])); gs.append(float(g))
        d.append(AUC(y[te], BASE[te] + g * c[te]) - AUC(y[te], BASE[te]))
    rb = np.random.default_rng(7); out = []
    for _ in range(1000):
        s = []
        for tr, g in zip(TR, gs):
            ev = np.unique(np.flatnonzero(~tr) // 10); e = rb.choice(ev, len(ev)); i = (e[:, None] * 10 + np.arange(10)).ravel()
            s.append(AUC(y[i], BASE[i] + g * c[i]) - AUC(y[i], BASE[i]))
        out.append(np.mean(s))
    out = np.array(out); d = np.array(d); P, q = (out > 0).mean(), np.percentile(out, 10)
    ok = (d > 0).all() and P >= 0.85 and q > 0
    return f"{name}\td6 {d.mean():+.6f} [{' '.join(f'{x*1e6:+.0f}' for x in d)}]e-6 g {gs}\tboot P {P:.3f} p10 {q:+.6f}\t{'D6PASS' if ok else 'd6fail'}"


if __name__ == "__main__":
    names = sys.argv[1].split(",")
    with mp.get_context("fork").Pool(min(90, len(names))) as pool:
        for line in pool.map(job, names, chunksize=1):
            print(line, flush=True)
