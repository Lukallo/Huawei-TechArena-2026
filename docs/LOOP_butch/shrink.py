import sys; sys.path.insert(0, "/root/w/s")
import numpy as np
from wauc import Sc, subsets, E, ld
from multiprocessing import Pool
B = ld("B176_butch_va.npy"); C = {k: ld(f"b176c_{k}_va.npy") for k in ("pt3s2", "tb14max", "ixnact")}; r95d = ld("box2_r95d_va.npy")
def var(d):  # d = dict of g changes vs B176
    return B + sum(dg * (r95d if k == "r95d" else C[k]) for k, dg in d.items())
V = {"drop ixn": {"ixnact": -0.005},
     "drop ixn, pt3s2 .0075": {"ixnact": -0.005, "pt3s2": -0.0075},
     "drop ixn+pt3s2": {"ixnact": -0.005, "pt3s2": -0.015},
     "butch all (ixn 0, pt .0075, tb .013, r95d .04)": {"ixnact": -0.005, "pt3s2": -0.0075, "tb14max": -0.0045, "r95d": -0.019}}
b0 = Sc(B); one = np.ones(E); W = list(subsets(2000, 0.7, 21))
def run(k):
    s = Sc(var(V[k])); d = np.array([s.auc(w) - b0.auc(w) for w in W])
    return f"{k:48s}: in-sample {s.auc(one) - b0.auc(one):+.7f} | priv70 mean {d.mean():+.7f} sd {d.std():.7f} P(better) {(d > 0).mean():.3f} p5 {np.percentile(d, 5):+.7f}"
with Pool(4) as p:
    for r in p.imap(run, list(V)): print(r, flush=True)
