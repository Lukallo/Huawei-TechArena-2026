import sys; sys.path.insert(0, "/root/w/s")
import numpy as np
from wauc import Sc, subsets, E, ld
from multiprocessing import Pool
P6 = ld("box2_PROBE_P6_va.npy"); P5 = ld("box2_PROBE_P5_va.npy"); f = ld("fm_f24_va.npy")
def run(a):
    nm, bu, g, base = a; b = P6 if base == "P6" else P5; A = Sc(b - 0.07 * f + g * ld(bu)); Bs = Sc(b); one = np.ones(E)
    d0 = A.auc(one) - Bs.auc(one); D = np.array([A.auc(w) - Bs.auc(w) for w in subsets(2000, 0.7, 5)])
    return f"{nm} g {g} vs {base}: in-sample {d0:+.6f} | priv70 B2000 mean {D.mean():+.6f} P {(D>0).mean():.3f} p5 {np.percentile(D,5):+.6f}"
J = [(n, f"magpie_f24{n}_va.npy", g, b) for n in ("bu02", "bu03") for g in (0.06, 0.075, 0.09) for b in ("P5",)] + [("bu03", "magpie_f24bu03_va.npy", 0.075, "P6")]
with Pool(4) as p:
    for r in p.imap(run, J): print(r, flush=True)
