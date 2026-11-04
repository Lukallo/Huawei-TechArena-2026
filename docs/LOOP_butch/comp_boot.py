"""butch: per-component private-like bootstrap on a stacked val score.
  python comp_boot.py BASE_va.npy B name=col.npy:g[:swapfrom=col2.npy:g2] ...
For each component, score(s) = BASE + (s-1) g col (s=1 -> BASE itself; s=0 -> component removed). With swapfrom: the reference
(s=0) also removes nothing else; score(s) = BASE - g2 col2 + s g col  (a SWAP arm; g = proposed g).
Reports: in-sample delta(s=1 vs 0); 70 % private-like bootstrap (B) P(delta>0), mean, 5/10 pct; the argmax-s distribution;
cross-fit honest delta (s picked on one event half, scored on the other; 4 reps) and its bootstrap P on rep 0."""
import sys, os; sys.path.insert(0, "/root/w/s")
import numpy as np
from multiprocessing import Pool
from scipy.special import ndtri
from wauc import Sc, subsets, E, ld
S = [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
base_n, B = sys.argv[1], int(sys.argv[2]); comps = sys.argv[3:]
base = ld(base_n)
def L(p): return np.load(p if p.startswith("/") else "/root/w/dl/" + p).astype(np.float64).ravel()
def run(spec):
    name, rest = spec.split("=", 1); parts = rest.split(":"); col, g = L(parts[0]), float(parts[1])
    if len(parts) > 2:  # swap
        c2, g2 = L(parts[2]), float(parts[3]); ref = base - g2 * c2; scores = [ref + s * g * col for s in S]
    else:
        scores = [base + (s - 1) * g * col for s in S]
    sc = [Sc(x) for x in scores]; one = np.ones(E); i0, i1 = S.index(0), S.index(1.0)
    ins = [x.auc(one) for x in sc]; d_in = ins[i1] - ins[i0]
    rng = np.random.default_rng(7); cf = []; picks = []
    for rep in range(4):
        h = (rng.random(E) < 0.5).astype(float); a = []
        for tr in (h, 1 - h):
            te = 1 - tr; k = int(np.argmax([x.auc(tr) for x in sc])); picks.append(S[k])
            a.append((sc[k].auc(te) - sc[i0].auc(te), k))
        cf.append(np.mean([t[0] for t in a]))
        if rep == 0: h0, kA, kB = h, a[0][1], a[1][1]
    D, AM, DCF = [], [], []
    for w in subsets(B, 0.7, 11):
        v = [x.auc(w) for x in sc]; D.append(v[i1] - v[i0]); AM.append(S[int(np.argmax(v))])
        wB, wA = w * (1 - h0), w * h0
        DCF.append(0.5 * ((sc[kA].auc(wB) - sc[i0].auc(wB)) + (sc[kB].auc(wA) - sc[i0].auc(wA))))
    D, AM, DCF = map(np.array, (D, AM, DCF))
    curve = " ".join(f"{s:g}:{(v - ins[i0]) * 1e6:+.1f}" for s, v in zip(S, ins))
    q = np.percentile(AM, [10, 50, 90])
    return (f"{name:10s} g {g:.3f} | in-sample d {d_in:+.6f} | priv70 B{B}: mean {D.mean():+.6f} P {(D > 0).mean():.3f} p5 {np.percentile(D, 5):+.6f} p10 {np.percentile(D, 10):+.6f}"
            f" | argmax s p10/50/90 {q[0]:g}/{q[1]:g}/{q[2]:g} | cross-fit honest {np.mean(cf):+.6f} (reps {np.round(np.array(cf) * 1e6, 1).tolist()}e-6, s picked {picks}) P_cf {(DCF > 0).mean():.3f}"
            f" | curve(e-6 vs s=0) {curve}")
if __name__ == "__main__":
    with Pool(int(os.environ.get("J", 4))) as p:
        for r in p.imap(run, comps): print(r, flush=True)
