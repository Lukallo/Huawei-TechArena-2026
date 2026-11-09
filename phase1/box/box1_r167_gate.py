#!/usr/bin/env python3
"""box1 R167-f24 gate (pre-registered 09:4x). Columns = std(log mean_runs p) from box/work/r167/runs (Nihal estimator, box1 harness):
n3 = the 3 shipped IS configs, n16 = + 13 seeds cycling them. VAL: SWAP on P5 (box2_PROBE_P5_va 6653aceb) at the SHIPPED g 0.07:
P5 - 0.07 fm_f24 + 0.07 new (no fit), and g refit per half; plus like-for-like n3 -> n16. D6: A = probit(box5_d6_base) + g_f f24col + R102 + W6b
(g's refit per house train half), old f24col = magpie_d6_f24 (pre-registered) and n3_d6 (like-for-like), new = n16_d6; delta on test halves."""
import glob, re, numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as A
L = lambda p: np.load(p).astype(np.float64).ravel(); zs = lambda x: (x - x.mean()) / x.std(); pr = lambda v: ndtri(rankdata(v) / (len(v) + 1))
R = "box/work/r167/runs"
def col(mode, n):
    fs = sorted(glob.glob(f"{R}/f24_{mode}_K*_p.npy"), key=lambda f: int(re.search(r"_s(\d+)_p", f).group(1)))[:n]
    seeds = [int(re.search(r"_s(\d+)_p", f).group(1)) for f in fs]; assert seeds == list(range(n)) or sorted(seeds) == list(range(n)), seeds
    return zs(np.log(np.mean([L(f) for f in fs], 0) + 1e-12))
def halves(n):
    r = np.random.default_rng(0); E = n // 10; return [np.repeat(r.random(E) < 0.5, 10) for _ in range(2)]
def bootP(y, a, b):
    E = len(y) // 10; r = np.random.default_rng(1)
    def wauc(sc, w):
        o = np.argsort(sc, kind="mergesort"); _, inv = np.unique(sc[o], return_inverse=True)
        wp = np.bincount(inv, w[o] * y[o]); wn = np.bincount(inv, w[o] * (1 - y[o])); cn = np.cumsum(wn) - wn
        return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))
    return float(np.mean([(lambda w: wauc(a, w) - wauc(b, w))(np.repeat(np.bincount(r.integers(0, E, E), minlength=E).astype(float), 10)) > 0 for _ in range(300)]))
fm_va, fm_ev = L("box/work/combo13/fm_f24_va.npy"), L("box/work/combo13/fm_f24_ev.npy")
c = {(m, n): col(m, n) for m in ("va", "d6", "ev") for n in (3, 16)}
yv = np.load("adx/pool_rg/pool_r6_rg.npz")["y_va"].astype(int)
print(f"repro: corr(n3, fm_f24) va {np.corrcoef(c['va', 3], fm_va)[0, 1]:.5f} ev {np.corrcoef(c['ev', 3], fm_ev)[0, 1]:.5f} | corr(n3, n16) va {np.corrcoef(c['va', 3], c['va', 16])[0, 1]:.5f} "
      f"d6 {np.corrcoef(c['d6', 3], c['d6', 16])[0, 1]:.5f} ev {np.corrcoef(c['ev', 3], c['ev', 16])[0, 1]:.5f} | AUC va fm {A(yv, fm_va):.5f} n3 {A(yv, c['va', 3]):.5f} n16 {A(yv, c['va', 16]):.5f}", flush=True)
P5 = L("box/work/combo13/box2_PROBE_P5_va.npy"); H = halves(len(yv)); SP = [H[0], ~H[0], H[1], ~H[1]]
GS = np.round(np.arange(0.0, 0.1401, 0.005), 3)
def val_swap(nm, old, new):
    base = P5 - 0.07 * zs(old); a = base + 0.07 * new; b = P5
    d = [A(yv[~tr], a[~tr]) - A(yv[~tr], b[~tr]) for tr in SP]
    print(f"VAL {nm:24s} fixed g 0.07: d {np.round(np.array(d) * 1e6).astype(int).tolist()}e-6 sel {np.mean(d[:2]):+.7f} conf {np.mean(d[2:]):+.7f} ({sum(x > 0 for x in d)}/4) bootP(full) {bootP(yv, a, b):.3f}", flush=True)
    dr = []
    for tr in SP:
        go = max(GS, key=lambda g: A(yv[tr], base[tr] + g * zs(old)[tr])); gn = max(GS, key=lambda g: A(yv[tr], base[tr] + g * new[tr]))
        dr.append((go, gn, A(yv[~tr], (base + gn * new)[~tr]) - A(yv[~tr], (base + go * zs(old))[~tr])))
    print(f"    refit g per half (old, new): {[(q[0], q[1]) for q in dr]} d {np.round(np.array([q[2] for q in dr]) * 1e6).astype(int).tolist()}e-6 conf {np.mean([q[2] for q in dr[2:]]):+.7f}", flush=True)
val_swap("fm_f24 -> n16", fm_va, c["va", 16]); val_swap("fm_f24 -> n3 (harness)", fm_va, c["va", 3]); val_swap("n3 -> n16 (like-for-like)", c["va", 3], c["va", 16])
yd = L("box/work/combo13/box5_d6_y.npy").astype(int); B0 = pr(L("box/work/combo13/box5_d6_base_va.npy")); HD = halves(len(yd)); SD = [HD[0], ~HD[0], HD[1], ~HD[1]]
X = [zs(L("box/work/bu08/magpie_d6_r102.npy")), zs(L("box/work/bu08/wolf_w6b_d6.npy"))]; GG = [0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.22, 0.27, 0.33]
def fitA(f, tr):
    g = [0.18, 0.0, 0.15]; cols = [f] + X
    for _ in range(2):
        for j in range(3): g[j] = max(GG, key=lambda v: A(yd[tr], (B0 + sum((v if i == j else g[i]) * cols[i] for i in range(3)))[tr]))
    return B0 + sum(g[i] * cols[i] for i in range(3)), g
def d6_swap(nm, old, new):
    d = []; gs = []
    for tr in SD:
        a_, ga = fitA(new, tr); b_, gb = fitA(old, tr); d.append(A(yd[~tr], a_[~tr]) - A(yd[~tr], b_[~tr])); gs.append((gb[0], ga[0]))
    print(f"D6  {nm:24s} g_f (old, new) {gs} d {np.round(np.array(d) * 1e6).astype(int).tolist()}e-6 mean {np.mean(d):+.7f} ({sum(x > 0 for x in d)}/4)", flush=True)
d6_swap("magpie_d6_f24 -> n16", zs(L("box/work/bu08/magpie_d6_f24.npy")), c["d6", 16]); d6_swap("n3 -> n16 (like-for-like)", c["d6", 3], c["d6", 16])
for m in ("va", "d6", "ev"): np.save(f"box/work/r167/box1_f24n16_{m}.npy", c[m, 16].astype(np.float32))
