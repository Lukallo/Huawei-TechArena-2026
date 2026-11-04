"""butch L2 (Lance A2): posterior-variance shrinkage of the GLOBAL score for thin-history users, on RAY's val side."""
import sys; sys.path.insert(0, "/root/w/s")
import numpy as np
from scipy.stats import rankdata
from scipy.special import ndtri
from wauc import Sc, E
from blendrep import X                       # 29 member columns, rank-normalised (pool va order)
L = lambda f: np.load(f).astype(np.float64).ravel()
u = lambda v: rankdata(v) / len(v)
ray = ndtri(rankdata(0.6 * u(L("/root/w/dl/box2_PROBE_P5_va.npy")) + 0.4 * u(L("/root/w/cand/box2_PROBE_P9_va.npy"))) / (len(X) + 1))
T = np.load("/root/w/dl/data_npz/data/train.npz"); Z = np.load("/root/w/yva.npz")
ev = Z["ev"].reshape(-1, 10)[:, 0]; hl = np.diff(T["h_off"])[ev]
hb = np.digitize(hl, [1, 3, 6])                                           # 0 / 1-2 / 3-5 / 6+
var = ndtri(np.clip(X, 1e-6, 1 - 1e-6)).var(1)                           # across-member disagreement per row
vrow_ev = var.reshape(-1, 10).mean(1)
vh = np.array([vrow_ev[hb == b].mean() for b in range(4)])
print("history bins (0 / 1-2 / 3-5 / 6+): events", np.bincount(hb), "| v_h (member disagreement)", np.round(vh, 4))
y = Z["y"].astype(int); yev = y.reshape(-1, 10)
# 4x4 block AUC: positives in bin i vs negatives in bin j
hbr = np.repeat(hb, 10); s = ray
print("RAY 4x4 block AUC (rows = positive's bin, cols = negative's bin), share of pos-neg pairs in brackets:")
npos = np.array([(y[hbr == i] == 1).sum() for i in range(4)]); nneg = np.array([(y[hbr == j] == 0).sum() for j in range(4)]); tot = npos.sum() * nneg.sum()
for i in range(4):
    row = []
    for j in range(4):
        sp = np.sort(s[(hbr == i) & (y == 1)]); sn = np.sort(s[(hbr == j) & (y == 0)])
        a = (np.searchsorted(sn, sp, "left") + np.searchsorted(sn, sp, "right")).sum() / 2 / (len(sp) * len(sn))
        row.append(f"{a:.4f} [{len(sp) * len(sn) / tot:.3f}]")
    print(f"  pos bin {i}: " + "  ".join(row))
dw = L("/root/w/dl/vincent_delayw_va.npy")[::10]; aw = L("/root/w/butch_actw4d_fine_va.npy")[::10]
C = [0, 0.25, 0.5, 1, 2, 4]; VH = None; M = s.mean()
def shr(c, bins): return M + (s - M) / np.repeat(np.sqrt(1 + c * VH[bins]), 10)
def run(bins, tag, VHx):
    global VH; VH = VHx
    sc = [Sc(shr(c, bins)) for c in C]; rng = np.random.default_rng(0); out = {"std": [], "delay": [], "act": []}
    for rep in range(2):
        h = rng.random(E) < 0.5
        for tr in (h, ~h):
            te = (~tr).astype(float); trw = tr.astype(float)
            k = int(np.argmax([x.auc(trw) for x in sc]))
            for leg, w in (("std", te), ("delay", te * dw), ("act", te * aw)):
                out[leg].append((sc[k].auc(w) - sc[0].auc(w), C[k]))
    print(f"{tag}: " + " | ".join(f"{leg} mean {np.mean([d for d, _ in v]) * 1e6:+.1f}e-6 halves {[round(d * 1e6, 1) for d, _ in v]} c {[c for _, c in v]}" for leg, v in out.items()), flush=True)
    full = [x.auc(np.ones(E)) - sc[0].auc(np.ones(E)) for x in sc]; print(f"   full-val curve over c {C}: {[round(f * 1e6, 1) for f in full]}e-6")
    return out
nbar = np.array([hl[hb == b].mean() for b in range(4)]); veb = 1 / (1 + nbar)
print("EB arm v_h = 1/(1 + mean h_len):", np.round(veb, 4), "(mean h_len", np.round(nbar, 2), ")")
for name, V in (("(a) member-disagreement v_h", vh), ("(b) EB v_h = 1/(1+n)", veb)):
    run(hb, f"{name} REAL bins", V)
    for k in range(2): run(np.random.default_rng(100 + k).permutation(hb), f"{name} PLACEBO {k}", V)
