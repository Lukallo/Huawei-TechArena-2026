#!/usr/bin/env python3
"""vincent L2 (pre-registered MESSAGES 17:1x): posterior-variance shrinkage of the GLOBAL score for thin users.
s = RAY val = 0.6 pr(P5_va) + 0.4 pr(P9_va); bins h = #user events < C4 in {0, 1-2, 3-5, 6+};
v_h = bin mean of the across-member variance of the 29 P5 members' std probit-rank scores (stand-in for seed variance);
s' = M + (s - M) / sqrt(1 + c v_h), M = mean(s); c picked on the house train half from {0,.25,.5,1,2,4}, read on the test half;
event-shuffle cost = same with bin labels permuted across events (5 perms); net = real - mean(shuffled).
Also RAY's 4x4 block-AUC matrix (pos bin i vs neg bin j) with each block's pair-weight share."""
import sys; sys.path.insert(0, "box"); import numpy as np
import vincent_gate as G
from sklearn.metrics import roc_auc_score as AUC
L = lambda p: np.load(p).astype(np.float64).ravel(); y = G.y; N = len(y); E = N // 10
s = 0.6 * G.pr(L("vin/dl/box2_PROBE_P5_va.npy")) + 0.4 * G.pr(L("vin/dl/box2_PROBE_P9_va.npy")); M = s.mean()
print(f"RAY val AUC {AUC(y, s):.6f}", flush=True)
DW = L("vin/out/vincent_delayw_va.npy")
T = np.load("data/train.npz"); C4 = 1737676800; ev = T["r_ev"][G.Z["va_rowidx"]][::10]; u = T["e_user"][ev].astype(np.int64)
n = np.bincount(T["e_user"][T["e_ts"] < C4].astype(np.int64), minlength=int(u.max()) + 1)[u]
be = np.digitize(n, [1, 3, 6]); BIN = np.repeat(be, 10)
X = np.load("vin/r170/box3_r170_X_c4.npy").astype(np.float64); Pm = np.column_stack([G.pr(X[:, j]) for j in range(X.shape[1])])
rv = Pm.var(1); VH = np.array([rv[BIN == b].mean() for b in range(4)])
print("bins {0,1-2,3-5,6+}: event shares " + " ".join(f"{np.mean(be == b):.3f}" for b in range(4)) + " | v_h " + " ".join(f"{v:.4f}" for v in VH), flush=True)
CS = [0, .25, .5, 1, 2, 4]
def shrink(c, binrow): return M + (s - M) / np.sqrt(1 + c * VH[binrow])
def run(binrow):
    out = []
    for tr in G.SPL:
        te = ~tr; c = max(CS, key=lambda c: AUC(y[tr], shrink(c, binrow)[tr])); sp = shrink(c, binrow)
        out.append((c, AUC(y[te], sp[te]) - AUC(y[te], s[te]), AUC(y[te], sp[te], sample_weight=DW[te]) - AUC(y[te], s[te], sample_weight=DW[te])))
    return out
real = run(BIN)
rng = np.random.default_rng(7); sh = []
for p in range(5):
    perm = np.repeat(rng.permutation(be), 10); sh.append(run(perm))
d = np.array([r[1] for r in real]); dw = np.array([r[2] for r in real]); cs = [r[0] for r in real]
ds = np.array([[r[1] for r in x] for x in sh]); dws = np.array([[r[2] for r in x] for x in sh])
print(f"L2 REAL   c picked {cs} | std [{' '.join(f'{x*1e6:+.1f}' for x in d)}]e-6 mean {d.mean():+.7f} | delay-w [{' '.join(f'{x*1e6:+.1f}' for x in dw)}] mean {dw.mean():+.7f}")
print(f"L2 SHUFFLE (5 perms) std mean {ds.mean():+.7f} (per perm {' '.join(f'{x*1e6:+.1f}' for x in ds.mean(1))}e-6) | delay-w mean {dws.mean():+.7f}")
print(f"L2 NET (real - shuffle): std {d.mean() - ds.mean():+.7f} (confirm halves {d[2:].mean() - ds[:, 2:].mean():+.7f}) | delay-w {dw.mean() - dws.mean():+.7f}")
for c in CS[1:]:
    sp = shrink(c, BIN); print(f"  full-val curve c={c}: std {AUC(y, sp) - AUC(y, s):+.7f} delay-w {AUC(y, sp, sample_weight=DW) - AUC(y, s, sample_weight=DW):+.7f}")
# 4x4 block-AUC matrix
pos = y == 1; neg = ~pos; tot = pos.sum() * neg.sum()
print("RAY block AUC (rows = positive's bin, cols = negative's bin) [pair-weight share]:")
for i in range(4):
    row = []
    for j in range(4):
        a = s[pos & (BIN == i)]; b = s[neg & (BIN == j)]
        yy = np.r_[np.ones(len(a)), np.zeros(len(b))]; row.append(f"{AUC(yy, np.r_[a, b]):.4f} [{len(a) * len(b) / tot:.3f}]")
    print(f"  pos bin {['0', '1-2', '3-5', '6+'][i]:>3s}: " + "  ".join(row))
