"""fm-discoverer round 8, F28 diagnostic: TIME-ROBUSTNESS of P5's own val-fitted parts, read over P5.

P5 = probit(rank(bag-16)) + NB, NB = box3_P5_nonblend_va.npy (A1 terms + 0.105 j14cen + P5 offsets f24 / r102 / r95 / w6b).
Residual columns (re-weighting what P5 already holds; a cross-fitted g != 0 means P5's in-sample weight is off):
  NB (scale the whole non-blend stack), f24 (fm_f24_va), BAG = P5 - NB,
  and the delay-interacted versions std(col) x std(log1p delay) (does the weight want to change with staleness? eval events are
  staler than val: magpie, eval delay-since-last-event median 31.5 h vs 26.2 h, > 48 h share 0.36 vs 0.27).
Also g fitted on LATE rows of the train folds only, read on all held-out rows and by half.
Leak-free: only P5 val scores, the f24 column and each val event's own timestamp; labels only in AUCs / cross-fitted g.
"""
from fm_d8_common import *

NB = np.load("/home/reddy/fm_p5/box3_P5_nonblend_va.npy").astype(np.float64)
BAG = s0 - NB
f24 = np.load(f"{FMR}/data/fm_f24_va.npy").astype(np.float64)
ld = std(np.log1p(dh))
cols = {"NB": std(NB), "f24": std(f24), "BAG": std(BAG)}
for k in list(cols):
    cols[k + " x delay"] = std(cols[k] * ld)
for k, v in cols.items():
    gate(v, f"F28 {k}")


def late_fit(zc, tag):
    d, gs = [], []
    oof = s0.copy()
    for f in range(4):
        tr = (G.fold != f) & ~EARLY; te = G.fold == f
        yt, st, zt = y[tr], s0[tr], zc[tr]
        b = max(np.r_[-0.3:0.301:0.02], key=lambda g: AUC(yt, st + g * zt))
        b = max(np.r_[b - 0.02:b + 0.0201:0.005], key=lambda g: AUC(yt, st + g * zt))
        oof[te] = s0[te] + b * zc[te]; gs.append(round(float(b), 3))
        d.append(AUC(y[te], oof[te]) - G.base[f])
    d = np.array(d)
    print(f"  {tag:44s} {d.mean():+.6f} folds {np.round(d, 5)} ({(d > 0).sum()}/4 > 0) g(late-fit) {gs}", flush=True)
    halves(oof)


for k in ("NB", "f24", "BAG"):
    late_fit(cols[k], f"F28 {k} g fitted on late rows only")
