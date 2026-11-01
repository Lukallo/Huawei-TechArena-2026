#!/usr/bin/env python3
"""loop-magpie L5 step 2: build_ft.py with the SVD init replaced by L1's signed-ALS item factors Q.

  DATA_DIR=box/work/l5k16e16 K_SVD=16 FT_LOGW=0.3 FT_EPOCHS=16 FT_INIT_DIR=data_l5q python mg_l5_build_ft.py 4

Writes exactly the file claude-dev's build_ft.py would ($DATA_DIR/ft_c{c}_k{K}_r{SVD_ROW}_c{SVD_COL}_e{E}_lw0.3.npz,
via pipeline.get_ft), so sphfit.py / pipeline.py / box drivers pick it up unchanged, plus a marker file
<ft>.l5init recording the Q file it came from. FT_EPOCHS=0 gives V = 3 * Vn, b = 0 (the fine-tune's own start point).

Init choice (vs build_ft.py's Vn = row-normalised Vt.T * sqrt(s) of the popularity-damped click SVD):
  - K: L1 is fitted at K = K_SVD (asserted), so the file names / sphfit / pipeline K_SVD all stay consistent.
  - rotation: L1's Q is defined only up to an invertible K x K map, and its coordinates are arbitrary. We rotate it onto
    its own (uncentred) right singular axes, ordered by singular value: Q @ W.T. This is exactly the basis the SVD init
    lives in (coordinates = principal axes), so Adam's per-coordinate steps in the fine-tune behave as in production.
    A rotation preserves every dot product and cosine, so the geometry (the basin L5 is after) is unchanged.
  - scale: rows normalised to unit length, as build_ft.py does; softmax_ft multiplies by 3.0, so lr / reg / the
    sphere projection see the same scale as production. L1's row norms (ridge-shrunk confidence) are dropped, the same
    way the SVD's are; items with Q = 0 (never observed before c) stay 0, as unclicked items do in the SVD init.
Leak: Q at cutoff c comes from mg_l5_l1init.py (train impressions e_ts < c, click-log entries h_ts < c); the fine-tune
is pipeline.get_ft (clicked train events before c). Nothing else changes.
"""
import json
import os
import sys

import numpy as np

day = float(sys.argv[1]) if len(sys.argv) > 1 else 4
sys.argv = sys.argv[:1]
import pipeline as P  # noqa: E402

c = int(P.T0 + day * P.DAY)
QD = os.environ["FT_INIT_DIR"]
qf = f"{QD}/mg_l5_Q_K{P.K_SVD}_c{c}.npz"
ftf = (f"{P.DATA}/ft_c{c}_k{P.K_SVD}_r{P.SVD_ROW}_c{P.SVD_COL}_e{P.FT_EPOCHS}"
       f"{f'_lw{P.FT_LOGW:g}' if P.FT_LOGW > 0 else ''}.npz")
mk = ftf + ".l5init"
if os.path.exists(ftf):
    # never let a production (SVD-init) ft file pass as an L5 one
    if not os.path.exists(mk):
        sys.exit(f"{ftf} exists without the L5 marker {mk}: refusing (wrong DATA_DIR?)")
    P.log(f"exists: {ftf} (L5 marker present)"); sys.exit(0)
z = np.load(qf)
assert int(z["cut"]) == c, f"{qf}: cut {int(z['cut'])} != {c}"
Q = z["Q"].astype(np.float64)
assert Q.shape == (P.NI, P.K_SVD), f"{qf}: Q {Q.shape} vs (NI, K_SVD) = {(P.NI, P.K_SVD)}"
_, s, Wt = np.linalg.svd(Q, full_matrices=False)          # s descending
Qr = Q @ Wt.T
Vn = (Qr / (np.linalg.norm(Qr, axis=1, keepdims=True) + 1e-9)).astype(P.F32)
P.log(f"L5 init from {qf}: singular values {np.round(s, 2).tolist()}, zero rows {(np.abs(Qr).sum(1) == 0).mean():.3f}")
V, b = P.get_ft(c, Vn)
assert os.path.exists(ftf), f"get_ft did not write {ftf}"
with open(mk, "w") as fh:
    json.dump(dict(q_file=os.path.abspath(qf), cut=c, K=P.K_SVD, ft_epochs=P.FT_EPOCHS, ft_logw=P.FT_LOGW,
                   l1_cfg={k: str(z[k]) for k in ("A", "LAM", "WS", "SW", "INIT", "SEED")}), fh)
P.log(f"L5 ft vectors for c=day{day:g}: {V.shape} -> {ftf}")
