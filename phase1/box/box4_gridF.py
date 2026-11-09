#!/usr/bin/env python3
"""box4 GRID F (Marsellus 02:26): NEAR-MISS POOLER on B176 (P5 + box3's confirmed joint). Every 'pending' / confirm-P 0.80-0.93 column from any
lane, residualised on B176's own parts, greedy FORWARD selection on house halves {0,1}, CONFIRM on {2,3} (+ 1000-event bootstrap of the stitched
confirm-half predictions), one worker per candidate per step.
Base per half h: R98b harness BASE=P5 per-half refit (14a members + 0.02 R102 + r95 split + 0.034 W6b), f24 replaced by F24SWAP (g F24G), plus the
B176 components COMPS = 'path:g,path:g,...' (va files, pool va_rowidx order, fixed g's = box3's medians).
Candidates CANDS = 'tag:path,...': each split into E = event mean (residualised by OLS over events on the components' event means) and
W = within part (residualised by OLS on the components' within parts); both columns z-scored; a candidate contributes g1 E + g2 W (pick2).
Shipped reference for the bootstrap: SHIP_VA (B176's val side) if given, else the harness base on full val.
  COMPS=... CANDS=... SHIP_VA=... NW=64 python box/box4_gridF.py
"""
import multiprocessing as mp
import os
import sys

os.environ["BASE"] = "P5"; os.environ.setdefault("CAND", "box5_r95clogit")
for k, v in (("ZD", "../box4_r98/c13s"), ("M", "../box4_r98/c13/m"), ("R89", "../box4_r98/r89")):
    os.environ.setdefault(k, v)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.metrics import roc_auc_score

import box4_r98b_offsets as H

y, HALVES, evinv, cnt = H.y, H.HALVES, H.evinv, H.cnt
F24 = H.F24; SW = H.load_col(os.environ["F24SWAP"]) if os.environ.get("F24SWAP") else None; F24G = float(os.environ.get("F24G", 0.085))
lc = lambda p: H.load_col(p) if p.endswith(".npy") else None
COMPS = [(lc(p), float(g)) for p, g in (x.rsplit(":", 1) for x in os.environ.get("COMPS", "").split(",") if x)]
em = lambda v: (np.bincount(evinv, weights=v) / cnt)[evinv]; zs = lambda v: (v - v.mean()) / (v.std() + 1e-12)
CE = [em(c) for c, _ in COMPS]; CW = [c - em(c) for c, _ in COMPS]
XE = np.column_stack([np.ones(len(cnt))] + [np.bincount(evinv, weights=c) / cnt for c, _ in COMPS]) if COMPS else np.ones((len(cnt), 1))
XW = np.column_stack(CW) if CW else None
CANDS = {}
for t, p in (x.split(":", 1) for x in os.environ["CANDS"].split(",") if x):
    v = H.load_col(p); me = np.bincount(evinv, weights=v) / cnt; re = me - XE @ np.linalg.lstsq(XE, me, rcond=None)[0]; E = zs(re[evinv])
    w = v - me[evinv]; W = zs(w - XW @ np.linalg.lstsq(XW, w, rcond=None)[0]) if XW is not None else zs(w)
    CANDS[t] = (E, W)
GRID = np.r_[-0.03, -0.015, 0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05]


def pick2(base, a, b, tr):
    best, bg = -1.0, (0.0, 0.0)
    for g1 in GRID:
        s1 = base[tr] + g1 * a[tr]
        for g2 in GRID:
            sc = roc_auc_score(y[tr], s1 + g2 * b[tr])
            if sc > best:
                best, bg = sc, (g1, g2)
    return bg


def gain(args):  # candidate t added to the current per-half scores, halves hs: mean test delta + g's
    t, hs = args; E, W = CANDS[t]; d, gs = [], []
    for h in hs:
        tr, te = HALVES[h], ~HALVES[h]; g = pick2(CUR[h], E, W, tr); s = CUR[h] + g[0] * E + g[1] * W
        d.append(roc_auc_score(y[te], s[te]) - roc_auc_score(y[te], CUR[h][te])); gs.append(g)
    return t, float(np.mean(d)), d, gs


if __name__ == "__main__":
    with mp.get_context("fork").Pool(4) as P:
        B = P.map(H.half_base, [(h, None) for h in range(4)])
    add = sum(g * c for c, g in COMPS) if COMPS else 0.0
    if os.environ.get("OFFB"):   # B176 as box3 posted it: refit member blend per half + box3_B176_off (all of B176's offsets)
        offb = H.load_col(os.environ["OFFB"]); P5OFF = 0.07 * F24 + 0.02 * H.R102 + H.OFF95
        BASES = [b - P5OFF + offb for b in B]
    else:
        BASES = [b - 0.07 * F24 + (F24G * SW if SW is not None else 0.07 * F24) + add for b in B]
    bt = [roc_auc_score(y[~HALVES[h]], BASES[h][~HALVES[h]]) for h in range(4)]
    if os.environ.get("SHIP_VA"):
        print(f"shipped B176 val AUC {roc_auc_score(y, H.load_col(os.environ['SHIP_VA'])):.5f}", flush=True)
    print(f"B176 per-half base test AUC {np.round(bt, 5)} mean {np.mean(bt):.5f}; candidates {len(CANDS)}", flush=True)
    CUR = list(BASES); chosen = []; NW = int(os.environ.get("NW", 64))
    for step in range(int(os.environ.get("STEPS", 6))):
        rem = [t for t in CANDS if t not in [c for c, _ in chosen]]
        if not rem:
            break
        with mp.get_context("fork").Pool(min(NW, len(rem))) as P:
            res = P.map(gain, [(t, (0, 1)) for t in rem])
        res.sort(key=lambda r: -r[1]); t, m, d, gs = res[0]
        print(f"step {step + 1}: best {t} select {np.round(np.array(d) * 1e5, 1)}e-5 mean {m:+.6f} | runner-up " +
              ", ".join(f"{r[0]} {r[1]:+.6f}" for r in res[1:4]), flush=True)
        if m <= 2e-6:
            break
        chosen.append((t, gs)); E, W = CANDS[t]
        for i, h in enumerate((0, 1)):
            CUR[h] = CUR[h] + gs[i][0] * E + gs[i][1] * W
    print(f"selected on {{0,1}}: {[c for c, _ in chosen]}", flush=True)
    # confirm on halves 2, 3: same sequence, g's picked on their own train halves
    CUR = list(BASES); stitched_b = np.zeros(len(y)); stitched_c = np.zeros(len(y)); dc = []
    for h in (2, 3):
        tr, te = HALVES[h], ~HALVES[h]; s = BASES[h].copy()
        for t, _ in chosen:
            E, W = CANDS[t]; g = pick2(s, E, W, tr); s = s + g[0] * E + g[1] * W
        dc.append(roc_auc_score(y[te], s[te]) - roc_auc_score(y[te], BASES[h][te])); stitched_b[te] = BASES[h][te]; stitched_c[te] = s[te]
    bb = H.wauc_boot(stitched_c) - H.wauc_boot(stitched_b); Pp = (bb > 0).mean(); p10 = np.percentile(bb, 10)
    ok = all(x > 0 for x in dc) and Pp >= 0.85
    print(f"CONFIRM {{2,3}}: {np.round(np.array(dc) * 1e5, 1)}e-5 mean {np.mean(dc):+.6f}; stitched-confirm bootstrap P {Pp:.3f} p10 {p10:+.6f} -> "
          f"{'CONFIRMED' if ok else 'not confirmed'}", flush=True)
    print("GRIDF_DONE")
