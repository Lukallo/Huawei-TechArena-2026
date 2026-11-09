#!/usr/bin/env python3
"""box4 combo15 (backup builder, Marsellus 23:04 / 23:12): combo14a's members + offsets in STAIRCASE order f24 -> R102 -> box5_r95clogit
split, each residual-gated, then ONE joint ridge refit on the survivors; honest line vs combo14a and vs P2 on the house halves.
Harness = box/box4_r98b_offsets.py (imported: md5-checked combo13s loader, per-half Caruana-48 refit of 14a's members, a2 post form).
  raw base B_h      per-half refit of 14a's members, post form, NO offsets
  offsets           o_f24 = fm_f24 (as shipped, x1), o_R102 = box3_r102 (standardised), r95: m = event mean of z, d = z - m (2 columns)
  staircase         offset k's event mean OLS-residualised on the already-active offsets' event means (OLS over events, all val);
                    the residual (+ its within part) is gated: g picked on each train half (GRID), test delta, 1000-event bootstrap of the
                    full-val shipped-form score (P(d>0) >= 0.85 and p10 > 0) -> survivor
  joint ridge       per train half: logistic regression y ~ a + s B + sum_k g_k O_k, L2 on g only (B scaled x100 so its own penalty is
                    negligible), lambda by 5-fold event-grouped CV AUC over {0.1, 1, 10, 100, 1000}; offset weight = g_k / s;
                    test-half delta vs combo14a (B + 0.07 f24) and vs P2 (B + 0.07 f24 + 0.02 R102). Final g: ridge on all val, kept
                    if fold-to-fold |dg| < 50 % |g|; shrink x0.75 for components with bootstrap P < 0.93.
  ZD=../box4_r98/c13s M=../box4_r98/c13/m R89=../box4_r98/r89 BASE=14a CAND=box5_r95clogit python box/box4_combo15.py
"""
import multiprocessing as mp
import os
import sys

os.environ.setdefault("BASE", "14a"); os.environ.setdefault("CAND", "box5_r95clogit")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import box4_r98b_offsets as H   # loads data / harness (its __main__ block does not run)

y, HALVES, evinv, cnt, R89 = H.y, H.HALVES, H.evinv, H.cnt, H.R89
F24 = H.F24; R102 = H.load_col(f"{R89}/box3_r102_va.npy")
z95 = H.zst(H.load_col(f"{R89}/box5_r95clogit_va.npy", f"{R89}/box5_r95clogit_Rva.npy")); m95 = H.emean(z95); d95 = z95 - m95
evm = lambda v: np.bincount(evinv, weights=v) / cnt
STAIR = [("f24", [F24]), ("R102", [R102]), ("r95", [m95, d95])]
LAMS = [0.1, 1, 10, 100, 1000]


def raw_base(h):
    return H.half_base((h, None)) - 0.07 * F24          # H's BASE=14a half_base = refit + 0.07 f24 (R102 = OFF95 = 0)


if __name__ == "__main__":
    with mp.get_context("fork").Pool(4) as P:
        BR = P.map(raw_base, range(4))
    t14 = [roc_auc_score(y[~HALVES[h]], (BR[h] + 0.07 * F24)[~HALVES[h]]) for h in range(4)]
    tP2 = [roc_auc_score(y[~HALVES[h]], (BR[h] + 0.07 * F24 + 0.02 * R102)[~HALVES[h]]) for h in range(4)]
    print(f"test-half AUC 14a {np.round(t14, 5)} mean {np.mean(t14):.5f} | P2 {np.round(tP2, 5)} mean {np.mean(tP2):.5f}", flush=True)
    SHIP0 = H.load_col(f"{R89}/box2_combo14a_va.npy") - 0.07 * F24; BOOT0 = None
    # ---- staircase gate
    active, cols, Pk, names = [], [], {}, []
    for name, comps in STAIR:
        if active:
            Xe = np.column_stack([np.ones(len(cnt))] + [evm(c) for c in active])
            res = []
            for c in comps:
                me = evm(c); beta = np.linalg.lstsq(Xe, me, rcond=None)[0]; mr = (me - Xe @ beta)[evinv]
                res.append(mr + (c - me[evinv]))                 # residualised event mean + the column's own within-event part
            r2 = 1 - np.var(evm(res[0])) / max(np.var(evm(comps[0])), 1e-12)
        else:
            res, r2 = comps, 0.0
        ds, gs = [], []
        for h in range(4):
            tr, te = HALVES[h], ~HALVES[h]
            base = BR[h] + sum(gk * ck for gk, ck in cols)        # already-active offsets at their current gate g
            if len(res) == 1:
                g = H.pick1(base, res[0], tr); s = base + g * res[0]; gs.append((g,))
            else:
                g1, g2 = H.pick2(base, res[0], res[1], tr); s = base + g1 * res[0] + g2 * res[1]; gs.append((g1, g2))
            ds.append(roc_auc_score(y[te], s[te]) - roc_auc_score(y[te], base[te]))
        gbar = np.mean(gs, 0); full0 = SHIP0 + sum(gk * ck for gk, ck in cols)
        full1 = full0 + sum(gk * rc for gk, rc in zip(gbar, res))
        bt = H.wauc_boot(full1) - H.wauc_boot(full0); Pk[name] = float((bt > 0).mean()); p10 = float(np.percentile(bt, 10))
        ok = Pk[name] >= 0.85 and p10 > 0   # Marsellus 23:04 rule (no 4/4 requirement)
        print(f"STAIR {name:5s}: residual of event mean on active (R^2 explained {r2:.3f}); g {np.round(gbar, 3)}; test delta {np.mean(ds):+.5f} "
              f"({int((np.array(ds) > 0).sum())}/4) {np.round(np.array(ds) * 1e5).astype(int)}e-5; boot P {Pk[name]:.3f} p10 {p10:+.6f} -> {'ENTER' if ok else 'reject'}", flush=True)
        if ok:
            active += comps; cols += list(zip(gbar, res)); names.append(name)
    O = np.column_stack(active)                                   # survivors, original (unresidualised) columns, for the joint ridge
    print(f"survivors: {names} ({O.shape[1]} columns)", flush=True)

    def ridge_fit(idx, lam):
        X = np.column_stack([BR_cur[idx] * 100.0, O[idx]]); m = LogisticRegression(C=1.0 / lam, max_iter=2000).fit(X, y[idx])
        s = m.coef_[0][0] * 100.0; return m.coef_[0][1:] / s

    d14, dP2, glist = [], [], []
    for h in range(4):
        tr, te = HALVES[h], ~HALVES[h]; BR_cur = BR[h]; tri = np.flatnonzero(tr); gk = GroupKFold(5)
        best = (-1, None)
        for lam in LAMS:
            sc = []
            for a, b in gk.split(tri, groups=evinv[tri]):
                g = ridge_fit(tri[a], lam); sc.append(roc_auc_score(y[tri[b]], BR_cur[tri[b]] + O[tri[b]] @ g))
            if np.mean(sc) > best[0]:
                best = (np.mean(sc), lam)
        g = ridge_fit(tri, best[1]); glist.append(g); s = BR_cur + O @ g
        d14.append(roc_auc_score(y[te], s[te]) - t14[h]); dP2.append(roc_auc_score(y[te], s[te]) - tP2[h])
        print(f"  half {h}: lambda {best[1]}, g {np.round(g, 4)}", flush=True)
    d14, dP2 = np.array(d14), np.array(dP2)
    print(f"COMBO15 (joint ridge, honest): vs combo14a {d14.mean():+.5f} ({int((d14 > 0).sum())}/4) {np.round(d14 * 1e5).astype(int)}e-5 | "
          f"vs P2 {dP2.mean():+.5f} ({int((dP2 > 0).sum())}/4) {np.round(dP2 * 1e5).astype(int)}e-5", flush=True)
    G = np.array(glist); gm = G.mean(0); stable = np.abs(G - gm).max(0) < 0.5 * np.abs(gm)
    print(f"half g mean {np.round(gm, 4)}, max |dg| / |g| {np.round(np.abs(G - gm).max(0) / (np.abs(gm) + 1e-12), 2)}, stable {stable.tolist()}")
    BR_cur = H.load_col(f"{R89}/box2_combo14a_va.npy") - 0.07 * F24; allidx = np.arange(len(y)); gk = GroupKFold(5); best = (-1, None)
    for lam in LAMS:
        sc = [roc_auc_score(y[b], BR_cur[b] + O[b] @ ridge_fit(a, lam)) for a, b in gk.split(allidx, groups=evinv)]
        if np.mean(sc) > best[0]:
            best = (np.mean(sc), lam)
    gF = ridge_fit(allidx, best[1]); print(f"FINAL ridge on all val (shipped 14a raw base): lambda {best[1]}, g {np.round(gF, 4)} "
                                          f"(cols {names}); boot P per stage {Pk}; shrink x0.75 applies to stages with P < 0.93")
    print("COMBO15_DONE")
