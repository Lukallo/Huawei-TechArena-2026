"""fm-discoverer round 8 shared harness: residual gate OVER P5 (box2_PROBE_P5_va.npy, pool va_rowidx order, probit-offset scale).

gate(zc, tag): fm_d3_common.Gate.one (4 event folds = user folds, seed 0, g cross-fitted on 3 folds by AUC grid), then the
TIME-ROBUSTNESS read with the same cross-fitted oof scores: per fold, delta AUC restricted to EARLY rows (event delay from C4
< 12 h) and LATE rows (>= 12 h); both pooled over folds (sum of fold deltas / 4) and a split-fit variant where g is fitted on
the late rows of the train folds only. Noise controls go through the same function.
"""
import sys, os as _os
_FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../.."))
sys.path.insert(0, _FMR); sys.path.insert(0, _FMR + "/docs/LOOP_feinmaster/diag")
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from fm_d3_common import Gate, cen, say, T0, DAY
from fm_cohorts import load_pool, val_cohorts, cohort_table

C4 = T0 + 4 * DAY
FMR = _FMR
y, ri, _blend, _rg = load_pool()
N = len(y); E = N // 10
s0 = np.load("/home/reddy/fm_p5/box2_PROBE_P5_va.npy").astype(np.float64)
assert len(s0) == N
T = np.load(f"{_FMR}/data/train.npz")
T = {k: T[k] for k in ("r_ev", "r_user", "r_item", "r_click", "e_user", "e_ts", "e_tb", "e_dt", "h_off", "h_item", "h_ts")}
vev = T["r_ev"][ri][::10]                     # val event ids (one per user)
vuser = T["e_user"][vev].astype(np.int64)
dh_ev = (T["e_ts"][vev] - C4) / 3600.0
dh = np.repeat(dh_ev, 10)
EARLY = dh < 12
G = Gate(y, s0, E)
std = lambda v: (v - v.mean()) / (v.std() + 1e-12)
evcol = lambda v_ev: np.repeat(np.asarray(v_ev, np.float64), 10)


def halves(oof, tag=""):
    out = []
    for nm, m in (("early<12h", EARLY), ("late>=12h", ~EARLY)):
        d = np.array([AUC(y[(G.fold == f) & m], oof[(G.fold == f) & m]) - AUC(y[(G.fold == f) & m], s0[(G.fold == f) & m])
                      for f in range(4)])
        out.append(d)
        print(f"      {nm:10s} {d.mean():+.6f} folds {np.round(d, 5)} ({(d > 0).sum()}/4)", flush=True)
    return out


def gate(zc, tag, do_halves=True):
    zc = np.asarray(zc, np.float64)
    d, gs, oof = G.one(zc, tag)
    h = halves(oof) if do_halves else None
    return d, gs, oof, h


def noise(n=2):
    for i in range(n):
        gate(std(np.random.default_rng(100 + i).standard_normal(N)), f"noise global #{i}")
    gate(evcol(std(np.random.default_rng(300).standard_normal(E))), "noise event-level")
    gate(cen(np.random.default_rng(200).standard_normal(N)), "noise within")


if __name__ == "__main__":
    say(f"P5 AUC {AUC(y, s0):.5f}; early rows {EARLY.mean():.3f}; fold base {np.round(G.base, 5)}")
    for nm, m in (("early", EARLY), ("late", ~EARLY)):
        print(f"  P5 AUC {nm} {AUC(y[m], s0[m]):.5f}")
    noise()
