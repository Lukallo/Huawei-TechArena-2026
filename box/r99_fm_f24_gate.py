"""fm-executor F24 gate: user posterior-predictive log p (fm_d7_bayes caches, 3 runs) as ONE uncentred global column
over combo6 / box2_combo10bag4 / box2_combo8 (probit-offset blend scale). Gate.one (4 event folds, seed 0; g cross-fitted)
+ event-fold seeds 1, 2 + 4 USER-grouped folds; fixed g 0.07 per-fold deltas; Gaussian noise controls; cohort table.
Leak-free: the cached predictive uses only events e_ts < C4 (labels + slates) and warm-up clicks h_ts < T0 (fm_d7_bayes);
val labels enter only AUCs and the cross-fitted g.
"""
import sys, os as _os
_FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../.."))
sys.path.insert(0, _FMR); sys.path.insert(0, _FMR + "/docs/LOOP_feinmaster/diag")
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import spearmanr
from fm_d3_common import Gate, cen, say
from fm_cohorts import load_pool, val_cohorts, cohort_table

y, ri, blend, rg = load_pool()
N = len(y)
runs = ["K96_ks0.7_s0", "K96_ks0.5_s2", "K192_ks0.7_s1"]
P = np.stack([np.load(f"{_FMR}/data/fm_d7_bayes_pred_{r}_va.npy").astype(np.float64) for r in runs])
assert P.shape[1] == N
std = lambda v: (v - v.mean()) / (v.std() + 1e-12)
LP = np.log(P + 1e-12)
print("run-to-run corr of log p:", np.round(np.corrcoef(LP), 4).tolist())
zc_meanlog = std(np.mean([std(l) for l in LP], 0))      # mean of std(log p_k)
zc_logmean = std(np.log(P.mean(0) + 1e-12))              # log of seed-averaged predictive (build spec)
print(f"corr(zc_meanlog, zc_logmean) {np.corrcoef(zc_meanlog, zc_logmean)[0, 1]:.5f}; "
      f"standalone AUC zc_logmean {AUC(y, zc_logmean):.5f}")

T = np.load(f"{_FMR}/data/train.npz")
Tn = {k: T[k] for k in ("r_ev", "r_user", "e_user", "e_ts", "h_off", "r_item")}
eu = Tn["r_user"][ri][::10].astype(np.int64)

bases = {"combo6": np.load("/home/reddy/fm_combo_va/combo6_va.npy"),
         "combo10bag4": np.load("/home/reddy/fm_combo_va/box2_combo10bag4_va.npy")}
c8 = "/home/reddy/fm_combo_va/c8"
if _os.path.exists(f"{c8}/box2_combo8_va.npy"):
    r8 = np.load(f"{c8}/box2_combo8_Rva.npy", allow_pickle=False)
    assert np.array_equal(r8, ri), "combo8 Rva != pool va_rowidx"
    bases["combo8"] = np.load(f"{c8}/box2_combo8_va.npy", allow_pickle=False)
    print("combo8 Rva == pool va_rowidx: OK")


def fixed(Gt, zc, g, tag):
    d = np.array([AUC(y[Gt.fold == f], Gt.s0[Gt.fold == f] + g * zc[Gt.fold == f]) - Gt.base[f] for f in range(4)])
    print(f"  {tag:44s} {d.mean():+.6f} folds {np.round(d, 5)} ({(d > 0).sum()}/4 > 0) g fixed {g}", flush=True)
    return d


oofs = {}
for bn, s0 in bases.items():
    s0 = s0.astype(np.float64); assert len(s0) == N
    print(f"\n=== base {bn}: AUC {AUC(y, s0):.5f}, sd {s0.std():.4f}, rho(zc, base) {spearmanr(zc_logmean, s0)[0]:+.4f}")
    G = Gate(y, s0, N // 10)
    print(f" event folds seed 0 (base fold AUCs {np.round(G.base, 5)})")
    for i in range(3):
        G.one(std(np.random.default_rng(100 + i).standard_normal(N)), f"noise control global #{i}")
    G.one(cen(np.random.default_rng(200).standard_normal(N)), "noise control within")
    for r, l in zip(runs, LP):
        G.one(std(l), f"single run {r}")
    G.one(zc_meanlog, "zc = mean_k std(log p_k)")
    _, gs, oof = G.one(zc_logmean, "zc = std(log mean_k p_k)  [build]")
    oofs[bn] = oof
    for g in (0.05, 0.07, 0.09):
        fixed(G, zc_logmean, g, "zc build")
    for sd in (1, 2):
        Gs = Gate(y, s0, N // 10, seed=sd)
        print(f" event folds seed {sd}")
        Gs.one(zc_logmean, "zc build (cross-fitted g)"); fixed(Gs, zc_logmean, 0.07, "zc build")
    Gu = Gate(y, s0, N // 10)
    Gu.fold = np.repeat(np.random.default_rng(0).integers(0, 4, 54456)[eu], 10)
    Gu.base = [AUC(y[Gu.fold == f], s0[Gu.fold == f]) for f in range(4)]
    print(" USER-grouped folds")
    Gu.one(std(np.random.default_rng(100).standard_normal(N)), "noise control global")
    Gu.one(zc_logmean, "zc build (cross-fitted g)"); fixed(Gu, zc_logmean, 0.07, "zc build")
    coh, cv = val_cohorts(Tn, ri)
    for line in cohort_table(y, {bn: s0, f"+0.07zc": s0 + 0.07 * zc_logmean}, coh):
        print(line, flush=True)
np.save(f"{_FMR}/data/fm_f24_va.npy", zc_logmean.astype(np.float32))
say("done; saved data/fm_f24_va.npy (std(log mean_k p_k), pool row order)")
