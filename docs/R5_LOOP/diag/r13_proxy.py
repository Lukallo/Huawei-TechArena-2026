"""Discoverer round 13: proxy value of exposure versions of families that lack exposure.
Synthetic exposure twin in probit-rank space: z(exp twin) + z(target non-exp) - z(our non-exp twin).
Calibrated on K16 (real tsfx16g + mnlx_tsf_k16 vs synthetic). Paired held-out greedy as in r6_team_greedy.py.
"""
import os, sys
import numpy as np
from scipy.stats import rankdata, norm
from sklearn.metrics import roc_auc_score
os.chdir(r"C:\Users\Adarsh Arun\Downloads\Huawei-TechArena-2026")
D, L = "data", "data/luka_v94/data"
mR = np.load(f"{D}/ovn_Rva.npy"); sR = np.load(f"{L}/s4_Rva.npy")
keep = np.isin(mR, sR); y = np.load(f"{D}/ovn_yva.npy")[keep].astype(np.int8)
pos_s = {r: i for i, r in enumerate(sR.tolist())}; s_idx = np.array([pos_s[r] for r in mR[keep].tolist()])
def chk(pre):
    assert (np.load(f"{D}/{pre}Rva.npy") == mR).all(), pre
def A(path, pre):
    chk(pre); return np.load(path)[keep]
z = lambda s: norm.ppf(rankdata(s) / (len(s) + 1))
F = {}
F["tsfx24g"] = A(f"{D}/pt2tsx24g_pva_bag.npy", "pt2tsx24g_")
F["tsfx20g"] = A(f"{D}/pt2tsx20g_pva_bag.npy", "pt2tsx20g_")
F["tsfx16g"] = A(f"{D}/pt2tsx16g_pva_bag.npy", "pt2tsx16g_")
F["tsfxw14g"] = A(f"{D}/pt2wbx14g_pva_bag.npy", "pt2wbx14g_")
for nm, f, pre in [("mnlx_tsf_k16_seed0", "pt2tsx16g_mnlx_tsf_k16_va_seed0", "pt2tsx16g_"),
                   ("mnlx_tsf_k20_seed0", "pt2tsx20g_mnlx_tsf_k20_va_seed0", "pt2tsx20g_"),
                   ("mnlx_tsf_k24_seed0", "pt2tsx24e_mnlx_tsf_k24_va_seed0", "pt2tsx24e_"),
                   ("mnlx_tsf_k24_seed1", "pt2tsx24e_mnlx_tsf_k24_va_seed1", "pt2tsx24e_"),
                   ("mnlx_warm_k12_seed0", "pt2wk12_mnlx_warm_k12_va_seed0", "pt2wk12_"),
                   ("mnlx_warm_k14_seed0", "pt2wb_mnlx_warm_k14_va_seed0", "pt2wb_"),
                   ("mnl_tsf_k16_seed0", "pt2tsn16_mnl_tsf_k16_va_seed0", "pt2tsn16_"),
                   ("mnl_tsf_k20_seed0", "pt2tsn20_mnl_tsf_k20_va_seed0", "pt2tsn20_"),
                   ("mnl_tsf_k24_seed0", "pt2tsn24_mnl_tsf_k24_va_seed0", "pt2tsn24_"),
                   ("mnl_warm_k12_seed0", "pt2wk12_mnl_warm_k12_va_seed0", "pt2wk12_"),
                   ("mnl_warm_k14_seed0", "pt2wb_mnl_warm_k14_va_seed0", "pt2wb_"),
                   ("bce_warm_k14_seed0", "pt2wb_bce_warm_k14_va_seed0", "pt2wb_"),
                   ("mnl_big_k24", "pt2tsx24_mnl_big_k24_va_seed0", "pt2tsx24_"),
                   ("mnl_reg_ema", "pt2tsx24_mnl_reg_ema_va_seed0", "pt2tsx24_")]:
    F[nm] = A(f"{D}/{f}.npy", pre)
for k in (14, 16, 18, 20, 24, 28):
    F[f"tsf_k{k}"] = A(f"{D}/pt2tsf{k}_pva_bag.npy", f"pt2tsf{k}_")
for tag, pre in [("k12", "pt2wk12_"), ("k14", "pt2wb_"), ("k16", "pt2wk16_")]:
    F[f"warm_{tag}"] = A(f"{D}/{pre}pva_bag.npy", pre)
for k in (14, 16, 18, 20, 24):
    F[f"L_sf_k{k}"] = np.load(f"{L}/s4sf_k{k}_pva_bag.npy")[s_idx]
    F[f"L_mnlsf_k{k}"] = np.load(f"{L}/s4sf_k{k}_mnlsf_va_seed0.npy")[s_idx]
F["L_lw_k14"] = np.load(f"{L}/s4lw_pva_bag.npy")[s_idx]
Z = {k: z(v) for k, v in F.items()}; del F
syn = lambda e, t, o: Z[e] + Z[t] - Z[o]
S = {
  # calibration: K16 pair built from K24 exposure twins
  "syn_tsfx16": syn("tsfx24g", "tsf_k16", "tsf_k24"),
  "syn_mnlx16": syn("mnlx_tsf_k24_seed0", "mnl_tsf_k16_seed0", "mnl_tsf_k24_seed0"),
  # targets
  "syn_tsfx14": syn("tsfx16g", "tsf_k14", "tsf_k16"),
  "syn_tsfx28": syn("tsfx24g", "tsf_k28", "tsf_k24"),
  "syn_wx12g": syn("tsfxw14g", "warm_k12", "warm_k14"),
  "syn_Lsfx24": syn("tsfx24g", "L_sf_k24", "tsf_k24"),
  "syn_Lmnlx24": syn("mnlx_tsf_k24_seed0", "L_mnlsf_k24", "mnl_tsf_k24_seed0"),
  "syn_Lsfx20": syn("tsfx20g", "L_sf_k20", "tsf_k20"),
  "syn_Lmnlx20": syn("mnlx_tsf_k20_seed0", "L_mnlsf_k20", "mnl_tsf_k20_seed0"),
  "syn_Lsfx16": syn("tsfx16g", "L_sf_k16", "tsf_k16"),
  "syn_Lmnlx16": syn("mnlx_tsf_k16_seed0", "L_mnlsf_k16", "mnl_tsf_k16_seed0"),
  "syn_bcex": syn("mnlx_warm_k14_seed0", "bce_warm_k14_seed0", "mnl_warm_k14_seed0"),
  "syn_bigx": syn("mnlx_tsf_k24_seed0", "mnl_big_k24", "mnl_tsf_k24_seed0"),
  "syn_regx": syn("mnlx_tsf_k24_seed0", "mnl_reg_ema", "mnl_tsf_k24_seed0"),
}
Z.update(S)
for n in S:
    print(f"  {n:14s} val {roc_auc_score(y, Z[n]):.5f}", flush=True)
for n in ("tsfx16g", "mnlx_tsf_k16_seed0", "L_sf_k16", "L_mnlsf_k16", "L_sf_k14"):
    print(f"  {n:14s} val {roc_auc_score(y, Z[n]):.5f}", flush=True)

KW = ["tsfx24g", "mnlx_tsf_k16_seed0", "mnlx_tsf_k20_seed0", "mnlx_tsf_k24_seed0", "mnlx_tsf_k24_seed1",
      "mnlx_warm_k12_seed0", "mnlx_warm_k14_seed0", "L_sf_k24", "L_mnlsf_k24", "L_sf_k20", "L_mnlsf_k20", "L_lw_k14",
      "tsfxw14g", "tsfx20g", "tsfx16g"]
rk = lambda s: rankdata(s) / len(s)
def fauc(yy, s):
    o = np.argsort(s, kind="quicksort"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = yy.sum(); n0 = len(yy) - n1
    return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def caruana(X, yy, steps=48):
    cnt = np.zeros(X.shape[1]); cur = np.zeros(len(X))
    for t in range(steps):
        best = max(range(X.shape[1]), key=lambda j: fauc(yy, (cur * t + X[:, j]) / (t + 1)))
        cnt[best] += 1; cur = (cur * t + X[:, best]) / (t + 1)
    return cnt
nE = len(y) // 10; rng = np.random.default_rng(0)
folds = []
for rep in range(2):
    half = np.repeat(rng.random(nE) < 0.5, 10)
    folds += [half, ~half]
def heldout(names):
    X = np.column_stack([rk(Z[n]) for n in names]); out = []
    for tr in folds:
        w = caruana(X[tr], y[tr]); out.append(roc_auc_score(y[~tr], X[~tr] @ w / w.sum()))
    w = caruana(X[folds[0]], y[folds[0]])
    return np.array(out), {n: int(c) for n, c in zip(names, w) if c}
ARMS = [("real K16 (calib)", ["tsfx16g", "mnlx_tsf_k16_seed0"], [k for k in KW if k not in ("tsfx16g", "mnlx_tsf_k16_seed0")]),
        ("syn K16 (calib)", ["syn_tsfx16", "syn_mnlx16"], [k for k in KW if k not in ("tsfx16g", "mnlx_tsf_k16_seed0")])]
for nm, add in [("tsfx14", ["syn_tsfx14"]), ("tsfx28", ["syn_tsfx28"]), ("warm GBDT k12", ["syn_wx12g"]),
                ("Luka sf24+mnl24 x", ["syn_Lsfx24", "syn_Lmnlx24"]), ("Luka sf20+mnl20 x", ["syn_Lsfx20", "syn_Lmnlx20"]),
                ("Luka sf16+mnl16 x", ["syn_Lsfx16", "syn_Lmnlx16"]), ("Luka all x", ["syn_Lsfx24", "syn_Lmnlx24", "syn_Lsfx20", "syn_Lmnlx20", "syn_Lsfx16", "syn_Lmnlx16"]),
                ("Luka sf16/14/18 plain", ["L_sf_k16", "L_mnlsf_k16", "L_sf_k14", "L_mnlsf_k14", "L_sf_k18", "L_mnlsf_k18"]),
                ("bce x", ["syn_bcex"]), ("mnl_big x", ["syn_bigx"]), ("mnl_reg x", ["syn_regx"])]:
    ARMS.append((nm, add, KW))
only = sys.argv[1:]
bases = {}
for nm, add, base in ARMS:
    if only and not any(o in nm for o in only):
        continue
    key = tuple(base)
    if key not in bases:
        bases[key] = heldout(list(base))[0]
    c, w = heldout(list(base) + add); d = c - bases[key]
    print(f"ARM {nm:24s} cand {c.mean():.5f} base {bases[key].mean():.5f} delta {d.mean():+.5f} folds {np.round(d, 5)} "
          f"({(d > 0).sum()}/4) | w {w}", flush=True)
