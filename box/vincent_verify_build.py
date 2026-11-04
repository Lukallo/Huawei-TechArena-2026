#!/usr/bin/env python3
"""vincent: independent post-build check of a candidate CSV against P5 (no shared code with build_ratkoV95.py).
Recomputes the eval-side offset increment from the component ev files with my own code:
  inc = -0.07 * f24_ev + g_swap * swap_ev + sum_k g_k * clip((x_k_ev - mean_va) / sd_va, val 0.1/99.9 pct)
then compares rank(candidate) with rank(probit(rank(P5)) + inc): if the build did what the gate tested, Spearman ~ 1 and the
regression of (probit(cand) - probit(P5)) on each component recovers its g. Also: header, row count, rowid set / order vs P5,
range, ties, NaN. Components are given as JSON {name: [g, va_path, ev_path]} (gA5 etc. pre-combined by the caller if needed).
  P5=vin/dl/box2_PROBE_P5.csv CAND=<csv> F24=<va>:<ev> SWAP=<g>:<va>:<ev> COMPS='{"cdm":[-0.0125,"..va","..ev"]}' python box/vincent_verify_build.py"""
import json, os, sys
import numpy as np, pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata, spearmanr
ld = lambda p: np.load(p).astype(np.float64).ravel()
pr = lambda x: ndtri(rankdata(x) / (len(x) + 1))
p5 = pd.read_csv(os.environ["P5"]); cd = pd.read_csv(os.environ["CAND"])
EV = np.load("data/eval.npz"); rid = EV["r_rowid"]
ok = list(cd.columns) == list(p5.columns) and len(cd) == 529390 and cd["rowid"].is_unique and set(cd["rowid"]) == set(rid)
print(f"format: header {list(cd.columns)} rows {len(cd)} unique {cd['rowid'].is_unique} rowid set == eval {set(cd['rowid']) == set(rid)} "
      f"order == P5 {(cd['rowid'].values == p5['rowid'].values).all()} range [{cd.iloc[:, 1].min():.7f}, {cd.iloc[:, 1].max():.7f}] "
      f"NaN {cd.iloc[:, 1].isna().sum()} ties {len(cd) - cd.iloc[:, 1].nunique()} -> {'OK' if ok else 'FAIL'}")
pos = pd.Series(np.arange(len(rid)), index=rid)
P5e = p5.set_index("rowid").iloc[:, 0].reindex(rid).values; Ce = cd.set_index("rowid").iloc[:, 0].reindex(rid).values   # eval.npz order
f24e = ld(os.environ["F24"].split(":")[1])
gs, swv, swe = os.environ["SWAP"].split(":"); gs = float(gs)
swe = ld(swe); inc = -0.07 * f24e + gs * swe
cols = {"f24": (-0.07, f24e), "swap": (gs, swe)} if np.abs(swe - f24e).max() > 0 else {}
for k, (g, va, ev) in json.loads(os.environ.get("COMPS", "{}")).items():
    a, b = ld(va), ld(ev); m, s = a.mean(), a.std(); za, zb = (a - m) / s, (b - m) / s
    lo, hi = np.percentile(za, [0.1, 99.9]); zb = np.clip(zb, lo, hi); inc += g * zb; cols[k] = (g, zb)
d = pr(Ce) - pr(P5e)
print(f"Spearman(cand, P5) {spearmanr(Ce, P5e)[0]:.6f} | Spearman(cand, probit(P5) + my increment) {spearmanr(Ce, pr(P5e) + inc)[0]:.6f}")
X = np.column_stack([c for _, c in cols.values()]); w = np.linalg.lstsq(np.column_stack([X, np.ones(len(d))]), d, rcond=None)[0]
r2 = 1 - ((d - np.column_stack([X, np.ones(len(d))]) @ w) ** 2).sum() / ((d - d.mean()) ** 2).sum()
print(f"regress probit(cand) - probit(P5) on components: R2 {r2:.4f}")
for (k, (g, _)), wk in zip(cols.items(), w):
    print(f"  {k:14s} expected g {g:+.4f}  recovered {wk:+.4f}  {'ok' if abs(wk - g) <= 0.25 * abs(g) + 0.002 else 'CHECK'}")
